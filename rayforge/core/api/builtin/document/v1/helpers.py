"""Shared implementation details for the versioned document APIs.

The public contract of this package is the ``v1`` API objects. This
module is internal: it holds the view over the editor and the undo
commands the document, workflow, step, and recipe APIs share.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol, TypeVar, cast, overload

from rayforge.core.api import ApiContext
from rayforge.core.doc import Doc
from rayforge.core.group import Group
from rayforge.core.import_spec import ImportSpec, LayerImportMode
from rayforge.core.item import DocItem
from rayforge.core.setup import Setup
from rayforge.core.step import Step
from rayforge.core.undo import Command
from rayforge.core.undo.history import HistoryManager
from rayforge.core.vectorization_spec import (
    LayerSource,
    PassthroughSpec,
    TraceSpec,
)
from rayforge.core.workflow import Workflow
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.editor import DocEditor
from rayforge.doceditor.transform_cmd import TransformCmd

from ...models import StepInfo, WorkflowInfo
from .results import (
    DocumentSnapshot,
    ItemInfo,
    MachineInfo,
    SetupInfo,
    StockInfo,
)

MULTIPASS = "MultiPassTransformer"

T = TypeVar("T")
ItemT = TypeVar("ItemT", bound=DocItem)


class MainThreadRunner(Protocol):
    """Runs a callable on the application's main thread."""

    def __call__(self, func: Callable[..., T], *args: object) -> T: ...


class RecipeValueCommand(Command):
    """Undoable change of one recipe-eligible step attribute."""

    def __init__(
        self,
        step: Step,
        key: str,
        new_value: object,
        old_value: object,
        name: str,
    ):
        super().__init__(name)
        self._step = step
        self._key = key
        self._new = new_value
        self._old = old_value

    def execute(self) -> None:
        self._apply(self._new)

    def undo(self) -> None:
        self._apply(self._old)

    def _apply(self, value: object) -> None:
        has_setter = self._step.get_recipe_setter_name(self._key)
        self._step.set_recipe_value(self._key, value)
        if not has_setter:
            self._step.updated.send(self._step)


class DictValueCommand(Command):
    """Undoable change of a transformer dict value on a step."""

    def __init__(
        self,
        step: Step,
        target: dict[str, object],
        key: str,
        new_value: object,
        name: str,
    ):
        super().__init__(name)
        self._step = step
        self._target = target
        self._key = key
        self._new = new_value
        self._old = target.get(key)

    def execute(self) -> None:
        self._apply(self._new)

    def undo(self) -> None:
        self._apply(self._old)

    def _apply(self, value: object) -> None:
        self._target[self._key] = value
        if any(
            self._target is item
            for item in self._step.per_step_transformers_dicts
        ):
            self._step.per_step_transformer_changed.send(self._step)
        else:
            self._step.updated.send(self._step)


class DocumentView:
    """The editor, document, and main-thread bridge for one API call."""

    def __init__(self, context: ApiContext):
        self.context = context
        self.editor = cast(DocEditor, context.require("editor"))
        self._run_on_main = cast(
            MainThreadRunner, context.require("run_on_main")
        )

    @property
    def doc(self) -> Doc:
        return self.editor.doc

    @property
    def history(self) -> HistoryManager:
        return self.editor.history_manager

    async def on_main(self, func: Callable[..., T], *args: object) -> T:
        """Runs ``func`` on the main thread and returns its result."""
        return await asyncio.to_thread(self._run_on_main, func, *args)

    @overload
    def find(self, uid: str) -> DocItem: ...

    @overload
    def find(self, uid: str, kind: type[ItemT]) -> ItemT: ...

    def find(
        self, uid: str, kind: type[ItemT] | None = None
    ) -> DocItem | ItemT:
        item = self.doc.find_descendant_by_uid(uid)
        if item is None:
            raise ValueError(f"No item with uid '{uid}'")
        if kind is not None:
            if not isinstance(item, kind):
                raise ValueError(f"Item '{uid}' is not a {kind.__name__}")
            return item
        return item

    def find_many(self, uids: Sequence[str]) -> list[DocItem]:
        if not uids:
            raise ValueError("No uids given")
        return [self.find(uid) for uid in uids]

    def find_workflow(self, uid: str) -> Workflow:
        for workflow in self.doc.workflows:
            if workflow.uid == uid:
                return workflow
        raise ValueError(f"No workflow with uid '{uid}'")

    def find_step(self, uid: str) -> Step:
        for workflow in self.doc.workflows:
            for step in workflow.steps:
                if step.uid == uid:
                    return step
        raise ValueError(f"No step with uid '{uid}'")

    def active_setup(self) -> Setup:
        doc = self.doc
        for setup in doc.setups:
            if setup.uid == doc.active_setup_uid:
                return setup
        if not doc.setups:
            raise ValueError("The document has no setup")
        return doc.setups[0]

    def validate_targets(self, uids: Sequence[str]) -> None:
        for uid in uids:
            item = self.doc.find_descendant_by_uid(uid)
            if not isinstance(item, (WorkPiece, Group)):
                raise TypeError(f"Target '{uid}' is not a part or a group")

    def item_bounds(
        self, item: DocItem
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Machine position and world size of an item's visible content."""
        if isinstance(item, Group) and item.all_workpieces:
            targets = [cast(DocItem, child) for child in item.all_workpieces]
        else:
            targets = [item]
        position = TransformCmd.get_position_group(targets) or (0.0, 0.0)
        size = TransformCmd.get_size_group(targets) or (0.0, 0.0)
        return position, size

    def item_info(self, item: DocItem) -> ItemInfo:
        position, size = self.item_bounds(item)
        children: tuple[ItemInfo, ...] = ()
        if isinstance(item, Group):
            children = tuple(self.item_info(child) for child in item.children)
        source_file = None
        if isinstance(item, WorkPiece) and item.source_file:
            source_file = str(item.source_file)
        return ItemInfo(
            uid=item.uid,
            name=item.name,
            type=type(item).__name__,
            x=round(position[0], 3),
            y=round(position[1], 3),
            width=round(size[0], 3),
            height=round(size[1], 3),
            angle=round(item.angle, 3),
            visible=bool(getattr(item, "visible", True)),
            source_file=source_file,
            children=children,
        )

    def machine_info(self) -> MachineInfo | None:
        machine = self.editor.context.machine
        if machine is None:
            return None
        width, height = machine.axis_extents
        return MachineInfo(
            name=machine.name,
            work_area_mm=(width, height),
            x_axis_right=machine.x_axis_right,
            y_axis_down=machine.y_axis_down,
        )

    def workflow_info(self, workflow: Workflow) -> WorkflowInfo:
        return WorkflowInfo(
            uid=workflow.uid,
            name=workflow.name,
            type=type(workflow).__name__,
            type_label=workflow.TYPELABEL,
            enabled=workflow.enabled,
            setup_uid=workflow.setup_uid,
            color=workflow.color,
            target_uids=tuple(workflow.target_uids),
            steps=tuple(self.step_info(step) for step in workflow.steps),
        )

    def step_info(self, step: Step) -> StepInfo:
        settings: dict[str, object] = {}
        for var in type(step).recipe_varset().vars:
            settings[var.key] = step.recipe_value(
                var.key, getattr(step, var.key, None)
            )
        passes = self.passes_dict(step)
        if passes is not None:
            settings["passes"] = passes.get("passes", 1)
        passes_count = cast(int, passes.get("passes", 1)) if passes else None
        workflow = step.workflow
        return StepInfo(
            uid=step.uid,
            type=type(step).__name__,
            name=step.name,
            enabled=step.enabled,
            visible=step.visible,
            workflow_uid=workflow.uid if workflow else None,
            target_uids=tuple(step.target_uids),
            summary=step.get_summary(),
            passes=passes_count,
            settings=settings,
        )

    @staticmethod
    def passes_dict(step: Step) -> dict[str, object] | None:
        dicts = [
            *step.per_step_transformers_dicts,
            *step.per_workpiece_transformers_dicts,
        ]
        for target in dicts:
            if target.get("name") == MULTIPASS:
                return cast(dict[str, object], target)
        return None

    def snapshot(self) -> DocumentSnapshot:
        editor = self.editor
        doc = self.doc
        return DocumentSnapshot(
            file=str(editor.file_path) if editor.file_path else "",
            saved=editor.is_saved,
            machine=self.machine_info(),
            setups=tuple(
                SetupInfo(
                    uid=setup.uid,
                    name=setup.name,
                    active=setup.uid == doc.active_setup_uid,
                    rotary_enabled=setup.rotary_enabled,
                    stock_uids=tuple(setup.stock_uids),
                )
                for setup in doc.setups
            ),
            items=tuple(self.item_info(item) for item in doc.content_items),
            stock=tuple(
                StockInfo(
                    uid=item.uid,
                    name=item.name,
                    enabled=item.enabled,
                    material_uid=item.material_uid,
                    thickness=item.thickness,
                )
                for item in doc.stock_items
            ),
            workflows=tuple(
                self.workflow_info(workflow) for workflow in doc.workflows
            ),
        )

    def apply_settings(
        self, step: Step, settings: Mapping[str, object], name: str
    ) -> None:
        commands = self.step_commands(step, settings)
        with self.history.transaction(name) as transaction:
            for command in commands:
                transaction.execute(command)

    def step_commands(
        self, step: Step, settings: Mapping[str, object]
    ) -> list[Command]:
        allowed = set(type(step).recipe_keys()) | {"passes"}
        commands: list[Command] = []
        for key, value in settings.items():
            if key == "passes":
                target = self.passes_dict(step)
                if target is None:
                    raise ValueError(
                        f"Step '{step.name}' has no Multi-Pass transformer"
                    )
                passes = int(cast(int | float | str, value))
                if passes < 1:
                    raise ValueError("passes must be at least 1")
                commands.append(
                    DictValueCommand(
                        step, target, "passes", passes, "Set passes"
                    )
                )
                continue
            if key not in allowed:
                raise ValueError(
                    f"'{key}' is not a setting of "
                    f"{type(step).__name__}. Allowed: {sorted(allowed)}"
                )
            new_value = self.coerce(step, key, value)
            old_value = step.recipe_value(key, getattr(step, key, None))
            commands.append(
                RecipeValueCommand(
                    step, key, new_value, old_value, f"Set {key}"
                )
            )
        return commands

    @staticmethod
    def coerce(step: Step, key: str, value: object) -> object:
        var = type(step).recipe_varset().get(key)
        if var is None:
            raise ValueError(
                f"'{key}' is not a setting of {type(step).__name__}"
            )
        converter = getattr(var, "get_value_for_display", None)
        if callable(converter):
            value = converter(value)
        try:
            var.value = value
            var.validate()
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid value for '{key}': {error}") from error
        return var.value

    @staticmethod
    def import_path(raw: str) -> Path:
        path = Path(raw).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(str(path))
        return path

    @staticmethod
    def import_spec(mode: str, workflow_uid: str | None) -> ImportSpec | None:
        if mode == "auto":
            if workflow_uid is None:
                return None
            mode = "vector"
        if mode == "vector":
            return ImportSpec(
                vectorization=PassthroughSpec(
                    layer_source=LayerSource.FLAT,
                    trim_padding=0.0,
                ),
                layer_import_mode=LayerImportMode.MAP_TO_EXISTING,
                target_workflow_uid=workflow_uid,
            )
        if mode == "trace":
            return ImportSpec(TraceSpec())
        raise ValueError(
            f"Unknown import mode '{mode}'; use auto, vector or trace"
        )

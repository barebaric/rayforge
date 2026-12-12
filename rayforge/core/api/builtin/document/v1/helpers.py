"""Shared implementation details for the versioned document APIs.

The public contract of this package is the ``v1`` API objects. This
module is internal: it holds the view over the editor and the undo
commands the document, workflow, step, and recipe APIs share.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rayforge.core.api import ApiContext
from rayforge.core.group import Group
from rayforge.core.import_spec import ImportSpec, LayerImportMode
from rayforge.core.undo import Command
from rayforge.core.vectorization_spec import (
    LayerSource,
    PassthroughSpec,
    TraceSpec,
)
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.transform_cmd import TransformCmd

MULTIPASS = "MultiPassTransformer"
BASE_CONTEXT = frozenset({"editor", "run_on_main"})
EMPTY_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}
UIDS_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {"type": "string"},
    "minItems": 1,
}


class RecipeValueCommand(Command):
    """Undoable change of one recipe-eligible step attribute."""

    def __init__(
        self,
        step: Any,
        key: str,
        new_value: Any,
        old_value: Any,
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

    def _apply(self, value: Any) -> None:
        has_setter = self._step.get_recipe_setter_name(self._key)
        self._step.set_recipe_value(self._key, value)
        if not has_setter:
            self._step.updated.send(self._step)


class DictValueCommand(Command):
    """Undoable change of a transformer dict value on a step."""

    def __init__(
        self,
        step: Any,
        target: dict[str, Any],
        key: str,
        new_value: Any,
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

    def _apply(self, value: Any) -> None:
        self._target[self._key] = value
        if self._target in self._step.per_step_transformers_dicts:
            self._step.per_step_transformer_changed.send(self._step)
        else:
            self._step.updated.send(self._step)


class DocumentView:
    """The editor, document, and main-thread bridge for one API call."""

    def __init__(self, context: ApiContext):
        self.context = context
        self.editor = context.require("editor")
        self._run_on_main = context.require("run_on_main")

    @property
    def doc(self) -> Any:
        return self.editor.doc

    @property
    def history(self) -> Any:
        return self.editor.history_manager

    async def on_main(self, func: Callable[..., Any], *args: Any) -> Any:
        """Runs ``func`` on the main thread and returns its result."""
        return await asyncio.to_thread(self._run_on_main, func, *args)

    def find(self, uid: str, kind: type | None = None) -> Any:
        item = self.doc.find_descendant_by_uid(uid)
        if item is None:
            raise ValueError(f"No item with uid '{uid}'")
        if kind is not None and not isinstance(item, kind):
            raise ValueError(f"Item '{uid}' is not a {kind.__name__}")
        return item

    def find_many(self, uids: Any) -> list[Any]:
        if not isinstance(uids, list) or not uids:
            raise ValueError("No uids given")
        return [self.find(uid) for uid in uids]

    def find_workflow(self, uid: str) -> Any:
        for workflow in self.doc.workflows:
            if workflow.uid == uid:
                return workflow
        raise ValueError(f"No workflow with uid '{uid}'")

    def find_step(self, uid: str) -> Any:
        for workflow in self.doc.workflows:
            for step in workflow.steps:
                if step.uid == uid:
                    return step
        raise ValueError(f"No step with uid '{uid}'")

    def active_setup(self) -> Any:
        doc = self.doc
        for setup in doc.setups:
            if setup.uid == doc.active_setup_uid:
                return setup
        if not doc.setups:
            raise ValueError("The document has no setup")
        return doc.setups[0]

    def validate_targets(self, uids: list[str]) -> None:
        for uid in uids:
            item = self.doc.find_descendant_by_uid(uid)
            if not isinstance(item, (WorkPiece, Group)):
                raise TypeError(f"Target '{uid}' is not a part or a group")

    def item_bounds(
        self, item: Any
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Machine position and world size of an item's visible content."""
        if isinstance(item, Group) and item.all_workpieces:
            targets: list[Any] = list(item.all_workpieces)
        else:
            targets = [item]
        position = TransformCmd.get_position_group(targets) or (0.0, 0.0)
        size = TransformCmd.get_size_group(targets) or (0.0, 0.0)
        return position, size

    def item_info(self, item: Any) -> dict[str, Any]:
        position, size = self.item_bounds(item)
        info: dict[str, Any] = {
            "uid": item.uid,
            "name": item.name,
            "type": type(item).__name__,
            "x": round(position[0], 3),
            "y": round(position[1], 3),
            "width": round(size[0], 3),
            "height": round(size[1], 3),
            "angle": round(item.angle, 3),
            "visible": bool(getattr(item, "visible", True)),
        }
        if isinstance(item, WorkPiece) and item.source_file:
            info["source_file"] = str(item.source_file)
        if isinstance(item, Group):
            info["children"] = [
                self.item_info(child) for child in item.children
            ]
        return info

    def machine_info(self) -> dict[str, Any] | None:
        machine = self.editor.context.machine
        if machine is None:
            return None
        width, height = machine.axis_extents
        return {
            "name": machine.name,
            "work_area_mm": [width, height],
            "x_axis_right": machine.x_axis_right,
            "y_axis_down": machine.y_axis_down,
        }

    def workflow_info(self, workflow: Any) -> dict[str, Any]:
        return {
            "uid": workflow.uid,
            "name": workflow.name,
            "type": type(workflow).__name__,
            "type_label": workflow.TYPELABEL,
            "enabled": workflow.enabled,
            "setup_uid": workflow.setup_uid,
            "color": workflow.color,
            "target_uids": list(workflow.target_uids),
            "steps": [self.step_info(step) for step in workflow.steps],
        }

    def step_info(self, step: Any) -> dict[str, Any]:
        settings: dict[str, Any] = {}
        for var in type(step).recipe_varset().vars:
            settings[var.key] = step.recipe_value(
                var.key, getattr(step, var.key, None)
            )
        passes = self.passes_dict(step)
        if passes is not None:
            settings["passes"] = passes.get("passes", 1)
        workflow = step.workflow
        return {
            "uid": step.uid,
            "type": type(step).__name__,
            "name": step.name,
            "enabled": step.enabled,
            "visible": step.visible,
            "workflow_uid": workflow.uid if workflow else None,
            "target_uids": list(step.target_uids),
            "summary": step.get_summary(),
            "passes": passes.get("passes", 1) if passes else None,
            "settings": settings,
        }

    @staticmethod
    def passes_dict(step: Any) -> dict[str, Any] | None:
        dicts = list(step.per_step_transformers_dicts) + list(
            step.per_workpiece_transformers_dicts
        )
        for target in dicts:
            if target.get("name") == MULTIPASS:
                return target
        return None

    def snapshot(self) -> dict[str, Any]:
        editor = self.editor
        doc = self.doc
        return {
            "file": str(editor.file_path) if editor.file_path else "",
            "saved": editor.is_saved,
            "machine": self.machine_info(),
            "setups": [
                {
                    "uid": setup.uid,
                    "name": setup.name,
                    "active": setup.uid == doc.active_setup_uid,
                    "rotary_enabled": setup.rotary_enabled,
                    "stock_uids": list(setup.stock_uids),
                }
                for setup in doc.setups
            ],
            "items": [self.item_info(item) for item in doc.content_items],
            "stock": [
                {
                    "uid": item.uid,
                    "name": item.name,
                    "enabled": item.enabled,
                    "material_uid": item.material_uid,
                    "thickness": item.thickness,
                }
                for item in doc.stock_items
            ],
            "workflows": [
                self.workflow_info(workflow) for workflow in doc.workflows
            ],
        }

    def apply_settings(
        self, step: Any, settings: dict[str, Any], name: str
    ) -> None:
        commands = self.step_commands(step, settings)
        with self.history.transaction(name) as transaction:
            for command in commands:
                transaction.execute(command)

    def step_commands(
        self, step: Any, settings: dict[str, Any]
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
                passes = int(value)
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
    def coerce(step: Any, key: str, value: Any) -> Any:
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

"""The MCP tools that read and edit the open document.

Tool handlers either run on the aiohttp event loop or are handed to
the GTK main thread through :class:`ToolContext`. Anything that reads
or changes the document runs on the main thread: the model emits
blinker signals that GTK widgets listen to, and the editor's own
commands keep every change undoable.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import mimetypes
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rayforge.core.group import Group
from rayforge.core.import_spec import ImportSpec, LayerImportMode
from rayforge.core.step_registry import step_registry
from rayforge.core.undo import (
    ChangePropertyCommand,
    Command,
    ReorderListCommand,
)
from rayforge.core.vectorization_spec import (
    LayerSource,
    PassthroughSpec,
    TraceSpec,
)
from rayforge.core.workflow import default_workflow
from rayforge.core.workflow_registry import workflow_registry
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.transform_cmd import TransformCmd

from .preview import snapshot_widget_png
from .protocol import Tool

logger = logging.getLogger(__name__)

SETTLE_TIMEOUT = 60.0
MULTIPASS = "MultiPassTransformer"

_EMPTY_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}
_UIDS_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {"type": "string"},
    "minItems": 1,
}


class _RecipeValueCommand(Command):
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


class _DictValueCommand(Command):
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


class ToolContext:
    """Everything the tools need to reach the running editor."""

    def __init__(
        self,
        window: Any,
        run_on_main: Callable[..., Any],
    ):
        self.window = window
        self._run_on_main = run_on_main

    @property
    def editor(self) -> Any:
        return self.window.doc_editor

    @property
    def doc(self) -> Any:
        return self.editor.doc

    @property
    def history(self) -> Any:
        return self.editor.history_manager

    async def _on_main(self, func: Callable[..., Any], *args: Any) -> Any:
        """Run func on the GTK main thread and return its result."""
        return await asyncio.to_thread(self._run_on_main, func, *args)

    def _find(self, uid: str, kind: type | None = None) -> Any:
        item = self.doc.find_descendant_by_uid(uid)
        if item is None:
            raise ValueError(f"No item with uid '{uid}'")
        if kind is not None and not isinstance(item, kind):
            raise ValueError(f"Item '{uid}' is not a {kind.__name__}")
        return item

    def _find_many(self, uids: Any) -> list[Any]:
        if not isinstance(uids, list) or not uids:
            raise ValueError("No uids given")
        return [self._find(uid) for uid in uids]

    def _find_workflow(self, uid: str) -> Any:
        for workflow in self.doc.workflows:
            if workflow.uid == uid:
                return workflow
        raise ValueError(f"No workflow with uid '{uid}'")

    def _find_step(self, uid: str) -> Any:
        for workflow in self.doc.workflows:
            for step in workflow.steps:
                if step.uid == uid:
                    return step
        raise ValueError(f"No step with uid '{uid}'")

    def _active_setup(self) -> Any:
        doc = self.doc
        for setup in doc.setups:
            if setup.uid == doc.active_setup_uid:
                return setup
        if not doc.setups:
            raise ValueError("The document has no setup")
        return doc.setups[0]

    def _validate_targets(self, uids: list[str]) -> None:
        for uid in uids:
            item = self.doc.find_descendant_by_uid(uid)
            if not isinstance(item, (WorkPiece, Group)):
                raise TypeError(f"Target '{uid}' is not a part or a group")

    def tools(self) -> list[Tool]:
        """Build the list of tools this context offers."""
        return [
            Tool(
                name="get_document",
                title="Get document",
                description=(
                    "Read the open document: machine and work area, "
                    "setups, parts and groups with position and size, "
                    "workflows and their steps with settings."
                ),
                input_schema=_EMPTY_SCHEMA,
                handler=self.get_document,
                read_only=True,
                idempotent=True,
            ),
            Tool(
                name="import_file",
                title="Import a file",
                description=(
                    "Import an SVG, DXF, PDF, PNG, JPG or other supported "
                    "file as parts in the document. Optionally place the "
                    "imported group at a machine position or give it a "
                    "size in millimeters."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path of the file to import",
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["auto", "vector", "trace"],
                            "description": (
                                "auto lets the importer decide; vector "
                                "parses paths; trace converts a bitmap"
                            ),
                        },
                        "workflow_uid": {
                            "type": "string",
                            "description": (
                                "Add the imported parts to this workflow "
                                "instead of the first one (vector mode)"
                            ),
                        },
                        "x": {
                            "type": "number",
                            "description": (
                                "Machine x of the imported group's "
                                "bounding-box origin corner, in mm"
                            ),
                        },
                        "y": {
                            "type": "number",
                            "description": (
                                "Machine y of the imported group's "
                                "bounding-box origin corner, in mm"
                            ),
                        },
                        "width": {
                            "type": "number",
                            "description": "Target width in mm",
                        },
                        "height": {
                            "type": "number",
                            "description": "Target height in mm",
                        },
                    },
                    "required": ["path"],
                },
                handler=self.import_file,
                destructive=False,
                idempotent=False,
            ),
            Tool(
                name="transform_items",
                title="Transform parts",
                description=(
                    "Move, resize or rotate parts or groups. Positions and "
                    "sizes are machine coordinates in mm; with several "
                    "items the bounding box of the whole selection is "
                    "transformed."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "uids": _UIDS_SCHEMA,
                        "x": {
                            "type": "number",
                            "description": (
                                "Machine x of the bounding-box origin "
                                "corner, in mm"
                            ),
                        },
                        "y": {
                            "type": "number",
                            "description": (
                                "Machine y of the bounding-box origin "
                                "corner, in mm"
                            ),
                        },
                        "width": {
                            "type": "number",
                            "description": "Target width in mm",
                        },
                        "height": {
                            "type": "number",
                            "description": "Target height in mm",
                        },
                        "angle": {
                            "type": "number",
                            "description": "Rotation in degrees",
                        },
                        "keep_ratio": {
                            "type": "boolean",
                            "description": (
                                "Keep the aspect ratio when only one of "
                                "width or height is given (default true)"
                            ),
                        },
                    },
                    "required": ["uids"],
                },
                handler=self.transform_items,
                destructive=False,
                idempotent=False,
            ),
            Tool(
                name="delete_items",
                title="Delete parts",
                description=(
                    "Delete parts or groups from the document. Steps that "
                    "target them lose the target."
                ),
                input_schema={
                    "type": "object",
                    "properties": {"uids": _UIDS_SCHEMA},
                    "required": ["uids"],
                },
                handler=self.delete_items,
                destructive=True,
                idempotent=False,
            ),
            Tool(
                name="list_workflow_types",
                title="List workflow types",
                description=(
                    "List the workflow run orders: step by step or part by "
                    "part, with the label and description to use with "
                    "add_workflow and set_workflow."
                ),
                input_schema=_EMPTY_SCHEMA,
                handler=self.list_workflow_types,
                read_only=True,
                idempotent=True,
            ),
            Tool(
                name="add_workflow",
                title="Add a workflow",
                description=(
                    "Add a workflow that runs with a setup. A new workflow "
                    "has no steps yet. The workflow_type picks the run "
                    "order; it defaults to step by step."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "setup_uid": {
                            "type": "string",
                            "description": (
                                "Setup to use; defaults to the active one"
                            ),
                        },
                        "workflow_type": {
                            "type": "string",
                            "description": (
                                "Workflow class from list_workflow_types, "
                                "for example WorkflowByStep"
                            ),
                        },
                    },
                },
                handler=self.add_workflow,
                destructive=False,
                idempotent=False,
            ),
            Tool(
                name="set_workflow",
                title="Change a workflow",
                description=(
                    "Rename a workflow, enable or disable it, set its "
                    "color, or convert it to another run order."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "workflow_uid": {"type": "string"},
                        "name": {"type": "string"},
                        "enabled": {"type": "boolean"},
                        "color": {
                            "type": "string",
                            "description": "Hex color, or empty to clear",
                        },
                        "workflow_type": {
                            "type": "string",
                            "description": (
                                "Convert the workflow to this class from "
                                "list_workflow_types"
                            ),
                        },
                    },
                    "required": ["workflow_uid"],
                },
                handler=self.set_workflow,
                destructive=False,
                idempotent=False,
            ),
            Tool(
                name="list_step_types",
                title="List step types",
                description="List the operation types a step can be made of.",
                input_schema=_EMPTY_SCHEMA,
                handler=self.list_step_types,
                read_only=True,
                idempotent=True,
            ),
            Tool(
                name="add_step",
                title="Add a step",
                description=(
                    "Add an operation step to a workflow. Without "
                    "target_uids the step runs on everything the workflow "
                    "already runs for, or on every part when it is empty. "
                    "The best matching recipe is applied when one exists."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "workflow_uid": {"type": "string"},
                        "type": {
                            "type": "string",
                            "description": (
                                "Step type name from list_step_types, for "
                                "example ContourStep or EngraveStep"
                            ),
                        },
                        "name": {"type": "string"},
                        "target_uids": _UIDS_SCHEMA,
                    },
                    "required": ["workflow_uid", "type"],
                },
                handler=self.add_step,
                destructive=False,
                idempotent=False,
            ),
            Tool(
                name="remove_step",
                title="Remove a step",
                description="Remove a step from its workflow.",
                input_schema={
                    "type": "object",
                    "properties": {"step_uid": {"type": "string"}},
                    "required": ["step_uid"],
                },
                handler=self.remove_step,
                destructive=True,
                idempotent=False,
            ),
            Tool(
                name="describe_step",
                title="Describe a step",
                description=(
                    "Read one step's settings, including bounds and "
                    "choices, so they can be passed to set_step."
                ),
                input_schema={
                    "type": "object",
                    "properties": {"step_uid": {"type": "string"}},
                    "required": ["step_uid"],
                },
                handler=self.describe_step,
                read_only=True,
                idempotent=True,
            ),
            Tool(
                name="set_step",
                title="Change a step",
                description=(
                    "Rename a step, enable or disable it, change its "
                    "targets, or change settings such as power, speed and "
                    "passes in one undoable transaction."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "step_uid": {"type": "string"},
                        "name": {"type": "string"},
                        "enabled": {"type": "boolean"},
                        "visible": {"type": "boolean"},
                        "target_uids": _UIDS_SCHEMA,
                        "settings": {
                            "type": "object",
                            "description": (
                                "Setting names from describe_step, with "
                                "their new values"
                            ),
                        },
                        "passes": {
                            "type": "integer",
                            "minimum": 1,
                            "description": (
                                "Convenience for the Multi-Pass "
                                "transformer's passes setting"
                            ),
                        },
                    },
                    "required": ["step_uid"],
                },
                handler=self.set_step,
                destructive=False,
                idempotent=False,
            ),
            Tool(
                name="list_recipes",
                title="List recipes",
                description=(
                    "List the saved material recipes with their settings "
                    "and the step types they apply to."
                ),
                input_schema=_EMPTY_SCHEMA,
                handler=self.list_recipes,
                read_only=True,
                idempotent=True,
            ),
            Tool(
                name="apply_recipe",
                title="Apply a recipe",
                description=(
                    "Apply a recipe's settings to a step as one undoable "
                    "change."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "step_uid": {"type": "string"},
                        "recipe_uid": {"type": "string"},
                    },
                    "required": ["step_uid", "recipe_uid"],
                },
                handler=self.apply_recipe,
                destructive=False,
                idempotent=False,
            ),
            Tool(
                name="preview",
                title="Preview the canvas",
                description=(
                    "Render the visible canvas to a PNG and return it as "
                    "base64, so the result can be checked visually."
                ),
                input_schema=_EMPTY_SCHEMA,
                handler=self.preview,
                read_only=True,
                idempotent=True,
            ),
            Tool(
                name="save_project",
                title="Save the project",
                description=(
                    "Save the document as a .ryp project file. The path is "
                    "created if needed; a missing suffix becomes .ryp."
                ),
                input_schema={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
                handler=self.save_project,
                destructive=False,
                idempotent=True,
            ),
            Tool(
                name="undo",
                title="Undo",
                description="Undo the last document change.",
                input_schema=_EMPTY_SCHEMA,
                handler=self.undo,
                destructive=False,
                idempotent=False,
            ),
            Tool(
                name="redo",
                title="Redo",
                description="Redo the last undone document change.",
                input_schema=_EMPTY_SCHEMA,
                handler=self.redo,
                destructive=False,
                idempotent=False,
            ),
        ]

    # Read-only tools

    async def get_document(self, args: dict[str, Any]) -> Any:
        return await self._on_main(self._snapshot)

    def _snapshot(self) -> dict[str, Any]:
        editor = self.editor
        doc = self.doc
        return {
            "file": str(editor.file_path) if editor.file_path else "",
            "saved": editor.is_saved,
            "machine": self._machine_info(),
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
            "items": [self._item_info(item) for item in doc.content_items],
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
                self._workflow_info(workflow) for workflow in doc.workflows
            ],
        }

    def _machine_info(self) -> dict[str, Any] | None:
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

    def _item_info(self, item: Any) -> dict[str, Any]:
        position, size = self._item_bounds(item)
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
                self._item_info(child) for child in item.children
            ]
        return info

    @staticmethod
    def _item_bounds(
        item: Any,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Machine position and world size of an item's visible content.

        A group has no geometry of its own, so its bounds are the bounds
        of the parts it contains.
        """
        if isinstance(item, Group) and item.all_workpieces:
            targets: list[Any] = list(item.all_workpieces)
        else:
            targets = [item]
        position = TransformCmd.get_position_group(targets) or (0.0, 0.0)
        size = TransformCmd.get_size_group(targets) or (0.0, 0.0)
        return position, size

    def _workflow_info(self, workflow: Any) -> dict[str, Any]:
        return {
            "uid": workflow.uid,
            "name": workflow.name,
            "type": type(workflow).__name__,
            "type_label": workflow.TYPELABEL,
            "enabled": workflow.enabled,
            "setup_uid": workflow.setup_uid,
            "color": workflow.color,
            "target_uids": list(workflow.target_uids),
            "targets": [target.to_dict() for target in workflow.targets],
            "steps": [self._step_info(step) for step in workflow.steps],
        }

    def _step_info(self, step: Any) -> dict[str, Any]:
        settings: dict[str, Any] = {}
        for var in type(step).recipe_varset().vars:
            settings[var.key] = step.recipe_value(
                var.key, getattr(step, var.key, None)
            )
        passes = self._passes_dict(step)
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
            "targets": [target.to_dict() for target in step.targets],
            "summary": step.get_summary(),
            "passes": passes.get("passes", 1) if passes else None,
            "settings": settings,
        }

    @staticmethod
    def _passes_dict(step: Any) -> dict[str, Any] | None:
        dicts = list(step.per_step_transformers_dicts) + list(
            step.per_workpiece_transformers_dicts
        )
        for target in dicts:
            if target.get("name") == MULTIPASS:
                return target
        return None

    async def list_step_types(self, args: dict[str, Any]) -> Any:
        return await self._on_main(self._step_types)

    @staticmethod
    def _step_types() -> list[dict[str, Any]]:
        return [
            {
                "type": name,
                "label": step_class.TYPELABEL,
                "hidden": step_class.HIDDEN,
                "needs_workpieces": step_class.needs_workpieces,
            }
            for name, step_class in sorted(step_registry.all_steps().items())
        ]

    async def list_recipes(self, args: dict[str, Any]) -> Any:
        return await self._on_main(self._recipes)

    def _recipes(self) -> list[dict[str, Any]]:
        manager = self.editor.context.recipe_mgr
        if manager is None:
            return []
        return [
            {
                "uid": recipe.uid,
                "name": recipe.name,
                "description": recipe.description,
                "step_types": list(recipe.target_step_types),
                "material_uid": recipe.material_uid,
                "min_thickness_mm": recipe.min_thickness_mm,
                "max_thickness_mm": recipe.max_thickness_mm,
                "settings": recipe.get_applied_settings(),
            }
            for recipe in manager.get_all_recipes()
        ]

    async def describe_step(self, args: dict[str, Any]) -> Any:
        return await self._on_main(self._describe_step, args["step_uid"])

    def _describe_step(self, step_uid: str) -> dict[str, Any]:
        step = self._find_step(step_uid)
        settings = []
        for var in type(step).recipe_varset().vars:
            entry = var.to_dict(include_value=True)
            entry["value"] = step.recipe_value(
                var.key, getattr(step, var.key, None)
            )
            settings.append(entry)
        passes = self._passes_dict(step)
        return {
            **self._step_info(step),
            "settings": settings,
            "passes_available": passes is not None,
        }

    # Editing tools

    async def import_file(self, args: dict[str, Any]) -> Any:
        path = self._import_path(args["path"])
        mode = args.get("mode", "auto")
        workflow_uid = args.get("workflow_uid")
        if workflow_uid is not None:
            await self._on_main(self._find_workflow, workflow_uid)
        spec = self._import_spec(mode, workflow_uid)

        mime_type, _ = mimetypes.guess_type(path)
        mime_type = self.editor.file.resolve_import_mime_type(path, mime_type)
        result = await self.editor.file._load_file_async(path, mime_type, spec)
        if (
            result is None
            or result.payload is None
            or not result.payload.items
        ):
            raise ValueError(f"The importer produced no items for {path.name}")

        def finalize() -> list[str]:
            before = {item.uid for item in self.doc.content_items}
            self.editor.file._finalize_import_on_main_thread(
                result.payload, path, None, spec
            )
            return [
                item.uid
                for item in self.doc.content_items
                if item.uid not in before
            ]

        uids = await self._on_main(finalize)
        if uids and any(
            args.get(key) is not None for key in ("x", "y", "width", "height")
        ):
            await self._on_main(
                self._transform_items,
                {
                    "uids": uids,
                    **{
                        key: args[key]
                        for key in ("x", "y", "width", "height")
                        if args.get(key) is not None
                    },
                },
            )
        return await self._on_main(
            lambda: [self._item_info(self._find(uid)) for uid in uids]
        )

    @staticmethod
    def _import_path(raw: str) -> Path:
        path = Path(raw).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(str(path))
        return path

    @staticmethod
    def _import_spec(mode: str, workflow_uid: str | None) -> ImportSpec | None:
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

    async def transform_items(self, args: dict[str, Any]) -> Any:
        return await self._on_main(self._transform_items, args)

    def _transform_items(self, args: dict[str, Any]) -> Any:
        items = self._find_many(args.get("uids"))
        x = args.get("x")
        y = args.get("y")
        width = args.get("width")
        height = args.get("height")
        angle = args.get("angle")
        if all(value is None for value in (x, y, width, height, angle)):
            raise ValueError(
                "Nothing to change; give a position, size or angle"
            )
        for name, value in (("width", width), ("height", height)):
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be greater than zero")

        transform = self.editor.transform
        if width is not None or height is not None:
            transform.set_size_group(
                items,
                width,
                height,
                fixed_ratio=bool(args.get("keep_ratio", True)),
            )
        if angle is not None:
            transform.set_angle_group(items, float(angle))
        if x is not None or y is not None:
            current_x, current_y = transform.get_position_group(items) or (
                0.0,
                0.0,
            )
            transform.set_position_group(
                items,
                current_x if x is None else float(x),
                current_y if y is None else float(y),
            )
        return [self._item_info(item) for item in items]

    async def delete_items(self, args: dict[str, Any]) -> Any:
        return await self._on_main(self._delete_items, args.get("uids"))

    def _delete_items(self, uids: Any) -> dict[str, Any]:
        items = self._find_many(uids)
        self.editor.edit.remove_items(items)
        return {"deleted": [item.uid for item in items]}

    async def list_workflow_types(self, args: dict[str, Any]) -> Any:
        return await self._on_main(self._workflow_types)

    @staticmethod
    def _workflow_types() -> list[dict[str, Any]]:
        default = workflow_registry.default()
        return [
            {
                "type": workflow_class.__name__,
                "label": workflow_class.TYPELABEL,
                "description": workflow_class.DESCRIPTION,
                "default": workflow_class is default,
            }
            for workflow_class in workflow_registry.all()
        ]

    async def add_workflow(self, args: dict[str, Any]) -> Any:
        return await self._on_main(self._add_workflow, args)

    def _add_workflow(self, args: dict[str, Any]) -> dict[str, Any]:
        setup_uid = args.get("setup_uid")
        if setup_uid is not None:
            setup = None
            for candidate in self.doc.setups:
                if candidate.uid == setup_uid:
                    setup = candidate
                    break
            if setup is None:
                raise ValueError(f"No setup with uid '{setup_uid}'")
        else:
            setup = self._active_setup()
        name = args.get("name") or "Workflow"
        workflow_type = args.get("workflow_type")
        if workflow_type is None:
            workflow = default_workflow(name)
        else:
            workflow_class = workflow_registry.get(workflow_type)
            if workflow_class is None:
                raise ValueError(f"Unknown workflow type '{workflow_type}'")
            workflow = workflow_class(name)
        self.editor.workflow.add_workflow(setup, workflow)
        return self._workflow_info(workflow)

    async def set_workflow(self, args: dict[str, Any]) -> Any:
        return await self._on_main(self._set_workflow, args)

    def _set_workflow(self, args: dict[str, Any]) -> dict[str, Any]:
        workflow = self._find_workflow(args["workflow_uid"])
        workflow_type = args.get("workflow_type")
        if workflow_type is not None:
            workflow_class = workflow_registry.get(workflow_type)
            if workflow_class is None:
                raise ValueError(f"Unknown workflow type '{workflow_type}'")
            self.editor.workflow.set_workflow_type(workflow, workflow_class)
            workflow = self._find_workflow(args["workflow_uid"])
        name = args.get("name")
        if name:
            self.editor.workflow.rename_workflow(workflow, name)
        enabled = args.get("enabled")
        if enabled is not None:
            self.editor.workflow.set_workflow_enabled(workflow, bool(enabled))
        color = args.get("color")
        if color is not None:
            self.editor.workflow.set_workflow_color(workflow, color or None)
        return self._workflow_info(workflow)

    async def add_step(self, args: dict[str, Any]) -> Any:
        return await self._on_main(self._add_step, args)

    def _add_step(self, args: dict[str, Any]) -> dict[str, Any]:
        workflow = self._find_workflow(args["workflow_uid"])
        step_class = step_registry.get(args["type"])
        if step_class is None:
            raise ValueError(f"Unknown step type '{args['type']}'")
        step = step_class.create(self.editor.context)
        name = args.get("name")
        if name:
            step.set_name(name)
        target_uids = args.get("target_uids")
        if target_uids is not None:
            self._validate_targets(target_uids)
            step.set_target_uids(target_uids)
        elif step.needs_workpieces and not step.target_uids:
            uids = workflow.target_uids
            if not uids:
                uids = [part.uid for part in self.doc.all_workpieces]
            step.set_target_uids(uids)
        self.editor.step.apply_best_recipe_to_step(step)
        command = ReorderListCommand(
            target_obj=workflow,
            list_property_name="steps",
            new_list=[*workflow.steps, step],
            setter_method_name="set_steps",
            name=f"Add step '{step.name}'",
        )
        self.history.execute(command)
        return self._step_info(step)

    async def remove_step(self, args: dict[str, Any]) -> Any:
        return await self._on_main(self._remove_step, args["step_uid"])

    def _remove_step(self, step_uid: str) -> dict[str, Any]:
        step = self._find_step(step_uid)
        info = self._step_info(step)
        self.editor.step.delete_step(step)
        return {"removed": info}

    async def set_step(self, args: dict[str, Any]) -> Any:
        return await self._on_main(self._set_step, args)

    def _set_step(self, args: dict[str, Any]) -> dict[str, Any]:
        step = self._find_step(args["step_uid"])
        name = args.get("name")
        if name:
            self.editor.step.rename_step(step, name)
        enabled = args.get("enabled")
        if enabled is not None:
            self.editor.step.set_step_enabled(step, bool(enabled))
        visible = args.get("visible")
        if visible is not None:
            self.editor.edit.set_item_visibility(step, bool(visible))
        target_uids = args.get("target_uids")
        if target_uids is not None:
            self._validate_targets(target_uids)
            self.editor.step.set_step_targets(step, target_uids)

        settings = dict(args.get("settings") or {})
        passes = args.get("passes")
        if passes is not None:
            settings["passes"] = passes
        if settings:
            self._apply_settings(step, settings, "Change step settings")
        return self._step_info(step)

    def _apply_settings(
        self, step: Any, settings: dict[str, Any], name: str
    ) -> None:
        commands = self._step_commands(step, settings)
        with self.history.transaction(name) as transaction:
            for command in commands:
                transaction.execute(command)

    def _step_commands(
        self, step: Any, settings: dict[str, Any]
    ) -> list[Command]:
        allowed = set(type(step).recipe_keys()) | {"passes"}
        commands: list[Command] = []
        for key, value in settings.items():
            if key == "passes":
                target = self._passes_dict(step)
                if target is None:
                    raise ValueError(
                        f"Step '{step.name}' has no Multi-Pass transformer"
                    )
                passes = int(value)
                if passes < 1:
                    raise ValueError("passes must be at least 1")
                commands.append(
                    _DictValueCommand(
                        step, target, "passes", passes, "Set passes"
                    )
                )
                continue
            if key not in allowed:
                raise ValueError(
                    f"'{key}' is not a setting of "
                    f"{type(step).__name__}. Allowed: {sorted(allowed)}"
                )
            new_value = self._coerce(step, key, value)
            old_value = step.recipe_value(key, getattr(step, key, None))
            commands.append(
                _RecipeValueCommand(
                    step, key, new_value, old_value, f"Set {key}"
                )
            )
        return commands

    @staticmethod
    def _coerce(step: Any, key: str, value: Any) -> Any:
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

    async def apply_recipe(self, args: dict[str, Any]) -> Any:
        return await self._on_main(self._apply_recipe, args)

    def _apply_recipe(self, args: dict[str, Any]) -> dict[str, Any]:
        step = self._find_step(args["step_uid"])
        manager = self.editor.context.recipe_mgr
        recipe = None
        if manager is not None:
            recipe = manager.get_recipe_by_id(args["recipe_uid"])
        if recipe is None:
            raise ValueError(f"No recipe '{args['recipe_uid']}'")
        settings = recipe.get_settings_for_step(step)
        commands = self._step_commands(step, settings)
        commands.append(
            ChangePropertyCommand(
                target=step,
                property_name="applied_recipe_uid",
                new_value=recipe.uid,
                name=f"Mark recipe '{recipe.name}'",
            )
        )
        with self.history.transaction(
            f"Apply recipe '{recipe.name}'"
        ) as transaction:
            for command in commands:
                transaction.execute(command)
        return self._step_info(step)

    async def preview(self, args: dict[str, Any]) -> Any:
        settled = False
        try:
            await self.editor.wait_until_settled(SETTLE_TIMEOUT)
            settled = True
        except TimeoutError:
            logger.warning("The document did not settle before the preview")
        png = await self._on_main(snapshot_widget_png, self.window.surface)
        return {
            "png_base64": base64.b64encode(png).decode("ascii"),
            "settled": settled,
        }

    async def save_project(self, args: dict[str, Any]) -> Any:
        path = Path(args["path"]).expanduser().resolve()
        if path.suffix != ".ryp":
            path = path.with_suffix(".ryp")
        saved = await self._on_main(
            self.editor.file.save_project_to_path, path
        )
        if not saved:
            raise ValueError(f"Could not save the project to {path}")
        return {"path": str(path)}

    async def undo(self, args: dict[str, Any]) -> Any:
        return await self._on_main(self._history_step, "undo")

    async def redo(self, args: dict[str, Any]) -> Any:
        return await self._on_main(self._history_step, "redo")

    def _history_step(self, direction: str) -> dict[str, Any]:
        history = self.history
        can = history.can_undo() if direction == "undo" else history.can_redo()
        if not can:
            return {"done": False}
        getattr(history, direction)()
        return {"done": True}

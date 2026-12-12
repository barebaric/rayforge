"""Step operations for the ``step`` v1 API."""

from __future__ import annotations

from typing import Any

from rayforge.core.step_registry import step_registry
from rayforge.core.undo import ReorderListCommand

from ...document.v1.helpers import DocumentView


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


class StepOperations:
    """Handlers for operation steps inside a workflow."""

    async def list_types(self, context, _args: dict[str, Any]) -> Any:
        view = DocumentView(context)
        return await view.on_main(_step_types)

    async def add(self, context, args: dict[str, Any]) -> Any:
        view = DocumentView(context)
        return await view.on_main(self._add, view, args)

    def _add(self, view: DocumentView, args: dict[str, Any]) -> Any:
        workflow = view.find_workflow(args["workflow_uid"])
        step_class = step_registry.get(args["type"])
        if step_class is None:
            raise ValueError(f"Unknown step type '{args['type']}'")
        step = step_class.create(view.editor.context)
        name = args.get("name")
        if name:
            step.set_name(name)
        target_uids = args.get("target_uids")
        if target_uids is not None:
            view.validate_targets(target_uids)
            step.set_target_uids(target_uids)
        elif step.needs_workpieces and not step.target_uids:
            uids = workflow.target_uids
            if not uids:
                uids = [part.uid for part in view.doc.all_workpieces]
            step.set_target_uids(uids)
        view.editor.step.apply_best_recipe_to_step(step)
        command = ReorderListCommand(
            target_obj=workflow,
            list_property_name="steps",
            new_list=[*workflow.steps, step],
            setter_method_name="set_steps",
            name=f"Add step '{step.name}'",
        )
        view.history.execute(command)
        return view.step_info(step)

    async def remove(self, context, args: dict[str, Any]) -> Any:
        view = DocumentView(context)
        return await view.on_main(self._remove, view, args["step_uid"])

    def _remove(self, view: DocumentView, step_uid: str) -> Any:
        step = view.find_step(step_uid)
        info = view.step_info(step)
        view.editor.step.delete_step(step)
        return {"removed": info}

    async def describe(self, context, args: dict[str, Any]) -> Any:
        view = DocumentView(context)
        return await view.on_main(self._describe, view, args["step_uid"])

    def _describe(self, view: DocumentView, step_uid: str) -> Any:
        step = view.find_step(step_uid)
        settings = []
        for var in type(step).recipe_varset().vars:
            entry = var.to_dict(include_value=True)
            entry["value"] = step.recipe_value(
                var.key, getattr(step, var.key, None)
            )
            settings.append(entry)
        passes = view.passes_dict(step)
        return {
            **view.step_info(step),
            "settings": settings,
            "passes_available": passes is not None,
        }

    async def set(self, context, args: dict[str, Any]) -> Any:
        view = DocumentView(context)
        return await view.on_main(self._set, view, args)

    def _set(self, view: DocumentView, args: dict[str, Any]) -> Any:
        step = view.find_step(args["step_uid"])
        name = args.get("name")
        if name:
            view.editor.step.rename_step(step, name)
        enabled = args.get("enabled")
        if enabled is not None:
            view.editor.step.set_step_enabled(step, bool(enabled))
        visible = args.get("visible")
        if visible is not None:
            view.editor.edit.set_item_visibility(step, bool(visible))
        target_uids = args.get("target_uids")
        if target_uids is not None:
            view.validate_targets(target_uids)
            view.editor.step.set_step_targets(step, target_uids)

        settings = dict(args.get("settings") or {})
        passes = args.get("passes")
        if passes is not None:
            settings["passes"] = passes
        if settings:
            view.apply_settings(step, settings, "Change step settings")
        return view.step_info(step)

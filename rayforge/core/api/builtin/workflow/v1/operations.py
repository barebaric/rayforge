"""Workflow operations for the ``workflow`` v1 API."""

from __future__ import annotations

from typing import Any

from rayforge.core.workflow import default_workflow
from rayforge.core.workflow_registry import workflow_registry

from ...document.v1.helpers import DocumentView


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


class WorkflowOperations:
    """Handlers for workflows on the active setup."""

    async def list_types(self, context, _args: dict[str, Any]) -> Any:
        view = DocumentView(context)
        return await view.on_main(_workflow_types)

    async def add(self, context, args: dict[str, Any]) -> Any:
        view = DocumentView(context)
        return await view.on_main(self._add, view, args)

    def _add(self, view: DocumentView, args: dict[str, Any]) -> Any:
        setup_uid = args.get("setup_uid")
        if setup_uid is not None:
            setup = None
            for candidate in view.doc.setups:
                if candidate.uid == setup_uid:
                    setup = candidate
                    break
            if setup is None:
                raise ValueError(f"No setup with uid '{setup_uid}'")
        else:
            setup = view.active_setup()
        name = args.get("name") or "Workflow"
        workflow_type = args.get("workflow_type")
        if workflow_type is None:
            workflow = default_workflow(name)
        else:
            workflow_class = workflow_registry.get(workflow_type)
            if workflow_class is None:
                raise ValueError(f"Unknown workflow type '{workflow_type}'")
            workflow = workflow_class(name)
        view.editor.workflow.add_workflow(setup, workflow)
        return view.workflow_info(workflow)

    async def set(self, context, args: dict[str, Any]) -> Any:
        view = DocumentView(context)
        return await view.on_main(self._set, view, args)

    def _set(self, view: DocumentView, args: dict[str, Any]) -> Any:
        workflow = view.find_workflow(args["workflow_uid"])
        workflow_type = args.get("workflow_type")
        if workflow_type is not None:
            workflow_class = workflow_registry.get(workflow_type)
            if workflow_class is None:
                raise ValueError(f"Unknown workflow type '{workflow_type}'")
            view.editor.workflow.set_workflow_type(workflow, workflow_class)
            workflow = view.find_workflow(args["workflow_uid"])
        name = args.get("name")
        if name:
            view.editor.workflow.rename_workflow(workflow, name)
        enabled = args.get("enabled")
        if enabled is not None:
            view.editor.workflow.set_workflow_enabled(workflow, bool(enabled))
        color = args.get("color")
        if color is not None:
            view.editor.workflow.set_workflow_color(workflow, color or None)
        return view.workflow_info(workflow)

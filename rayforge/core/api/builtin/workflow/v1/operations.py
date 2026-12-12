"""Workflow operations for the ``workflow`` v1 API."""

from __future__ import annotations

from rayforge.core.api import ApiContext
from rayforge.core.setup import Setup
from rayforge.core.workflow import Workflow, default_workflow
from rayforge.core.workflow_registry import workflow_registry

from ...document.v1.helpers import DocumentView
from .params import AddWorkflowParams, SetWorkflowParams
from .results import WorkflowInfo, WorkflowTypeInfo


def _workflow_types() -> tuple[WorkflowTypeInfo, ...]:
    default = workflow_registry.default()
    return tuple(
        WorkflowTypeInfo(
            type=workflow_class.__name__,
            label=workflow_class.TYPELABEL,
            description=workflow_class.DESCRIPTION,
            default=workflow_class is default,
        )
        for workflow_class in workflow_registry.all()
    )


class WorkflowOperations:
    """Handlers for workflows on the active setup."""

    async def list_types(
        self, context: ApiContext, _params: object
    ) -> tuple[WorkflowTypeInfo, ...]:
        view = DocumentView(context)
        return await view.on_main(_workflow_types)

    async def add(
        self, context: ApiContext, params: AddWorkflowParams
    ) -> WorkflowInfo:
        view = DocumentView(context)
        return await view.on_main(self._add, view, params)

    def _add(
        self, view: DocumentView, params: AddWorkflowParams
    ) -> WorkflowInfo:
        setup: Setup | None = None
        if params.setup_uid is not None:
            for candidate in view.doc.setups:
                if candidate.uid == params.setup_uid:
                    setup = candidate
                    break
            if setup is None:
                raise ValueError(f"No setup with uid '{params.setup_uid}'")
        else:
            setup = view.active_setup()
        name = params.name or "Workflow"
        workflow: Workflow
        if params.workflow_type is None:
            workflow = default_workflow(name)
        else:
            workflow_class = workflow_registry.get(params.workflow_type)
            if workflow_class is None:
                raise ValueError(
                    f"Unknown workflow type '{params.workflow_type}'"
                )
            workflow = workflow_class(name)
        view.editor.workflow.add_workflow(setup, workflow)
        return view.workflow_info(workflow)

    async def set(
        self, context: ApiContext, params: SetWorkflowParams
    ) -> WorkflowInfo:
        view = DocumentView(context)
        return await view.on_main(self._set, view, params)

    def _set(
        self, view: DocumentView, params: SetWorkflowParams
    ) -> WorkflowInfo:
        workflow = view.find_workflow(params.workflow_uid)
        if params.workflow_type is not None:
            workflow_class = workflow_registry.get(params.workflow_type)
            if workflow_class is None:
                raise ValueError(
                    f"Unknown workflow type '{params.workflow_type}'"
                )
            view.editor.workflow.set_workflow_type(workflow, workflow_class)
            workflow = view.find_workflow(params.workflow_uid)
        if params.name:
            view.editor.workflow.rename_workflow(workflow, params.name)
        if params.enabled is not None:
            view.editor.workflow.set_workflow_enabled(workflow, params.enabled)
        if params.color is not None:
            view.editor.workflow.set_workflow_color(
                workflow, params.color or None
            )
        return view.workflow_info(workflow)

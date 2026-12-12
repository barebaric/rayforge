"""Step operations for the ``step`` v1 API."""

from __future__ import annotations

from rayforge.core.api import ApiContext
from rayforge.core.step import Step
from rayforge.core.step_registry import step_registry
from rayforge.core.undo import ReorderListCommand
from rayforge.core.workflow import Workflow

from ...document.v1.helpers import DocumentView
from .params import (
    AddStepParams,
    DescribeStepParams,
    RemoveStepParams,
    SetStepParams,
)
from .results import (
    RemovedStep,
    StepDescription,
    StepInfo,
    StepTypeInfo,
)


def _step_types() -> tuple[StepTypeInfo, ...]:
    return tuple(
        StepTypeInfo(
            type=name,
            label=step_class.TYPELABEL,
            hidden=step_class.HIDDEN,
            needs_workpieces=step_class.needs_workpieces,
        )
        for name, step_class in sorted(step_registry.all_steps().items())
    )


class StepOperations:
    """Handlers for operation steps inside a workflow."""

    async def list_types(
        self, context: ApiContext, _params: object
    ) -> tuple[StepTypeInfo, ...]:
        view = DocumentView(context)
        return await view.on_main(_step_types)

    async def add(
        self, context: ApiContext, params: AddStepParams
    ) -> StepInfo:
        view = DocumentView(context)
        return await view.on_main(self._add, view, params)

    def _add(self, view: DocumentView, params: AddStepParams) -> StepInfo:
        workflow: Workflow = view.find_workflow(params.workflow_uid)
        step_class = step_registry.get(params.type)
        if step_class is None:
            raise ValueError(f"Unknown step type '{params.type}'")
        step: Step = step_class.create(view.editor.context)
        if params.name:
            step.set_name(params.name)
        if params.target_uids is not None:
            view.validate_targets(params.target_uids)
            step.set_target_uids(list(params.target_uids))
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

    async def remove(
        self, context: ApiContext, params: RemoveStepParams
    ) -> RemovedStep:
        view = DocumentView(context)
        return await view.on_main(self._remove, view, params)

    def _remove(
        self, view: DocumentView, params: RemoveStepParams
    ) -> RemovedStep:
        step = view.find_step(params.step_uid)
        info = view.step_info(step)
        view.editor.step.delete_step(step)
        return RemovedStep(removed=info)

    async def describe(
        self, context: ApiContext, params: DescribeStepParams
    ) -> StepDescription:
        view = DocumentView(context)
        return await view.on_main(self._describe, view, params)

    def _describe(
        self, view: DocumentView, params: DescribeStepParams
    ) -> StepDescription:
        step = view.find_step(params.step_uid)
        settings: list[dict[str, object]] = []
        for var in type(step).recipe_varset().vars:
            entry = var.to_dict(include_value=True)
            entry["value"] = step.recipe_value(
                var.key, getattr(step, var.key, None)
            )
            settings.append(entry)
        passes = view.passes_dict(step)
        return StepDescription(
            step=view.step_info(step),
            settings=tuple(settings),
            passes_available=passes is not None,
        )

    async def set(
        self, context: ApiContext, params: SetStepParams
    ) -> StepInfo:
        view = DocumentView(context)
        return await view.on_main(self._set, view, params)

    def _set(self, view: DocumentView, params: SetStepParams) -> StepInfo:
        step = view.find_step(params.step_uid)
        if params.name:
            view.editor.step.rename_step(step, params.name)
        if params.enabled is not None:
            view.editor.step.set_step_enabled(step, params.enabled)
        if params.visible is not None:
            view.editor.edit.set_item_visibility(step, params.visible)
        if params.target_uids is not None:
            view.validate_targets(params.target_uids)
            view.editor.step.set_step_targets(step, list(params.target_uids))

        settings = dict(params.settings or {})
        if params.passes is not None:
            settings["passes"] = params.passes
        if settings:
            view.apply_settings(step, settings, "Change step settings")
        return view.step_info(step)

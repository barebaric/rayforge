from __future__ import annotations

import logging
from gettext import gettext as _
from typing import TYPE_CHECKING, Any

from ..core.color_preset import get_color_preset_mgr
from ..core.step_registry import step_registry
from ..core.undo import (
    ChangePropertyCommand,
    DictItemCommand,
    ReorderListCommand,
)
from ..core.vectorization_spec import LayerSource, PassthroughSpec

if TYPE_CHECKING:
    from ..core.recipe import Recipe
    from ..core.step import Step
    from ..core.workflow import Workflow
    from ..core.workpiece import WorkPiece
    from .editor import DocEditor


logger = logging.getLogger(__name__)


class StepCmd:
    """Handles commands related to step settings."""

    def __init__(self, editor: DocEditor):
        self._editor = editor
        self._context = editor.context

    def set_step_param(
        self,
        target_dict: dict[str, Any],
        key: str,
        new_value: Any,
        name: str,
        on_change_callback: Any = None,
    ):
        """
        Sets a parameter in a step's dictionary with an undoable command.

        Args:
            target_dict: The dictionary to modify.
            key: The key of the parameter to set.
            new_value: The new value for the parameter.
            name: The name of the command for the undo stack.
            on_change_callback: A callback to execute after the command.
        """
        # Check if the value is a float and compare with a tolerance
        if isinstance(new_value, float):
            old_value = target_dict.get(key)
            if old_value is None:
                pass
            elif (
                isinstance(old_value, (int, float))
                and abs(new_value - old_value) < 1e-6
            ):
                return
        elif new_value == target_dict.get(key):
            return

        command = DictItemCommand(
            target_dict=target_dict,
            key=key,
            new_value=new_value,
            name=name,
            on_change_callback=on_change_callback,
        )
        self._editor.history_manager.execute(command)

    def apply_best_recipe_to_step(self, step: Step):
        """
        Finds the best matching recipe for a given step and applies its
        settings. This modifies the step object directly and is not undoable
        by itself; it should be called before the step is added to the
        document via an undoable command.
        """
        # Get the stock items from the document
        stock_items = self._editor.doc.stock_items
        machine = self._context.machine

        # Query the RecipeManager for the best match for this step type.
        matching_recipes: list = []
        recipe_mgr = self._context.recipe_mgr
        if recipe_mgr is not None:
            matching_recipes = recipe_mgr.find_recipes(
                stock_items=stock_items,
                machine=machine,
                step_type=type(step).__name__,
            )

        # If matching_recipes is not empty, apply the best one
        if matching_recipes:
            best_recipe = matching_recipes[0]
            logger.info(
                f"Applying best recipe '{best_recipe.name}' to new step."
            )
            # Apply the settings to the step object. Names are gated
            # through the step type's recipe_keys allowlist; the step
            # itself decides how to apply each value (setter when
            # available, plain assignment otherwise).
            for key, value in best_recipe.get_settings_for_step(step).items():
                step.set_recipe_value(key, value)

            # Apply transformer settings directly to the freshly-created
            # step. Per-workpiece and per-step dicts are mutated in place.
            self._apply_recipe_transformers_to_step(step, best_recipe)

            # Store a reference to the applied recipe
            step.applied_recipe_uid = best_recipe.uid

    @staticmethod
    def _apply_recipe_transformers_to_step(step: Step, recipe: Recipe) -> None:
        """Apply a recipe's transformer settings to a fresh step.

        Direct mutation of the step's per-workpiece and per-step
        transformer dicts, used by the auto-apply path. For each recipe
        transformer dict with ``recipe_apply=True``, update the step's
        matching dict (by name) with ``enabled`` and the transformer's
        params. Only param keys the step's dict already declares are
        written (recipe files are user-provided).
        """
        step_dicts_by_name: dict[str, dict] = {}
        for d in list(step.per_workpiece_transformers_dicts) + list(
            step.per_step_transformers_dicts
        ):
            name = d.get("name")
            if name and name not in step_dicts_by_name:
                step_dicts_by_name[name] = d

        for recipe_dict in recipe.transformer_dicts or []:
            if not recipe_dict.get("recipe_apply", True):
                continue
            name = recipe_dict.get("name")
            if not name:
                continue
            step_dict = step_dicts_by_name.get(name)
            if step_dict is None:
                continue
            for key, value in recipe_dict.items():
                if key in ("name", "recipe_apply"):
                    continue
                if key not in step_dict:
                    continue
                step_dict[key] = value

    def rename_step(self, step: Step, new_name: str):
        """Renames a step with an undoable command."""
        if new_name == step.name:
            return
        cmd = ChangePropertyCommand(
            target=step,
            property_name="name",
            new_value=new_name,
            setter_method_name="set_name",
            name=_("Rename step"),
        )
        self._editor.history_manager.execute(cmd)

    def delete_step(self, step: Step):
        """Deletes a step with an undoable command."""
        workflow = step.workflow
        if workflow is None:
            return
        remaining = [item for item in workflow.steps if item is not step]
        cmd = ReorderListCommand(
            target_obj=workflow,
            list_property_name="steps",
            new_list=remaining,
            setter_method_name="set_steps",
            name=_("Remove step '{name}'").format(name=step.name),
        )
        self._editor.history_manager.execute(cmd)

    def move_step(
        self, step: Step, target: Workflow, before: Step | None
    ) -> None:
        """Moves *step* into *target*, placing it before *before*.

        The step leaves its current workflow and joins the target as one
        undoable action, so a dragged step cannot end up in both lists.
        ``before`` of ``None`` appends. Moving within one workflow is a
        reorder.
        """
        source = step.workflow
        if source is None:
            return
        if source is target and before is step:
            return
        with self._editor.doc.history_manager.transaction(_("Move step")):
            if source is not target:
                self._editor.history_manager.execute(
                    ReorderListCommand(
                        target_obj=source,
                        list_property_name="steps",
                        new_list=[
                            item for item in source.steps if item is not step
                        ],
                        setter_method_name="set_steps",
                        name=_("Remove step from workflow"),
                    )
                )
            order = [item for item in target.steps if item is not step]
            if before is None:
                order.append(step)
            else:
                order.insert(order.index(before), step)
            self._editor.history_manager.execute(
                ReorderListCommand(
                    target_obj=target,
                    list_property_name="steps",
                    new_list=order,
                    setter_method_name="set_steps",
                    name=_("Move step"),
                )
            )

    def set_step_enabled(self, step: Step, enabled: bool):
        """Includes or excludes a step's work from the generated job.

        This is separate from visibility: a hidden step still runs, it
        is only drawn differently. Only disabling removes its work.
        """
        if enabled == step.enabled:
            return
        cmd = ChangePropertyCommand(
            target=step,
            property_name="enabled",
            new_value=enabled,
            setter_method_name="set_enabled",
            on_change_callback=self._editor.pipeline.invalidate_job_output,
            name=_("Toggle step"),
        )
        self._editor.history_manager.execute(cmd)

    def set_step_color(self, step: Step, color: str | None):
        """Sets this step's own operation color, or None to fall back to
        the workflow's, undoably."""
        if step.color == color:
            return
        cmd = ChangePropertyCommand(
            target=step,
            property_name="color",
            new_value=color,
            setter_method_name="set_color",
            name=_("Change step color"),
            coalesce=False,
        )
        self._editor.history_manager.execute(cmd)

    def set_step_targets(self, step: Step, target_uids: list[str]) -> None:
        """Sets the targets this step operates on, undoably.

        A target is a part or a group of parts. An empty list means the
        step operates on no targets.

        A simple structure keeps one target list on the workflow, so
        editing any of its steps edits that shared list: the step's own
        list is not what its run reads, and writing it would silently do
        nothing.
        """
        uids = list(dict.fromkeys(target_uids))
        workflow = step.workflow
        if workflow is not None and workflow.SHARED_TARGET_LIST:
            if workflow.target_uids == uids:
                return
            self._editor.workflow.set_workflow_targets(workflow, uids)
            return
        if step.target_uids == uids:
            return
        cmd = ChangePropertyCommand(
            target=step,
            property_name="target_uids",
            new_value=uids,
            setter_method_name="set_target_uids",
            name=_("Change step targets"),
            coalesce=False,
        )
        self._editor.history_manager.execute(cmd)

    def assign_workpiece_to_first_step(self, workpiece: WorkPiece) -> None:
        """Adds a part to the first step of the first workflow, if any.

        Newly created parts (e.g. a freshly drawn sketch) join the first
        step so the document's existing workflow processes them without
        manual assignment. Does nothing when the document has no step
        yet.
        """
        workflows = self._editor.doc.workflows
        if not workflows:
            return
        steps = workflows[0].steps
        if not steps:
            return
        step = steps[0]
        self.set_step_targets(step, [*step.target_uids, workpiece.uid])

    def initialize_default_steps(self):
        """
        Adds a default Contour step to the first workflow if it has no
        steps.

        Called on application startup or when a new empty document is
        created.
        """
        doc = self._editor.doc
        workflows = doc.workflows
        if not workflows or workflows[0].has_steps():
            return

        contour_cls = step_registry.get("ContourStep")
        if not contour_cls:
            return

        step = contour_cls.create(self._context)
        self.apply_best_recipe_to_step(step)
        workflows[0].add_step(step)
        logger.info(
            f"Added default '{step.typelabel}' step to "
            f"workflow '{workflows[0].name}'."
        )

    def add_default_steps_for_workflows(self, workflows):
        """
        Adds default steps to workflows that have none.

        The parts are read from the workflow's existing step assignments;
        call :meth:`add_default_steps_for_workflow` directly when the
        parts are known before the steps exist.
        """
        for workflow in workflows:
            if workflow.has_steps():
                continue
            self.add_default_steps_for_workflow(workflow, workflow.workpieces)

    def add_default_steps_for_workflow(
        self, workflow, workpieces, force: bool = False
    ):
        """
        Adds default steps to one workflow for the given workpieces.

        - If a workpiece was imported from a color source whose color
          matches a color rule, a step of the rule's step type is
          created. If that step type is not registered (e.g. its addon
          was uninstalled), it falls back to the default behavior below
          and logs a warning.
        - If the workpieces have fills: add Contour + Engrave steps
        - If the workpieces have only unfilled vectors: add Contour only

        A workflow that already has steps keeps them and gains none:
        adding default steps is for a workflow that has none. Pass
        ``force`` when the steps belong to work of their own, as one
        layer of a one-workflow import does.
        """
        contour_cls = step_registry.get("ContourStep")
        engrave_cls = step_registry.get("EngraveStep")

        if workflow.has_steps() and not force:
            return

        rule_cls = self._step_class_from_color_rule(workflow, workpieces)
        if rule_cls is not None:
            step = rule_cls.create(self._context)
            self.apply_best_recipe_to_step(step)
            workflow.add_step(step)
            logger.info(
                f"Added default '{step.typelabel}' step to "
                f"workflow '{workflow.name}' (color rule)."
            )
            return

        if contour_cls:
            step = contour_cls.create(self._context)
            self.apply_best_recipe_to_step(step)
            workflow.add_step(step)
            logger.info(
                f"Added default '{step.typelabel}' step to "
                f"workflow '{workflow.name}'."
            )

        has_fills = any(
            wp.fills is not None and len(wp.fills) > 0 for wp in workpieces
        )
        if has_fills and engrave_cls:
            step = engrave_cls.create(self._context)
            self.apply_best_recipe_to_step(step)
            workflow.add_step(step)
            logger.info(
                f"Added default '{step.typelabel}' step to "
                f"workflow '{workflow.name}' (has fills)."
            )

    def _step_class_from_color_rule(
        self, workflow, workpieces
    ) -> type[Step] | None:
        """
        Resolve the step class a color rule maps to for a workflow.

        Inspects each workpiece's source segment: for color-source
        imports the segment's ``layer_id`` is the resolved SVG color, so
        the rule applies regardless of which workflow the workpiece was
        assigned to. Returns the step class of the first matching
        rule, or ``None`` when no rule applies. If a rule matches but
        its step type is no longer registered, a warning is logged and
        ``None`` is returned so the caller falls back to the default
        behavior.
        """
        for workpiece in workpieces:
            segment = workpiece.source_segment
            if segment is None:
                continue
            spec = segment.vectorization_spec
            if not (
                isinstance(spec, PassthroughSpec)
                and spec.layer_source == LayerSource.COLORS
            ):
                continue
            color = segment.layer_id
            if not color:
                continue
            preset = get_color_preset_mgr().get_preset(color)
            if preset is None:
                logger.debug(
                    f"No color rule for workflow '{workflow.name}' "
                    f"(color {color})."
                )
                continue
            cls = step_registry.get(preset.step_type)
            if cls is None:
                logger.warning(
                    f"Step type '{preset.step_type}' from a color rule "
                    f"is not registered; falling back to default steps "
                    f"for workflow '{workflow.name}'."
                )
                return None
            return cls
        return None

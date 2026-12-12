"""Recipe operations for the ``recipe`` v1 API."""

from __future__ import annotations

from rayforge.core.api import ApiContext
from rayforge.core.recipe import Recipe
from rayforge.core.recipe_manager import RecipeManager
from rayforge.core.undo import ChangePropertyCommand

from ...document.v1.helpers import DocumentView
from ...step.v1.results import StepInfo
from .params import ApplyRecipeParams
from .results import RecipeInfo


class RecipeOperations:
    """Handlers for saved material recipes."""

    async def list(
        self, context: ApiContext, _params: object
    ) -> tuple[RecipeInfo, ...]:
        view = DocumentView(context)
        return await view.on_main(self._list, view)

    def _list(self, view: DocumentView) -> tuple[RecipeInfo, ...]:
        manager: RecipeManager | None = view.editor.context.recipe_mgr
        if manager is None:
            return ()
        return tuple(
            RecipeInfo(
                uid=recipe.uid,
                name=recipe.name,
                description=recipe.description,
                step_types=tuple(recipe.target_step_types),
                material_uid=recipe.material_uid,
                min_thickness_mm=recipe.min_thickness_mm,
                max_thickness_mm=recipe.max_thickness_mm,
                settings=recipe.get_applied_settings(),
            )
            for recipe in manager.get_all_recipes()
        )

    async def apply(
        self, context: ApiContext, params: ApplyRecipeParams
    ) -> StepInfo:
        view = DocumentView(context)
        return await view.on_main(self._apply, view, params)

    def _apply(
        self, view: DocumentView, params: ApplyRecipeParams
    ) -> StepInfo:
        step = view.find_step(params.step_uid)
        manager: RecipeManager | None = view.editor.context.recipe_mgr
        recipe: Recipe | None = None
        if manager is not None:
            recipe = manager.get_recipe_by_id(params.recipe_uid)
        if recipe is None:
            raise ValueError(f"No recipe '{params.recipe_uid}'")
        settings: dict[str, object] = recipe.get_settings_for_step(step)
        commands = view.step_commands(step, settings)
        commands.append(
            ChangePropertyCommand(
                target=step,
                property_name="applied_recipe_uid",
                new_value=recipe.uid,
                name=f"Mark recipe '{recipe.name}'",
            )
        )
        with view.history.transaction(
            f"Apply recipe '{recipe.name}'"
        ) as transaction:
            for command in commands:
                transaction.execute(command)
        return view.step_info(step)

"""Recipe operations for the ``recipe`` v1 API."""

from __future__ import annotations

from typing import Any

from rayforge.core.undo import ChangePropertyCommand

from ...document.v1.helpers import DocumentView


class RecipeOperations:
    """Handlers for saved material recipes."""

    async def list(self, context, _args: dict[str, Any]) -> Any:
        view = DocumentView(context)
        return await view.on_main(self._list, view)

    def _list(self, view: DocumentView) -> list[dict[str, Any]]:
        manager = view.editor.context.recipe_mgr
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

    async def apply(self, context, args: dict[str, Any]) -> Any:
        view = DocumentView(context)
        return await view.on_main(self._apply, view, args)

    def _apply(self, view: DocumentView, args: dict[str, Any]) -> Any:
        step = view.find_step(args["step_uid"])
        manager = view.editor.context.recipe_mgr
        recipe = None
        if manager is not None:
            recipe = manager.get_recipe_by_id(args["recipe_uid"])
        if recipe is None:
            raise ValueError(f"No recipe '{args['recipe_uid']}'")
        settings = recipe.get_settings_for_step(step)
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

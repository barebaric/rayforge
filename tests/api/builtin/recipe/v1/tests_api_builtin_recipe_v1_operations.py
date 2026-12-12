"""Tests for the ``recipe`` v1 operations."""

import pytest

from rayforge.core.recipe import Recipe
from rayforge.core.recipe_manager import RecipeManager


@pytest.fixture
def recipe_manager(editor, tmp_path):
    manager = RecipeManager(tmp_path / "recipes")
    editor.context._recipe_mgr = manager
    return manager


def _recipe():
    return Recipe(
        name="Purge",
        target_step_types=["CommandStep"],
        setting_dicts=[
            {
                "name": "command_text",
                "value": "G4 P1",
                "recipe_apply": True,
            }
        ],
    )


async def _add_command_step(api_registry, api_context, editor):
    workflow = editor.doc.workflows[0]
    return await api_registry.call(
        "step",
        1,
        "add",
        {"workflow_uid": workflow.uid, "type": "CommandStep"},
        api_context,
    )


@pytest.mark.asyncio
async def test_list_reports_the_saved_recipes(
    api_registry, api_context, recipe_manager
):
    recipe = _recipe()
    recipe_manager.add_recipe(recipe)

    listed = await api_registry.call("recipe", 1, "list", {}, api_context)

    assert listed == [
        {
            "uid": recipe.uid,
            "name": "Purge",
            "description": "",
            "step_types": ["CommandStep"],
            "material_uid": None,
            "min_thickness_mm": None,
            "max_thickness_mm": None,
            "settings": {"command_text": "G4 P1"},
        }
    ]


@pytest.mark.asyncio
async def test_apply_sets_the_recipe_and_is_undoable(
    api_registry, api_context, editor, recipe_manager
):
    step_info = await _add_command_step(api_registry, api_context, editor)
    step = editor.doc.find_descendant_by_uid(step_info["uid"])
    assert step.command_text == ""
    recipe = _recipe()
    recipe_manager.add_recipe(recipe)

    applied = await api_registry.call(
        "recipe",
        1,
        "apply",
        {"step_uid": step.uid, "recipe_uid": recipe.uid},
        api_context,
    )

    assert applied["settings"]["command_text"] == "G4 P1"
    assert step.command_text == "G4 P1"
    assert step.applied_recipe_uid == recipe.uid

    await api_registry.call("history", 1, "undo", {}, api_context)
    assert step.command_text == ""
    assert step.applied_recipe_uid is None


@pytest.mark.asyncio
async def test_apply_rejects_an_unknown_recipe(
    api_registry, api_context, editor
):
    step_info = await _add_command_step(api_registry, api_context, editor)

    with pytest.raises(ValueError, match="No recipe"):
        await api_registry.call(
            "recipe",
            1,
            "apply",
            {"step_uid": step_info["uid"], "recipe_uid": "missing"},
            api_context,
        )

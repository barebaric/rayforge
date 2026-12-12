"""Tests for the ``step`` v1 operations."""

import pytest
import pytest_asyncio


@pytest.mark.asyncio
async def test_add_describe_set_and_remove(api_registry, api_context, editor):
    workflow = editor.doc.workflows[0]

    added = await api_registry.call(
        "step",
        1,
        "add",
        {"workflow_uid": workflow.uid, "type": "CommandStep"},
        api_context,
    )

    assert added["type"] == "CommandStep"
    assert added["workflow_uid"] == workflow.uid
    assert [step.uid for step in workflow.steps] == [added["uid"]]

    described = await api_registry.call(
        "step", 1, "describe", {"step_uid": added["uid"]}, api_context
    )
    keys = {setting["key"] for setting in described["settings"]}
    assert "command_text" in keys

    changed = await api_registry.call(
        "step",
        1,
        "set",
        {
            "step_uid": added["uid"],
            "name": "Purge",
            "settings": {"command_text": "G4 P1"},
        },
        api_context,
    )

    step = editor.doc.find_descendant_by_uid(added["uid"])
    assert changed["name"] == "Purge"
    assert step.command_text == "G4 P1"
    assert step.name == "Purge"

    await api_registry.call("history", 1, "undo", {}, api_context)
    assert step.command_text == ""

    removed = await api_registry.call(
        "step", 1, "remove", {"step_uid": added["uid"]}, api_context
    )
    assert removed["removed"]["uid"] == added["uid"]
    assert workflow.steps == []

    await api_registry.call("history", 1, "undo", {}, api_context)
    assert [item.uid for item in workflow.steps] == [added["uid"]]


@pytest.mark.asyncio
async def test_list_types_reports_the_step_types(api_registry, api_context):
    types = await api_registry.call("step", 1, "list_types", {}, api_context)

    by_name = {item["type"]: item for item in types}
    assert "CommandStep" in by_name
    assert by_name["CommandStep"]["needs_workpieces"] is False


@pytest.mark.asyncio
async def test_set_accepts_a_labeled_choice(api_registry, api_context, editor):
    workflow = editor.doc.workflows[0]
    added = await api_registry.call(
        "step",
        1,
        "add",
        {"workflow_uid": workflow.uid, "type": "ContourStep"},
        api_context,
    )

    await api_registry.call(
        "step",
        1,
        "set",
        {"step_uid": added["uid"], "settings": {"cut_side": "Outside"}},
        api_context,
    )

    step = editor.doc.find_descendant_by_uid(added["uid"])
    assert step.cut_side == "OUTSIDE"


@pytest.mark.asyncio
async def test_set_rejects_unknown_settings(api_registry, api_context, editor):
    workflow = editor.doc.workflows[0]
    added = await api_registry.call(
        "step",
        1,
        "add",
        {"workflow_uid": workflow.uid, "type": "CommandStep"},
        api_context,
    )

    with pytest.raises(ValueError, match="not a setting"):
        await api_registry.call(
            "step",
            1,
            "set",
            {
                "step_uid": added["uid"],
                "settings": {"no_such_setting": 1},
            },
            api_context,
        )


@pytest_asyncio.fixture
async def step_with_multipass(api_registry, api_context, editor):
    workflow = editor.doc.workflows[0]
    added = await api_registry.call(
        "step",
        1,
        "add",
        {"workflow_uid": workflow.uid, "type": "CommandStep"},
        api_context,
    )
    step = editor.doc.find_descendant_by_uid(added["uid"])
    step.per_step_transformers_dicts.append(
        {"name": "MultiPassTransformer", "passes": 1}
    )
    return added["uid"]


@pytest.mark.asyncio
async def test_set_changes_passes(
    api_registry, api_context, step_with_multipass
):
    changed = await api_registry.call(
        "step",
        1,
        "set",
        {"step_uid": step_with_multipass, "passes": 4},
        api_context,
    )

    assert changed["settings"]["passes"] == 4

    await api_registry.call("history", 1, "undo", {}, api_context)
    described = await api_registry.call(
        "step",
        1,
        "describe",
        {"step_uid": step_with_multipass},
        api_context,
    )
    assert described["passes"] == 1

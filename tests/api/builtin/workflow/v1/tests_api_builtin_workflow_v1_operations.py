"""Tests for the ``workflow`` v1 operations."""

import pytest

from rayforge.core.api.builtin.workflow.v1.params import (
    AddWorkflowParams,
    SetWorkflowParams,
)
from rayforge.core.api.builtin.workflow.v1.results import (
    WorkflowInfo,
    WorkflowTypeInfo,
)


@pytest.mark.asyncio
async def test_list_types_reports_the_run_orders(api_registry, api_context):
    types = await api_registry.call(
        "workflow", 1, "list_types", None, api_context
    )

    by_name = {item.type: item for item in types}
    assert all(isinstance(item, WorkflowTypeInfo) for item in types)
    assert set(by_name) == {"WorkflowByStep", "WorkflowByPart"}
    assert by_name["WorkflowByStep"].default is True
    assert by_name["WorkflowByPart"].default is False
    assert by_name["WorkflowByPart"].label == "Part by Part"


@pytest.mark.asyncio
async def test_add_uses_the_default_run_order(
    api_registry, api_context, editor
):
    added = await api_registry.call(
        "workflow",
        1,
        "add",
        AddWorkflowParams(name="Extra"),
        api_context,
    )

    assert isinstance(added, WorkflowInfo)
    assert added.type == "WorkflowByStep"
    assert any(workflow.uid == added.uid for workflow in editor.doc.workflows)


@pytest.mark.asyncio
async def test_add_accepts_a_run_order(api_registry, api_context):
    added = await api_registry.call(
        "workflow",
        1,
        "add",
        AddWorkflowParams(name="Part order", workflow_type="WorkflowByPart"),
        api_context,
    )

    assert added.type == "WorkflowByPart"
    assert added.type_label == "Part by Part"


@pytest.mark.asyncio
async def test_set_converts_the_run_order_and_undoes(
    api_registry, api_context, editor
):
    workflow = editor.doc.workflows[0]
    assert type(workflow).__name__ == "WorkflowByStep"

    changed = await api_registry.call(
        "workflow",
        1,
        "set",
        SetWorkflowParams(
            workflow_uid=workflow.uid, workflow_type="WorkflowByPart"
        ),
        api_context,
    )

    assert changed.uid == workflow.uid
    assert changed.type == "WorkflowByPart"
    assert type(editor.doc.workflows[0]).__name__ == "WorkflowByPart"

    await api_registry.call("history", 1, "undo", None, api_context)
    assert type(editor.doc.workflows[0]).__name__ == "WorkflowByStep"


@pytest.mark.asyncio
async def test_set_renames_and_changes_state(
    api_registry, api_context, editor
):
    workflow = editor.doc.workflows[0]

    changed = await api_registry.call(
        "workflow",
        1,
        "set",
        SetWorkflowParams(
            workflow_uid=workflow.uid,
            name="Cut",
            enabled=False,
            color="#ff0000",
        ),
        api_context,
    )

    assert changed.name == "Cut"
    assert changed.enabled is False
    assert changed.color == "#ff0000"


@pytest.mark.asyncio
async def test_unknown_workflow_types_are_rejected(
    api_registry, api_context, editor
):
    with pytest.raises(ValueError, match="Unknown workflow type"):
        await api_registry.call(
            "workflow",
            1,
            "add",
            AddWorkflowParams(workflow_type="Missing"),
            api_context,
        )

    workflow = editor.doc.workflows[0]
    with pytest.raises(ValueError, match="Unknown workflow type"):
        await api_registry.call(
            "workflow",
            1,
            "set",
            SetWorkflowParams(
                workflow_uid=workflow.uid, workflow_type="Missing"
            ),
            api_context,
        )

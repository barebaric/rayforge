"""Tests for the MCP tools against a real document editor."""

from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio
from mcp_server.protocol import McpProtocol, ToolRegistry
from mcp_server.tools import ToolContext

from rayforge.core.group import Group
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.editor import DocEditor

ASSET_DIR = (
    Path(__file__).resolve().parents[4] / "tests" / "doceditor" / "assets"
)


class FakeWindow:
    def __init__(self, editor: DocEditor):
        self.doc_editor = editor
        self.surface = None


class DirectToolContext(ToolContext):
    """Run main-thread work inline; pytest owns the only thread."""

    async def _on_main(self, func, *args):
        return func(*args)


@pytest_asyncio.fixture
async def tool_context(context_initializer, task_mgr):
    editor = DocEditor(task_manager=task_mgr, context=context_initializer)
    yield DirectToolContext(FakeWindow(editor), lambda func, *args: func())
    editor.cleanup()


@pytest.mark.asyncio
async def test_get_document_reports_workflows_and_items(tool_context):
    part = WorkPiece(name="Square")
    tool_context.doc.add_child(part)

    document = await tool_context.get_document({})

    assert [item["uid"] for item in document["items"]] == [part.uid]
    assert document["items"][0]["name"] == "Square"
    assert document["workflows"][0]["uid"] == (
        tool_context.doc.workflows[0].uid
    )
    assert document["machine"] is not None


@pytest.mark.asyncio
async def test_get_document_reports_group_bounds(tool_context):
    part = WorkPiece(name="Part")
    part.pos = (10.0, 20.0)
    group = Group(name="Group")
    group.add_child(part)
    tool_context.doc.add_child(group)

    document = await tool_context.get_document({})

    group_info = document["items"][0]
    child_info = group_info["children"][0]
    for key in ("x", "y", "width", "height"):
        assert group_info[key] == pytest.approx(child_info[key])


@pytest.mark.asyncio
async def test_the_protocol_can_call_a_document_tool(tool_context):
    protocol = McpProtocol(
        ToolRegistry(tool_context.tools()), server_version="test"
    )

    response = await protocol.handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "get_document", "arguments": {}},
        }
    )

    assert response is not None
    assert response["result"]["isError"] is False


@pytest.mark.asyncio
async def test_transform_items_moves_and_resizes(tool_context):
    part = WorkPiece(name="Square")
    tool_context.doc.add_child(part)

    result = await tool_context.transform_items(
        {
            "uids": [part.uid],
            "x": 25.0,
            "y": 30.0,
            "width": 40.0,
            "height": 20.0,
        }
    )

    assert result[0]["x"] == pytest.approx(25.0, abs=1e-3)
    assert result[0]["y"] == pytest.approx(30.0, abs=1e-3)
    assert result[0]["width"] == pytest.approx(40.0, abs=1e-3)
    assert result[0]["height"] == pytest.approx(20.0, abs=1e-3)


@pytest.mark.asyncio
async def test_transform_items_requires_something_to_change(tool_context):
    part = WorkPiece(name="Square")
    tool_context.doc.add_child(part)

    with pytest.raises(ValueError, match="Nothing to change"):
        await tool_context.transform_items({"uids": [part.uid]})


@pytest.mark.asyncio
async def test_add_step_set_step_and_remove_step(tool_context):
    workflow = tool_context.doc.workflows[0]

    added = await tool_context.add_step(
        {"workflow_uid": workflow.uid, "type": "CommandStep"}
    )

    assert added["type"] == "CommandStep"
    assert added["workflow_uid"] == workflow.uid
    assert [step.uid for step in workflow.steps] == [added["uid"]]

    described = await tool_context.describe_step({"step_uid": added["uid"]})
    keys = {setting["key"] for setting in described["settings"]}
    assert "command_text" in keys

    changed = await tool_context.set_step(
        {
            "step_uid": added["uid"],
            "name": "Purge",
            "settings": {"command_text": "G4 P1"},
        }
    )

    step = tool_context._find_step(added["uid"])
    assert changed["name"] == "Purge"
    assert step.command_text == "G4 P1"
    assert step.name == "Purge"

    await tool_context.undo({})
    assert step.command_text == ""

    removed = await tool_context.remove_step({"step_uid": added["uid"]})
    assert removed["removed"]["uid"] == added["uid"]
    assert workflow.steps == []

    await tool_context.undo({})
    assert [item.uid for item in workflow.steps] == [added["uid"]]


@pytest.mark.asyncio
async def test_list_workflow_types_reports_the_run_orders(tool_context):
    types = await tool_context.list_workflow_types({})

    by_name = {item["type"]: item for item in types}
    assert set(by_name) == {"WorkflowByStep", "WorkflowByPart"}
    assert by_name["WorkflowByStep"]["default"] is True
    assert by_name["WorkflowByPart"]["default"] is False
    assert by_name["WorkflowByPart"]["label"] == "Part by Part"


@pytest.mark.asyncio
async def test_add_workflow_uses_the_default_run_order(tool_context):
    added = await tool_context.add_workflow({"name": "Extra"})

    assert added["type"] == "WorkflowByStep"
    assert any(
        workflow.uid == added["uid"] for workflow in tool_context.doc.workflows
    )


@pytest.mark.asyncio
async def test_add_workflow_accepts_a_run_order(tool_context):
    added = await tool_context.add_workflow(
        {"name": "Part order", "workflow_type": "WorkflowByPart"}
    )

    assert added["type"] == "WorkflowByPart"
    assert added["type_label"] == "Part by Part"


@pytest.mark.asyncio
async def test_set_workflow_converts_the_run_order(tool_context):
    workflow = tool_context.doc.workflows[0]
    assert type(workflow).__name__ == "WorkflowByStep"

    changed = await tool_context.set_workflow(
        {"workflow_uid": workflow.uid, "workflow_type": "WorkflowByPart"}
    )

    assert changed["uid"] == workflow.uid
    assert changed["type"] == "WorkflowByPart"
    assert type(tool_context._find_workflow(workflow.uid)).__name__ == (
        "WorkflowByPart"
    )

    await tool_context.undo({})
    assert type(tool_context._find_workflow(workflow.uid)).__name__ == (
        "WorkflowByStep"
    )


@pytest.mark.asyncio
async def test_workflow_type_validation(tool_context):
    with pytest.raises(ValueError, match="Unknown workflow type"):
        await tool_context.add_workflow({"workflow_type": "Missing"})

    workflow = tool_context.doc.workflows[0]
    with pytest.raises(ValueError, match="Unknown workflow type"):
        await tool_context.set_workflow(
            {"workflow_uid": workflow.uid, "workflow_type": "Missing"}
        )


@pytest.mark.asyncio
async def test_set_step_accepts_a_labeled_choice(tool_context):
    workflow = tool_context.doc.workflows[0]
    added = await tool_context.add_step(
        {"workflow_uid": workflow.uid, "type": "ContourStep"}
    )

    await tool_context.set_step(
        {
            "step_uid": added["uid"],
            "settings": {"cut_side": "Outside"},
        }
    )

    step = tool_context._find_step(added["uid"])
    assert step.cut_side == "OUTSIDE"


@pytest.mark.asyncio
async def test_set_step_rejects_unknown_settings(tool_context):
    workflow = tool_context.doc.workflows[0]
    added = await tool_context.add_step(
        {"workflow_uid": workflow.uid, "type": "CommandStep"}
    )

    with pytest.raises(ValueError, match="not a setting"):
        await tool_context.set_step(
            {
                "step_uid": added["uid"],
                "settings": {"no_such_setting": 1},
            }
        )


@pytest.mark.asyncio
async def test_set_step_changes_passes(when_multipass_available):
    tool_context, step_uid = when_multipass_available

    changed = await tool_context.set_step({"step_uid": step_uid, "passes": 4})

    assert changed["settings"]["passes"] == 4

    await tool_context.undo({})
    described = await tool_context.describe_step({"step_uid": step_uid})
    assert described["passes"] == 1


@pytest_asyncio.fixture
async def when_multipass_available(tool_context):
    workflow = tool_context.doc.workflows[0]
    added = await tool_context.add_step(
        {"workflow_uid": workflow.uid, "type": "CommandStep"}
    )
    step = tool_context._find_step(added["uid"])
    step.per_step_transformers_dicts.append(
        {"name": "MultiPassTransformer", "passes": 1}
    )
    return tool_context, added["uid"]


@pytest.mark.asyncio
async def test_delete_items_is_undoable(tool_context):
    part = WorkPiece(name="Square")
    tool_context.doc.add_child(part)

    deleted = await tool_context.delete_items({"uids": [part.uid]})

    assert deleted["deleted"] == [part.uid]
    assert part not in tool_context.doc.content_items

    await tool_context.undo({})
    assert part in tool_context.doc.content_items


@pytest.mark.asyncio
async def test_import_file_adds_parts_to_a_workflow(tool_context):
    workflow = tool_context.doc.workflows[0]
    path = ASSET_DIR / "10x10_square.svg"

    imported = await tool_context.import_file(
        {
            "path": str(path),
            "mode": "vector",
            "workflow_uid": workflow.uid,
        }
    )

    assert imported
    uids = {item.uid for item in tool_context.doc.content_items}
    assert {item["uid"] for item in imported} <= uids
    assert workflow.steps


@pytest.mark.asyncio
async def test_save_project_writes_a_ryp_file(tool_context, tmp_path):
    target = tmp_path / "project"

    result = await tool_context.save_project({"path": str(target)})

    assert result["path"].endswith(".ryp")
    assert Path(result["path"]).is_file()
    assert tool_context.editor.is_saved

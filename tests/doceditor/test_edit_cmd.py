import pytest

from rayforge.core.group import Group
from rayforge.core.item import DocItem
from rayforge.core.step import Step
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.edit_cmd import EditCmd
from rayforge.doceditor.editor import DocEditor


@pytest.fixture
def edit_cmd(doc_editor):
    """Provides an EditCmd instance linked to the doc_editor."""
    return EditCmd(doc_editor)


@pytest.fixture
def items_on_layer(doc_editor):
    """
    Creates a set of nested items on the default layer for testing.
    Structure:
    - Layer
      - wp1 (WorkPiece)
      - group1 (Group)
        - wp2 (WorkPiece)
        - group2 (Group)
          - wp3 (WorkPiece)
      - wp4 (WorkPiece)
    Returns a dictionary of these items.
    """
    layer = doc_editor.doc
    wp1 = WorkPiece(name="wp1")
    wp1.pos = (10, 10)
    group1 = Group(name="group1")
    group1.pos = (100, 100)
    wp2 = WorkPiece(name="wp2")
    wp2.pos = (20, 20)  # Local to group1
    group2 = Group(name="group2")
    group2.pos = (200, 200)  # Local to group1
    wp3 = WorkPiece(name="wp3")
    wp3.pos = (30, 30)  # Local to group2
    wp4 = WorkPiece(name="wp4")
    wp4.pos = (50, 50)

    layer.add_child(wp1)
    layer.add_child(group1)
    group1.add_child(wp2)
    group1.add_child(group2)
    group2.add_child(wp3)
    layer.add_child(wp4)

    return {
        "layer": layer,
        "wp1": wp1,
        "group1": group1,
        "wp2": wp2,
        "group2": group2,
        "wp3": wp3,
        "wp4": wp4,
    }


def test_initial_state(edit_cmd: EditCmd):
    """Test the initial state of the EditCmd handler."""
    assert not edit_cmd.can_paste()
    assert edit_cmd._clipboard_snapshot == []
    assert edit_cmd._paste_counter == 0


def test_get_top_level_items(edit_cmd: EditCmd, items_on_layer):
    """Test the logic for identifying top-level items in a selection."""
    items = items_on_layer
    wp1, group1, wp2, group2, wp3, wp4 = (
        items["wp1"],
        items["group1"],
        items["wp2"],
        items["group2"],
        items["wp3"],
        items["wp4"],
    )

    # Test case 1: Siblings
    selection1 = [wp1, group1, wp4]
    top_level1 = edit_cmd._get_top_level_items(selection1)
    assert set(top_level1) == set(selection1)

    # Test case 2: Parent and child
    selection2 = [group1, wp2]
    top_level2 = edit_cmd._get_top_level_items(selection2)
    assert top_level2 == [group1]

    # Test case 3: Parent and grandchild
    selection3 = [group1, wp3]
    top_level3 = edit_cmd._get_top_level_items(selection3)
    assert top_level3 == [group1]

    # Test case 4: Grandparent, parent, and child
    selection4 = [group1, group2, wp3]
    top_level4 = edit_cmd._get_top_level_items(selection4)
    assert top_level4 == [group1]

    # Test case 5: Sibling and child of another sibling
    selection5 = [wp1, wp2]
    top_level5 = edit_cmd._get_top_level_items(selection5)
    assert set(top_level5) == set(selection5)

    # Test case 6: Empty list
    assert edit_cmd._get_top_level_items([]) == []


def test_copy_paste(edit_cmd: EditCmd, doc_editor: DocEditor):
    layer = doc_editor.doc
    wp1 = WorkPiece(name="wp1")
    wp1.pos = (10, 20)
    edit_cmd.add_items([wp1])

    assert len(layer.content_items) == 1

    # 1. Copy
    edit_cmd.copy_items([wp1])
    assert edit_cmd.can_paste()
    assert edit_cmd._paste_counter == 1  # For a copy, next paste is offset.

    # 2. First Paste
    pasted1_list = edit_cmd.paste_items()
    assert len(pasted1_list) == 1
    pasted1 = pasted1_list[0]
    assert len(layer.content_items) == 2
    assert pasted1 in layer.content_items
    assert pasted1.uid != wp1.uid
    assert pasted1.name == wp1.name
    # Check offset position
    dx, dy = edit_cmd._paste_increment_mm
    assert pasted1.pos[0] == pytest.approx(wp1.pos[0] + dx)
    assert pasted1.pos[1] == pytest.approx(wp1.pos[1] + dy)
    assert edit_cmd._paste_counter == 2  # Incremented for next paste

    # 3. Second Paste
    pasted2_list = edit_cmd.paste_items()
    assert len(pasted2_list) == 1
    pasted2 = pasted2_list[0]
    assert len(layer.content_items) == 3
    # Check offset position (cumulative)
    assert pasted2.pos[0] == pytest.approx(wp1.pos[0] + 2 * dx)
    assert pasted2.pos[1] == pytest.approx(wp1.pos[1] + 2 * dy)
    assert edit_cmd._paste_counter == 3


def test_copy_paste_nested(edit_cmd: EditCmd, items_on_layer):
    """Test copying and pasting a group with children."""
    layer = items_on_layer["layer"]
    group1 = items_on_layer["group1"]
    wp2_original = items_on_layer["wp2"]  # child
    wp3_original = items_on_layer["wp3"]  # grandchild

    edit_cmd.copy_items([group1])
    pasted_list = edit_cmd.paste_items()

    assert len(pasted_list) == 1
    pasted_group = pasted_list[0]
    assert isinstance(pasted_group, Group)
    assert pasted_group.uid != group1.uid
    assert pasted_group.parent == layer

    # Check children and grandchildren UIDs
    assert len(pasted_group.children) == 2
    assert pasted_group.find_descendant_by_uid(wp2_original.uid) is None
    assert pasted_group.find_descendant_by_uid(wp3_original.uid) is None

    # Verify new UIDs were assigned down the tree
    all_descendants = [pasted_group] + pasted_group.get_descendants()
    original_uids = {
        group1.uid,
        wp2_original.uid,
        items_on_layer["group2"].uid,
        wp3_original.uid,
    }
    assert all(item.uid not in original_uids for item in all_descendants)
    assert all(isinstance(item, DocItem) for item in all_descendants)


def test_cut_paste_with_undo(edit_cmd: EditCmd, doc_editor: DocEditor):
    layer = doc_editor.doc
    wp1 = WorkPiece(name="wp1")
    wp1.pos = (100, 200)
    edit_cmd.add_items([wp1])

    original_count = len(layer.content_items)
    original_item_uid = wp1.uid

    # 1. Cut
    edit_cmd.cut_items([wp1])
    assert len(layer.content_items) == original_count - 1
    assert wp1 not in layer.children
    assert edit_cmd.can_paste()
    assert edit_cmd._paste_counter == 0  # Counter reset for in-place paste

    # 2. First Paste
    pasted1_list = edit_cmd.paste_items()
    assert len(pasted1_list) == 1
    pasted1 = pasted1_list[0]
    assert len(layer.content_items) == original_count
    assert pasted1.pos == pytest.approx((100, 200))
    assert edit_cmd._paste_counter == 1  # Incremented for next paste

    doc_editor.history_manager.undo()
    assert len(layer.content_items) == original_count - 1
    assert pasted1 not in layer.children

    doc_editor.history_manager.undo()
    assert len(layer.content_items) == original_count
    restored_item = layer.content_items[-1]
    assert restored_item.uid == original_item_uid
    assert restored_item.pos == pytest.approx((100, 200))


def test_duplicate(edit_cmd: EditCmd, doc_editor: DocEditor):
    layer = doc_editor.doc
    wp1 = WorkPiece(name="wp1")
    wp1.pos = (50, -50)
    edit_cmd.add_items([wp1])

    assert len(layer.content_items) == 1

    duplicated_list = edit_cmd.duplicate_items([wp1])

    assert len(duplicated_list) == 1
    duplicated_wp = duplicated_list[0]

    assert len(layer.content_items) == 2
    assert duplicated_wp in layer.children
    assert duplicated_wp.uid != wp1.uid
    assert duplicated_wp.name == wp1.name
    # Position must be identical to the original
    assert duplicated_wp.pos == wp1.pos


def test_remove_items_with_undo(
    edit_cmd: EditCmd, items_on_layer, doc_editor: DocEditor
):
    """Test removing a top-level item and ensure its children are detached."""
    layer = items_on_layer["layer"]
    wp1 = items_on_layer["wp1"]
    group1 = items_on_layer["group1"]
    wp2 = items_on_layer["wp2"]  # Child of group1

    initial_content = list(layer.content_items)
    initial_count = len(initial_content)

    # Remove group1 and wp1, which are siblings at the top level of the layer
    edit_cmd.remove_items([group1, wp1])

    assert len(layer.content_items) == initial_count - 2
    assert group1 not in layer.children
    assert wp1 not in layer.children
    # The removed items' parent pointers are now None.
    assert group1.parent is None
    assert wp1.parent is None
    # The internal structure of the removed group remains intact.
    assert wp2.parent == group1

    doc_editor.history_manager.undo()
    assert len(layer.content_items) == initial_count
    assert set(layer.content_items) == set(initial_content)
    # The parent pointers are correctly restored.
    assert group1.parent == layer
    assert wp1.parent == layer
    assert wp2.parent == group1  # Child's parent is still the group


def test_clear_all_items(edit_cmd: EditCmd, doc_editor: DocEditor):
    doc = doc_editor.doc
    wp1 = WorkPiece(name="WP1")
    g1 = Group(name="Group 1")
    wp2 = WorkPiece(name="WP2")
    doc.add_child(wp1)
    doc.add_child(g1)
    doc.add_child(wp2)

    assert len(doc.content_items) == 3

    edit_cmd.clear_all_items()

    assert len(doc.content_items) == 0
    assert len(doc.workflows) == 1

    doc_editor.history_manager.undo()
    assert len(doc.content_items) == 3
    assert wp1 in doc.children
    assert g1 in doc.children
    assert wp2 in doc.children


def test_reset_paste_counter(edit_cmd: EditCmd):
    """Test that the paste counter can be reset."""
    edit_cmd.copy_items([WorkPiece(name="dummy")])
    assert edit_cmd._paste_counter == 1

    edit_cmd.paste_items()
    assert edit_cmd._paste_counter == 2

    edit_cmd.reset_paste_counter()
    assert edit_cmd._paste_counter == 0

    # After a reset, the next paste should be "in place"
    # (i.e., offset by 0 * increment).
    # paste_items then increments the counter for the *next* paste.
    edit_cmd.paste_items()
    assert edit_cmd._paste_counter == 1


def test_rename_item(edit_cmd: EditCmd, doc_editor: DocEditor):
    """Test renaming a workpiece with an undoable command."""
    layer = doc_editor.doc
    wp = WorkPiece(name="logo.svg")
    layer.add_child(wp)

    edit_cmd.rename_item(wp, "  front panel  ")

    assert wp.name == "front panel"
    assert len(doc_editor.history_manager.undo_stack) == 1

    doc_editor.history_manager.undo()
    assert wp.name == "logo.svg"


def test_rename_item_ignores_empty_and_unchanged(
    edit_cmd: EditCmd, doc_editor: DocEditor
):
    """Test that empty or identical names are ignored."""
    layer = doc_editor.doc
    wp = WorkPiece(name="logo.svg")
    layer.add_child(wp)

    edit_cmd.rename_item(wp, "logo.svg")
    edit_cmd.rename_item(wp, "   ")
    assert wp.name == "logo.svg"
    assert len(doc_editor.history_manager.undo_stack) == 0

    edit_cmd.rename_item(wp, "front panel")
    assert wp.name == "front panel"
    assert len(doc_editor.history_manager.undo_stack) == 1


def test_reorder_content_items_moves_a_part_before_another(doc_editor):
    """Reordering in the Parts list moves one part before another."""

    doc = doc_editor.doc
    first = WorkPiece("First")
    second = WorkPiece("Second")
    third = WorkPiece("Third")
    for part in (first, second, third):
        doc.add_child(part)

    doc_editor.edit.reorder_content_items(third, first)

    assert doc.content_items == [third, first, second]

    doc.history_manager.undo()
    assert doc.content_items == [first, second, third]


def test_reorder_content_items_appends_without_an_anchor(doc_editor):

    doc = doc_editor.doc
    first = WorkPiece("First")
    second = WorkPiece("Second")
    for part in (first, second):
        doc.add_child(part)

    doc_editor.edit.reorder_content_items(first, None)

    assert doc.content_items == [second, first]


def test_reorder_content_items_moves_a_part_inside_its_group(doc_editor):
    """A row inside a group moves within that group, not out of it.

    The tree lists a group's parts under it, so dragging one there is a
    reorder of the group's own children. Resolving the move against the
    document's top-level parts instead raised, and the drop did nothing.
    """

    doc = doc_editor.doc
    group = Group("Group")
    first = WorkPiece("First")
    second = WorkPiece("Second")
    third = WorkPiece("Third")
    doc.add_child(group)
    for part in (first, second, third):
        group.add_child(part)

    doc_editor.edit.reorder_content_items(third, first)

    assert group.children == [third, first, second]
    assert doc.content_items == [group]

    doc.history_manager.undo()
    assert group.children == [first, second, third]


def test_reorder_content_items_ignores_an_anchor_in_another_group(
    doc_editor,
):

    doc = doc_editor.doc
    one = Group("One")
    other = Group("Other")
    inside = WorkPiece("Inside")
    elsewhere = WorkPiece("Elsewhere")
    doc.add_child(one)
    doc.add_child(other)
    one.add_child(inside)
    other.add_child(elsewhere)

    doc_editor.edit.reorder_content_items(inside, elsewhere)

    assert one.children == [inside]
    assert other.children == [elsewhere]


def test_reparenting_keeps_the_part_where_it_is_on_the_canvas(doc_editor):
    """A group carries its own transform, so moving into one must rebase.

    Left as it was, the local matrix would be read relative to the new
    parent, and the part would jump by the group's offset.
    """

    doc = doc_editor.doc
    group = Group("Group")
    group.pos = (100, 50)
    doc.add_child(group)
    part = WorkPiece("Part")
    part.pos = (10, 20)
    doc.add_child(part)
    world_before = part.get_world_transform()

    doc_editor.edit.reorder_content_items(part, None, group)

    assert part.parent is group
    assert part.get_world_transform().is_close(world_before)

    doc.history_manager.undo()
    assert part.parent is doc
    assert part.get_world_transform().is_close(world_before)


def test_reparenting_onto_its_own_group_is_refused(doc_editor):
    """A group dropped on itself would hang below itself."""

    doc = doc_editor.doc
    group = Group("Group")
    inner = Group("Inner")
    doc.add_child(group)
    group.add_child(inner)
    part = WorkPiece("Part")
    inner.add_child(part)

    doc_editor.edit.reorder_content_items(group, None, inner)

    assert group.parent is doc
    assert inner in group.children


def test_a_reorder_that_cannot_apply_reports_failure(doc_editor):
    """A drop handler reports what it handled.

    A step keeps an ordered uid list rather than children, so a part
    dropped between two of its parts does not name a child parent. The
    command has to say so instead of leaving the caller to believe the
    move happened.
    """

    doc = doc_editor.doc
    first = WorkPiece("First")
    second = WorkPiece("Second")
    for part in (first, second):
        doc.add_child(part)
    step = Step(typelabel="Contour", name="S")
    step.set_target_uids([first.uid, second.uid])
    doc.workflows[0].add_step(step)

    applied = doc_editor.edit.reorder_content_items(second, first, step)

    assert applied is False
    assert step.target_uids == [first.uid, second.uid]


def test_an_applied_reorder_reports_success(doc_editor):
    doc = doc_editor.doc
    first = WorkPiece("First")
    second = WorkPiece("Second")
    for part in (first, second):
        doc.add_child(part)

    assert doc_editor.edit.reorder_content_items(second, first) is True
    assert doc.content_items == [second, first]


def test_reorder_content_items_moves_a_part_out_of_its_group(doc_editor):
    """``to_root`` names the document's list, not the part's group.

    Without it a parent of None means "wherever the item already lives",
    so a request to leave the group reordered the part inside the group
    and the drag looked ignored.
    """

    doc = doc_editor.doc
    group = Group("Group")
    doc.add_child(group)
    inner = WorkPiece("Inner")
    group.add_child(inner)
    top = WorkPiece("Top")
    doc.add_child(top)

    changed = doc_editor.edit.reorder_content_items(inner, top, to_root=True)

    assert changed is True
    assert inner.parent is doc
    assert inner not in group.children
    assert [item.name for item in doc.content_items] == [
        "Group",
        "Inner",
        "Top",
    ]

    doc.history_manager.undo()
    assert inner.parent is group
    assert inner in group.children


def test_reorder_content_items_can_append_at_the_root(doc_editor):
    """The end of the Parts list is a position too."""

    doc = doc_editor.doc
    first = WorkPiece("First")
    doc.add_child(first)
    group = Group("Group")
    doc.add_child(group)
    inner = WorkPiece("Inner")
    group.add_child(inner)

    doc_editor.edit.reorder_content_items(inner, None, to_root=True)

    assert inner.parent is doc
    assert doc.content_items[-1] is inner


def test_reorder_content_items_at_the_root_is_undoable(doc_editor):
    """One step, so the part is never left half moved."""

    doc = doc_editor.doc
    group = Group("Group")
    doc.add_child(group)
    inner = WorkPiece("Inner")
    group.add_child(inner)

    doc_editor.edit.reorder_content_items(inner, None, to_root=True)
    doc.history_manager.undo()

    assert inner.parent is group
    assert doc.content_items == [group]


def test_set_item_locked_is_undoable(edit_cmd: EditCmd, doc_editor):
    part = WorkPiece("Part")
    doc_editor.doc.add_child(part)

    edit_cmd.set_item_locked(part, True)
    assert part.locked is True

    doc_editor.doc.history_manager.undo()
    assert part.locked is False

    doc_editor.doc.history_manager.redo()
    assert part.locked is True


def test_set_item_keep_on_top_is_undoable(edit_cmd: EditCmd, doc_editor):
    group = Group("Group")
    doc_editor.doc.add_child(group)

    edit_cmd.set_item_keep_on_top(group, True)
    assert group.keep_on_top is True

    doc_editor.doc.history_manager.undo()
    assert group.keep_on_top is False

    doc_editor.doc.history_manager.redo()
    assert group.keep_on_top is True

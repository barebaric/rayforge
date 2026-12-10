# flake8: noqa: E402
"""UI tests for reconciling the document tree in place.

A model edit used to discard every row and build new ones. Focus and
scroll position were restored by hand, but anything that held on to a
row object — the shift-click anchor, an in-flight drag, a GTK controller
— did not survive. These tests pin the row identity instead.
"""

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")

import pytest
from gi.repository import Gdk, Gtk

from rayforge.core.doc import Doc
from rayforge.core.setup import Setup
from rayforge.core.step import Step
from rayforge.core.stock import StockItem
from rayforge.core.workflow import WorkflowByStep
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.tree.document_tree import DocumentTree
from rayforge.ui_gtk.icons import get_icon


class _FakeGesture:
    """The parts of a Gtk.GestureClick a click handler reads."""

    def get_current_event_state(self):
        return Gdk.ModifierType(0)


def _make_tree() -> tuple[DocumentTree, Doc, Step, WorkPiece]:
    doc = Doc()
    part = WorkPiece("Part")
    doc.add_child(part)
    step = Step(typelabel="Contour", name="Cut")
    step.set_target_uids([part.uid])
    doc.workflows[0].add_step(step)
    tree = DocumentTree()
    tree.set_doc(doc)
    return tree, doc, step, part


@pytest.mark.ui
def test_rows_survive_an_unrelated_model_change():
    """A rename must not replace the rows it did not touch.

    Row objects carry the gesture controllers and the focus, so a
    refresh that recreates them silently drops both.
    """
    tree, _doc, step, part = _make_tree()
    part_row = tree.find_row(part.uid)
    step_row = tree.find_row(step.uid)
    assert part_row is not None and step_row is not None

    step.set_name("Renamed")

    assert tree.find_row(step.uid) is step_row
    assert tree.find_row(part.uid) is part_row
    assert step_row.spec.label == "Renamed"


@pytest.mark.ui
def test_only_the_removed_row_is_destroyed():
    """Removing one part keeps every other row alive."""
    tree, doc, _step, part = _make_tree()
    part_row = tree.find_row(part.uid)
    workflow_row = tree.find_row(doc.workflows[0].uid)
    assert part_row is not None and workflow_row is not None

    doc.remove_child(part)

    assert tree.find_row(part.uid) is None
    assert tree.find_row(doc.workflows[0].uid) is workflow_row


@pytest.mark.ui
def test_a_new_row_is_inserted_in_order():
    """A newly added workflow appears at the end, not at the top."""
    tree, doc, _step, _part = _make_tree()

    added = WorkflowByStep("Added")
    added.setup_uid = doc.setups[0].uid
    doc.add_child(added)

    uids = [row.spec.uid for row in tree.rows()]
    assert uids.index(added.uid) > uids.index(doc.workflows[0].uid)


@pytest.mark.ui
def test_shift_click_extent_survives_a_refresh():
    """The anchor is a row identity, so a rebuild cannot invalidate it.

    The old anchor was a row object, so after any refresh it was no
    longer in the row list and Shift-click silently collapsed to a
    single selection.
    """
    doc = Doc()
    parts = [WorkPiece(f"Part {index}") for index in range(3)]
    for part in parts:
        doc.add_child(part)
    tree = DocumentTree()
    tree.set_doc(doc)

    first_row = tree.find_row(parts[0].uid)
    assert first_row is not None
    tree.on_row_activated(first_row.spec, row=first_row)

    tree.refresh()

    third_row = tree.find_row(parts[2].uid)
    assert third_row is not None
    tree.on_row_activated(third_row.spec, row=third_row, extend=True)

    assert tree.selected_uids == {part.uid for part in parts}


@pytest.mark.ui
def test_shift_click_extent_survives_an_edit_during_selection():
    """A model change between the click and the Shift-click must not
    break the range either."""
    doc = Doc()
    parts = [WorkPiece(f"Part {index}") for index in range(3)]
    for part in parts:
        doc.add_child(part)
    tree = DocumentTree()
    tree.set_doc(doc)

    first_row = tree.find_row(parts[0].uid)
    assert first_row is not None
    tree.on_row_activated(first_row.spec, row=first_row)

    parts[1].name = "Renamed mid-selection"
    parts[1].updated.send(parts[1])

    third_row = tree.find_row(parts[2].uid)
    assert third_row is not None
    tree.on_row_activated(third_row.spec, row=third_row, extend=True)

    assert tree.selected_uids == {part.uid for part in parts}


@pytest.mark.ui
def test_refreshing_does_not_stack_drag_controllers():
    """A reused row must not collect a controller per refresh.

    Rows now survive a refresh, so attaching controllers to every row
    each time would add a second drag source and a second drop target
    to the same widget, and a drop would be handled twice.
    """

    tree, _doc, _step, _part = _make_tree()

    def counts():
        result = []
        for row in tree.rows():
            sources = sum(
                1
                for controller in row.observe_controllers()
                if isinstance(controller, Gtk.DragSource)
            )
            targets = sum(
                1
                for controller in row.observe_controllers()
                if isinstance(controller, Gtk.DropTarget)
            )
            result.append((row.spec.key, sources, targets))
        return result

    before = counts()
    tree.refresh()
    tree.refresh()
    tree.refresh()

    assert counts() == before
    assert not any(
        isinstance(controller, Gtk.DropTarget)
        for row in tree.rows()
        for controller in row.observe_controllers()
    ), "rows carry drag sources only; the list owns the one drop target"
    assert (
        sum(
            1
            for controller in tree.tree_widget.observe_controllers()
            if isinstance(controller, Gtk.DropTarget)
        )
        == 1
    ), "a refresh must not stack a second drop target on the list"


@pytest.mark.ui
def test_switching_the_active_setup_updates_both_rows():
    """The old row must lose its check and the new one gain it."""

    doc = Doc()
    first = doc.setups[0]
    second = Setup("Second")
    doc.add_setup(second)

    tree = DocumentTree()
    tree.set_doc(doc)

    doc.set_active_setup(second)

    first_row = tree.find_row(first.uid)
    second_row = tree.find_row(second.uid)
    assert first_row is not None and second_row is not None
    assert first_row.spec.active is False
    assert second_row.spec.active is True
    first_button = first_row._active_button
    second_button = second_row._active_button
    assert first_button is not None and first_button.get_active() is False
    assert second_button is not None and second_button.get_active() is True


@pytest.mark.ui
def test_a_reused_section_row_keeps_one_map_handler():
    """A section row is refreshed, not rebuilt.

    Rebuilding it re-ran the builder that connects a handler to the
    row's own "map" signal, so every refresh stacked another handler
    and kept the discarded chevron image alive with it.
    """
    tree, _doc, _step, _part = _make_tree()
    section_row = tree.find_row("section:parts")
    assert section_row is not None
    title = section_row._title_label
    assert title is not None

    for _ in range(3):
        tree.refresh()

    assert tree.find_row("section:parts") is section_row
    assert section_row._title_label is title


@pytest.mark.ui
def test_a_reused_section_row_reports_new_counts():
    """The header's subtitle follows the document, in place."""
    tree, doc, _step, _part = _make_tree()
    section_row = tree.find_row("section:parts")
    assert section_row is not None
    before = section_row.spec.subtitle

    doc.add_child(WorkPiece("Another"))

    assert tree.find_row("section:parts") is section_row
    assert section_row.spec.subtitle != before


@pytest.mark.ui
def test_a_changed_workflow_color_reaches_a_reused_row():
    """The row survives a recolor, so its border class has to change.

    Changing the color in the workflow settings dialog emits `updated`,
    which refreshes the tree; the row is reused, and would otherwise
    keep the border it was built with.
    """
    doc = Doc()
    workflow = doc.workflows[0]
    workflow.set_color("#ff0000")
    tree = DocumentTree()
    tree.set_doc(doc)
    row = tree.find_row(workflow.uid)
    assert row is not None
    assert row.has_css_class("rf-color-ff0000")
    assert row.has_css_class("rf-colored")

    workflow.set_color("#00ff00")

    assert tree.find_row(workflow.uid) is row
    assert row.spec.color == "#00ff00"
    assert row.has_css_class("rf-color-00ff00")
    assert not row.has_css_class("rf-color-ff0000"), "the old border stayed"


@pytest.mark.ui
def test_a_double_click_opens_the_settings_once():
    """The gesture reports the second click once, not twice.

    The row called the host's double-click handler and then its own
    activate hook, and the host had already called that hook, so every
    double-click asked for the settings dialog twice.
    """
    doc = Doc()
    stock = StockItem("asset", "Stock")
    doc.add_child(stock)
    tree = DocumentTree()
    tree.set_doc(doc)
    requests: list[object] = []
    tree.stock_settings_requested.connect(
        lambda sender, stock: requests.append(stock), weak=False
    )
    row = tree.find_row(stock.uid)
    assert row is not None

    row._on_clicked(_FakeGesture(), 2, 0, 0)

    assert len(requests) == 1


@pytest.mark.ui
def test_an_expanded_section_keeps_its_chevron_accent():
    """The chevron is painted once it is on screen.

    A refresh rebuilt the section row, and the fresh chevron's "map"
    handler never fired because the row was already mapped, so the
    accent color was lost after the first refresh.
    """
    tree, _doc, _step, _part = _make_tree()
    section_row = tree.find_row("section:parts")
    assert section_row is not None
    image = section_row._chevron_image
    assert image is not None

    tree.refresh()

    assert section_row._chevron_image is image
    assert any(
        name.startswith("rf-accent") for name in image.get_css_classes()
    ), "the chevron lost its accent"


@pytest.mark.ui
def test_the_chevron_follows_every_fold_toggle():
    """Each refresh must repaint the image that is on screen.

    The fold state is drawn by swapping the icon of the chevron, so the
    row has to keep the image it just attached. Holding the previous
    one left the next toggle painting a detached widget, and the arrow
    kept pointing the old way after a fold and an unfold.
    """
    down = get_icon("go-down-symbolic").get_gicon()
    right = get_icon("chevron-right-symbolic").get_gicon()
    tree, _doc, _step, _part = _make_tree()
    row = tree.find_row("section:parts")
    assert row is not None
    assert row.spec.expanded

    for _ in range(3):
        tree.on_twisty_toggled(row.spec)

        row = tree.find_row("section:parts")
        assert row is not None
        image = row._chevron_image
        assert image is not None
        assert image.get_parent() is not None, "the chevron was detached"
        drawn = down if row.spec.expanded else right
        assert image.get_gicon() == drawn, "the chevron shows the old state"


@pytest.mark.ui
def test_a_colored_row_carries_a_trailing_border_class():
    """Color is a border on the row, so a row can have an icon too.

    Both workflows and steps can be colored, so the class is applied by
    the generic row code rather than by one row kind.
    """
    doc = Doc()
    workflow = doc.workflows[0]
    workflow.set_color("#00ccff")
    step = Step(typelabel="Contour", name="Cut")
    workflow.add_child(step)
    step.set_color("#ff6600")
    tree = DocumentTree()
    tree.set_doc(doc)

    workflow_row = tree.find_row(workflow.uid)
    step_row = tree.find_row(step.uid)
    assert workflow_row is not None and step_row is not None
    assert workflow_row.has_css_class("rf-color-00ccff")
    assert step_row.has_css_class("rf-color-ff6600")
    assert step_row.has_css_class("rf-colored")


@pytest.mark.ui
def test_an_uncolored_step_has_no_trailing_border():
    """A step without a color shows none; its workflow's is not copied."""
    doc = Doc()
    workflow = doc.workflows[0]
    step = Step(typelabel="Contour", name="Cut")
    workflow.add_child(step)
    tree = DocumentTree()
    tree.set_doc(doc)

    step_row = tree.find_row(step.uid)
    assert step_row is not None
    assert not step_row.has_css_class("rf-colored")
    assert not any(
        name.startswith("rf-color-") for name in step_row.get_css_classes()
    )

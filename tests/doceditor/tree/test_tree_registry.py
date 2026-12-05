"""Tests for the node registry contract.

These check the property the registry exists for: a kind or a section
that is declared is used, without any other module being edited. They
build a registry of their own rather than touching the one the app
uses, so a declaration under test cannot leak into other tests.
"""

from rayforge.core.doc import Doc
from rayforge.core.group import Group
from rayforge.core.step import Step
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.tree.nodes import (
    NodeRegistry,
    NodeType,
    Section,
    build_rows,
    node_registry,
)
from rayforge.doceditor.tree.specs import NodeSpec


def _spec(kind: str, label: str):
    """A builder that returns a row of *kind* with a fixed label."""

    def build(item, depth, state) -> NodeSpec:
        return NodeSpec(kind=kind, uid=item.uid, depth=depth, label=label)

    return build


def _one_section(*kinds: str) -> Section:
    return Section(
        name="test",
        title="Test",
        noun=("{n} item", "{n} items"),
        empty_hint="Nothing",
        add_tooltip="Add",
        items=lambda state: [w for w in state.doc.all_workpieces],
        contains=lambda item: isinstance(item, WorkPiece),
        holds=kinds,
    )


def test_a_declared_kind_is_drawn():
    """Registering a kind for a model class is enough to make it appear."""
    registry = NodeRegistry()
    registry.register_section(_one_section())
    registry.register(
        NodeType(
            kind="custom",
            spec=_spec("custom", "Custom"),
            model_type=WorkPiece,
        )
    )
    doc = Doc()
    doc.add_child(WorkPiece("A"))

    rows = build_rows(doc, {"test": True}, registry=registry)

    assert [row.kind for row in rows] == ["section", "custom"]
    assert rows[1].label == "Custom"


def test_a_kind_declared_for_a_base_class_draws_its_subclasses():
    """A subclass that registers nothing inherits its parent's row.

    This is what lets a new step or workflow type reuse the existing row
    and override only the parts that differ.
    """

    class SpecialStep(Step):
        pass

    registry = NodeRegistry()
    registry.register_section(
        Section(
            name="test",
            title="Test",
            noun=("{n} step", "{n} steps"),
            empty_hint="Nothing",
            add_tooltip="Add",
            items=lambda state: [
                s for w in state.doc.workflows for s in w.steps
            ],
            contains=lambda item: isinstance(item, Step),
        )
    )
    registry.register(
        NodeType(kind="step", spec=_spec("step", "Step"), model_type=Step)
    )
    doc = Doc()
    doc.workflows[0].add_child(SpecialStep(typelabel="Special", name="S"))

    rows = build_rows(doc, {"test": True}, registry=registry)

    assert [row.kind for row in rows] == ["section", "step"]


def test_a_section_decides_which_children_belong_to_it():
    """A container's mixed children go to the section that claims them."""
    registry = NodeRegistry()
    registry.register_section(
        Section(
            name="parts",
            title="Parts",
            noun=("{n} part", "{n} parts"),
            empty_hint="Nothing",
            add_tooltip="Add",
            items=lambda state: state.doc.content_items,
            contains=lambda item: isinstance(item, WorkPiece),
        )
    )
    registry.register(
        NodeType(kind="part", spec=_spec("part", "Part"), model_type=WorkPiece)
    )
    doc = Doc()
    doc.add_child(Group("G"))
    doc.add_child(WorkPiece("A"))

    rows = build_rows(doc, {"parts": True}, registry=registry)

    # The group is not claimed by this section, so only the part is.
    assert [row.uid for row in rows[1:]] == [doc.content_items[1].uid]


def test_an_unclaimed_item_is_skipped_not_fatal():
    """A document may hold a kind this build cannot draw."""
    registry = NodeRegistry()
    registry.register_section(_one_section())
    doc = Doc()
    doc.add_child(WorkPiece("A"))

    rows = build_rows(doc, {"test": True}, registry=registry)

    assert [row.kind for row in rows] == ["section"]


def test_a_section_is_listed_in_its_declared_order():
    """Sections sort by the order they declare, not registration order."""
    registry = NodeRegistry()
    for name, order in (("second", 200), ("first", 100)):
        registry.register_section(
            Section(
                name=name,
                title=name,
                noun=("{n} item", "{n} items"),
                empty_hint="Nothing",
                add_tooltip="Add",
                items=lambda state: [],
                contains=lambda item: False,
                order=order,
            )
        )

    rows = build_rows(Doc(), {}, registry=registry)

    assert [row.section for row in rows] == ["first", "second"]


def test_a_sections_holds_decide_its_top_level_drops():
    """The section declares the kinds its top level accepts."""
    registry = NodeRegistry()
    registry.register_section(_one_section("part", "group"))

    assert registry.section_holds("test", "part") is True
    assert registry.section_holds("test", "group") is True
    assert registry.section_holds("test", "step") is False
    assert registry.section_holds("missing", "part") is False


def test_a_kinds_fold_default_comes_from_its_declaration():
    """Whether a kind starts unfolded is part of declaring it."""
    registry = NodeRegistry()
    registry.register(
        NodeType(
            kind="open",
            spec=_spec("open", "Open"),
            model_type=WorkPiece,
            expanded=True,
        )
    )
    registry.register(
        NodeType(kind="shut", spec=_spec("shut", "Shut"), model_type=Group)
    )

    assert registry.expanded_default("open") is True
    assert registry.expanded_default("shut") is False
    assert registry.expanded_default("unknown") is False


def test_a_rowless_kind_is_reported():
    """A declared kind with no widget is a mistake worth naming."""
    registry = NodeRegistry()
    registry.register(NodeType(kind="orphan", spec=_spec("orphan", "O")))

    assert registry.kinds_without_rows() == {"orphan"}


def test_every_shipped_kind_has_a_row_class():
    """The registry the app uses must be paintable in full.

    The row classes are registered by the widget module, so this asserts
    that importing the tree registers one for every declared kind; a
    missing one would otherwise surface as a LookupError on refresh.
    """
    from rayforge.doceditor.tree import tree as tree_view

    # Importing the view is what registers the widgets.
    assert tree_view._row_class_for("step") is not None
    assert node_registry.kinds_without_rows() == set()

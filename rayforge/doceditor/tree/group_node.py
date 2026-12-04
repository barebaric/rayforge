"""The row for one group of parts."""

from collections.abc import Set as AbstractSet
from gettext import ngettext

from gi.repository import Gtk

from ...core.group import Group
from ...core.workpiece import WorkPiece
from .node import NodeRow, reused_row
from .specs import NodeSpec
from .workpiece_node import WorkPieceNode

_GROUP_ICON = "layers-symbolic"


class GroupNode(NodeRow):
    """The row for one group, optionally followed by the parts inside."""

    def __init__(
        self,
        group: Group,
        depth: int = 1,
        expanded: AbstractSet[str] = frozenset(),
        selected: AbstractSet[str] = frozenset(),
        callbacks=None,
    ):
        super().__init__(
            self.build_spec(group, depth, expanded, selected), callbacks
        )

    @staticmethod
    def build_spec(
        group: Group,
        depth: int = 1,
        expanded: AbstractSet[str] = frozenset(),
        selected: AbstractSet[str] = frozenset(),
    ) -> NodeSpec:
        members = group.all_workpieces
        return NodeSpec(
            kind="group",
            uid=group.uid,
            depth=depth,
            label=group.name,
            icon=_GROUP_ICON,
            detail=ngettext("{n} part", "{n} parts", len(members)).format(
                n=len(members)
            ),
            eye=True,
            on=group.visible,
            multi_selectable=True,
            selected=group.uid in selected,
            has_children=bool(group.children),
            expanded=group.uid in expanded,
        )

    @classmethod
    def build_rows(
        cls,
        group: Group,
        depth: int,
        expanded: AbstractSet[str],
        selected: AbstractSet[str],
        callbacks,
        reuse=None,
    ) -> list[Gtk.Widget]:
        spec = cls.build_spec(group, depth, expanded, selected)
        rows: list[Gtk.Widget] = [
            reused_row(
                reuse,
                spec,
                cls,
                lambda: cls(group, depth, expanded, selected, callbacks),
            )
        ]
        if group.uid not in expanded:
            return rows
        for member in group.children:
            if isinstance(member, Group):
                rows.extend(
                    cls.build_rows(
                        member,
                        depth + 1,
                        expanded,
                        selected,
                        callbacks,
                        reuse=reuse,
                    )
                )
            elif isinstance(member, WorkPiece):
                rows.extend(
                    WorkPieceNode.build_rows(
                        member,
                        depth + 1,
                        expanded,
                        selected,
                        callbacks,
                        reuse=reuse,
                    )
                )
        return rows

"""The row for one group of parts, and the mixin its siblings share.

A group and a workpiece are both canvas content: they can be selected
together, hidden, and dragged onto a workflow. That shared behaviour
lives in :class:`ContentNode` so neither class has to restate it and no
caller has to ask which of the two it is holding.
"""

from gettext import gettext as _
from gettext import ngettext

from ...core.group import Group
from .node import NodeRow
from .specs import NodeSpec

_GROUP_ICON = "layers-symbolic"


class ContentNode(NodeRow):
    """A row for an item that exists on the canvas.

    Anything that can take part in a multi-row selection, carry a
    visibility toggle and be assigned to a workflow is content. The
    group and the workpiece both are; the row kinds that merely describe
    a document are not.
    """

    multi_selectable = True

    def menu_items(self) -> list:
        return [(_("Rename"), self.start_rename)]


class GroupNode(ContentNode):
    """The row for one group, optionally followed by the parts inside."""

    SPEC_KIND = "group"
    default_expanded = True
    hover_reporting = True

    @classmethod
    def build_spec(cls, group: Group, depth: int, context) -> NodeSpec:
        members = group.all_workpieces
        return cls.make_spec(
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
            selected=group.uid in context.selected,
            has_children=bool(group.children),
            expanded=context.is_expanded(cls, group.uid),
        )

    @classmethod
    def child_rows(cls, group: Group, depth: int, context):
        if not context.is_expanded(cls, group.uid):
            return []
        from .sections import CONTENT_ROWS

        rows: list[NodeRow] = []
        for member in group.children:
            row_class = CONTENT_ROWS.get(type(member))
            if row_class is None:
                continue
            rows.extend(context.extend(row_class, [member], depth))
        return rows

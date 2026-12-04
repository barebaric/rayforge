"""A collapsible section header in the document tree."""

from gettext import ngettext

from .node import NodeRow
from .specs import NodeSpec


class SectionNode(NodeRow):
    """A non-selectable header that folds the rows below it."""

    SPEC_KIND = "section"
    default_expanded = True

    def __init__(self, section, callbacks=None, context=None, depth=0):
        super().__init__(section, callbacks, context, depth)
        self.set_activatable(False)
        self.set_selectable(False)

    def build_widgets(self, spec: NodeSpec) -> bool:
        self._build_section_row(spec)
        return True

    @classmethod
    def build_spec(cls, section, depth: int, context) -> NodeSpec:
        singular, plural = section.noun
        count = section.count(context.doc)
        return cls.make_spec(
            uid=f"section:{section.name}",
            section=section.name,
            label=section.title,
            subtitle=ngettext(singular, plural, count).format(n=count),
            selectable=False,
            has_children=True,
            expanded=context.is_expanded(cls, section.name),
            add_tooltip=section.add_tooltip,
        )

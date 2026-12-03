"""The row for one machine setup."""

from gettext import gettext as _
from gettext import ngettext

from .node import NodeRow
from .specs import NodeSpec


class SetupNode(NodeRow):
    """Shows a setup's name, mode, WCS, and workflow count."""

    def __init__(self, setup, selected: bool = False, callbacks=None):
        super().__init__(self.build_spec(setup, selected), callbacks)

    @staticmethod
    def build_spec(setup, selected: bool = False) -> NodeSpec:
        count = len(setup.workflows)
        workflows = ngettext("{n} workflow", "{n} workflows", count).format(
            n=count
        )
        mode = _("Rotary") if setup.rotary_enabled else _("Flat")
        if setup.wcs:
            subtitle = _("{mode} · {wcs} · {workflows}").format(
                mode=mode, wcs=setup.wcs, workflows=workflows
            )
        else:
            subtitle = _("{mode} · {workflows}").format(
                mode=mode, workflows=workflows
            )
        doc = setup.doc
        return NodeSpec(
            kind="setup",
            uid=setup.uid,
            label=setup.name,
            icon="layer-symbolic",
            icon_size=20,
            subtitle=subtitle,
            active=doc is not None and doc.active_setup_uid == setup.uid,
            selected=selected,
        )

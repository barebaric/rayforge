"""The row for one machine setup."""

from gettext import gettext as _
from gettext import ngettext

from .node import CheckMenuItem, NodeRow
from .specs import NodeSpec


class SetupNode(NodeRow):
    """Shows a setup's name, mode, WCS, and workflow count."""

    SPEC_KIND = "setup"
    has_twisty = False
    has_eye = False
    has_active_toggle = True
    css_class = "rf-setup"

    @property
    def setup(self):
        return self.item

    @classmethod
    def build_spec(cls, setup, depth: int, context) -> NodeSpec:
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
        return cls.make_spec(
            uid=setup.uid,
            label=setup.name,
            icon="layer-symbolic",
            subtitle=subtitle,
            active=doc is not None and doc.active_setup_uid == setup.uid,
            selected=setup.uid in context.selected,
        )

    def menu_items(self) -> list:
        host = self._callbacks
        setup = self.setup
        doc = setup.doc
        items: list = [
            CheckMenuItem(
                _("Active Setup"),
                lambda: host.active_setup_requested.send(host, setup=setup),
                doc is not None and doc.active_setup_uid == setup.uid,
            ),
            (
                _("Setup Settings…"),
                lambda: host.setup_settings_requested.send(host, setup=setup),
            ),
            (_("Rename"), self.start_rename),
        ]
        if not setup.workflows:
            items.append(
                (
                    _("Delete"),
                    lambda: host.setup_delete_requested.send(
                        host, setup=setup
                    ),
                )
            )
        return items

    def on_activate(self, double: bool) -> None:
        self._callbacks.setup_settings_requested.send(
            self._callbacks, setup=self.setup
        )

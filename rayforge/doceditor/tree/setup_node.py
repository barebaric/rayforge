"""The row for one machine setup."""

from gettext import gettext as _

from .node import CheckMenuItem, NodeRow


class SetupNode(NodeRow):
    """Shows a setup's name, mode, WCS, and workflow count."""

    has_twisty = False
    has_eye = False
    has_active_toggle = True
    css_class = "rf-setup"

    def menu_items(self):
        host = self._host
        setup = host.find_setup(self.spec.uid)
        if setup is None:
            return []
        doc = host.doc
        items = [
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
        setup = self._host.find_setup(self.spec.uid)
        if setup is not None:
            self._host.setup_settings_requested.send(self._host, setup=setup)

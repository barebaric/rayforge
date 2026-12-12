"""The settings page for the built-in MCP server.

The bind address and port are written to the addon's settings file and
the endpoint is restarted right away, so a client can reconnect
without restarting Rayforge.
"""

from __future__ import annotations

from gettext import gettext as _

from gi.repository import Adw, Gtk

from rayforge.ui_gtk.shared.pref_rows.base import SpinRow
from rayforge.ui_gtk.shared.preferences_page import TrackedPreferencesPage

from . import service
from .settings import Settings, is_local_address, load_settings, save_settings


class McpSettingsPage(TrackedPreferencesPage):
    """Settings for the built-in MCP server."""

    key = "mcp"

    def __init__(self):
        super().__init__(
            title=_("MCP Server"),
            icon_name="network-server-symbolic",
        )
        self._settings = load_settings()
        self._build()

    def _build(self) -> None:
        group = Adw.PreferencesGroup(
            title=_("Server"),
            description=_(
                "The address and port the MCP endpoint listens on while "
                "the addon is enabled."
            ),
        )

        self._host_row = Adw.EntryRow(title=_("Bind Address"))
        self._host_row.set_text(self._settings.bind_address)
        group.add(self._host_row)

        self._port_row = SpinRow(
            _("Port"),
            _("TCP port of the MCP endpoint"),
            lower=1,
            upper=65535,
            step_increment=1,
            digits=0,
            value=self._settings.port,
        )
        group.add(self._port_row)

        self._endpoint_row = Adw.ActionRow(title=_("Endpoint"))
        self._endpoint_label = Gtk.Label(
            label=self._settings.url,
            selectable=True,
            xalign=0,
        )
        self._endpoint_label.add_css_class("dim-label")
        self._endpoint_label.set_valign(Gtk.Align.CENTER)
        self._endpoint_row.add_suffix(self._endpoint_label)
        group.add(self._endpoint_row)

        self._warning_row = Adw.ActionRow(
            title=_("Network access"),
            subtitle=_(
                "Any computer that can reach this address can read and "
                "edit the open document."
            ),
        )
        group.add(self._warning_row)

        save_row = Adw.ActionRow(
            title=_("Save"),
            subtitle=_("Restarts the endpoint with the new address."),
        )
        save_button = Gtk.Button(label=_("Save"))
        save_button.add_css_class("suggested-action")
        save_button.set_valign(Gtk.Align.CENTER)
        save_button.connect("clicked", lambda *_: self._save())
        save_row.add_suffix(save_button)
        group.add(save_row)

        self._status_row = Adw.ActionRow(title=_("Status"))
        group.add(self._status_row)

        self.add(group)

        self._host_row.connect("changed", self._on_form_changed)
        self._port_row.value_changed.connect(self._on_form_changed)
        self._update_preview()

    def _form_settings(self) -> Settings | None:
        """The values on screen, or None when the address is empty."""
        host = self._host_row.get_text().strip()
        if not host:
            return None
        return Settings(
            bind_address=host,
            port=self._port_row.get_int_value(),
        )

    def _on_form_changed(self, *_args) -> None:
        self._update_preview()

    def _update_preview(self) -> None:
        settings = self._form_settings()
        if settings is None:
            self._endpoint_label.set_label("\u2014")
            self._warning_row.set_visible(False)
            return
        self._endpoint_label.set_label(settings.url)
        self._warning_row.set_visible(
            not is_local_address(settings.bind_address)
        )

    def _save(self) -> None:
        settings = self._form_settings()
        if settings is None:
            self._host_row.add_css_class("error")
            self._status_row.set_subtitle(
                _("Enter a bind address, such as 127.0.0.1.")
            )
            return

        self._host_row.remove_css_class("error")
        try:
            save_settings(settings)
        except OSError as error:
            self._status_row.set_subtitle(
                _("Could not save the settings: {error}").format(error=error)
            )
            return
        self._settings = settings

        error = service.restart()
        if error:
            self._status_row.set_subtitle(
                _("Could not start the server: {error}").format(error=error)
            )
            return
        self._status_row.set_subtitle(
            _("Listening on {url}").format(url=settings.url)
        )

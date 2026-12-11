"""The Rayforge Cloud settings page.

The addon has its own account settings instead of borrowing the page of
another provider: depth maps are a cloud service.
"""

from __future__ import annotations

from gettext import gettext as _

from gi.repository import Adw, Gtk

from rayforge.ui_gtk.shared.preferences_page import TrackedPreferencesPage

from .settings import (
    DEFAULT_SERVER_URL,
    Settings,
    load_settings,
    save_settings,
)


class RayforgeCloudSettingsPage(TrackedPreferencesPage):
    """Connection settings for the Rayforge Cloud services."""

    key = "raycloud"

    def __init__(self):
        super().__init__(
            title=_("Rayforge Cloud"),
            icon_name="network-server-symbolic",
        )
        self._settings = load_settings()
        self._build()

    def _build(self) -> None:
        group = Adw.PreferencesGroup(
            title=_("Connection"),
            description=_(
                "The server and account used by every Rayforge Cloud service."
            ),
        )
        self._url_row = Adw.EntryRow(title=_("Server URL"))
        self._url_row.set_text(self._settings.server_url)
        group.add(self._url_row)

        self._api_row = Adw.PasswordEntryRow(title=_("API Key"))
        self._api_row.set_text(self._settings.api_key)
        group.add(self._api_row)

        self._license_row = Adw.PasswordEntryRow(title=_("Licence Key"))
        self._license_row.set_text(self._settings.license_key)
        group.add(self._license_row)

        save_row = Adw.ActionRow(
            title=_("Save"),
            subtitle=_("Applies to the next service request."),
        )
        save_button = Gtk.Button(label=_("Save"))
        save_button.add_css_class("suggested-action")
        save_button.set_valign(Gtk.Align.CENTER)
        save_button.connect("clicked", lambda *_: self._save())
        save_row.add_suffix(save_button)
        group.add(save_row)

        self._status_row = Adw.ActionRow(title=_("Status"), subtitle="")
        group.add(self._status_row)
        self.add(group)

    def _save(self) -> None:
        settings = Settings(
            server_url=self._url_row.get_text().strip() or DEFAULT_SERVER_URL,
            api_key=self._api_row.get_text().strip(),
            license_key=self._license_row.get_text().strip(),
            license_product_id=self._settings.license_product_id,
        )
        save_settings(settings)
        self._settings = settings
        self._status_row.set_subtitle(_("Settings saved."))

"""Settings page: server URL and API key.

Deliberately a plain :class:`Adw.PreferencesPage` rather than a tracked
one, so the reported path is the addon's own ``/addons/aicloud/settings``
row instead of a generic ``/settings/...`` entry.
"""

from __future__ import annotations

import asyncio
import logging
from gettext import gettext as _

import aiohttp
from gi.repository import Adw, Gtk

from rayforge.shared.tasker import task_mgr
from rayforge.ui_gtk.addon_manager.link import AddonPurchaseButton

from ..client import DepthClient, DepthServiceError
from ..settings import Settings, load_settings, save_settings
from ..telemetry import track_settings_view

logger = logging.getLogger(__name__)

ADDON_NAME = "aicloud"


class AICloudPage(Adw.PreferencesPage):
    """Contributes the AI Depth settings page."""

    def __init__(self, **kwargs):
        # The settings window builds its sidebar from these two
        # properties: title as the label, icon_name through get_icon().
        # They belong to the widget, not to this addon's markup, so they
        # are set here rather than by overriding accessors.
        super().__init__(
            title=_("AI Depth"),
            icon_name="ai-symbolic",
            **kwargs,
        )
        self.connect("map", self._on_map)
        self._settings = load_settings()

        group = Adw.PreferencesGroup(
            title=_("Connection"),
            description=_(
                "The server that converts photos into depth maps. "
                "Changes apply immediately."
            ),
        )

        self._url_row = Adw.EntryRow(title=_("Server URL"))
        self._url_row.set_text(self._settings.server_url)
        self._url_row.connect("changed", self._on_url_changed)
        group.add(self._url_row)

        self._status = Adw.ActionRow(
            title=_("API Key"),
            subtitle=_("Not checked yet"),
        )
        test_button = Gtk.Button(label=_("Test"), valign=Gtk.Align.CENTER)
        test_button.connect("clicked", lambda *_: self._test())
        self._status.add_suffix(test_button)
        group.add(self._status)

        self.add(group)
        self.add(self._build_tier_group())

    def _on_url_changed(self, row) -> None:
        """Applies the server URL as it is edited.

        Instant apply rather than a Save button: the value is a single
        text field, and a settings page that silently discards edits
        unless a button is pressed is the behaviour this page used to
        have.
        """
        settings = self._current()
        save_settings(settings)
        self._settings = settings

    def _on_map(self, _widget) -> None:
        """Refreshes the plan when the page is shown.

        Run on every map rather than once, so switching to the page
        after activating a licence shows the new tier. It only queries
        when a key already exists: provisioning one is an explicit step,
        not something that happens because a page was displayed.
        """
        track_settings_view()
        if self._settings.api_key:
            self._test()

    def _build_tier_group(self) -> Adw.PreferencesGroup:
        """The paid tier, which only the server can decide."""
        group = Adw.PreferencesGroup(
            title=_("Plan"),
            description=_(
                "The free plan includes a few conversions a day. A "
                "licence raises the limit; the server checks it and "
                "applies the new limit to your API key."
            ),
        )

        self._tier_row = Adw.ActionRow(
            title=_("Current plan"), subtitle=_("Not checked yet")
        )
        group.add(self._tier_row)

        self._license_row = Adw.PasswordEntryRow(title=_("Licence Key"))
        self._license_row.set_text(self._settings.license_key)
        self._license_row.connect("changed", self._on_license_changed)
        group.add(self._license_row)

        activate_button = Gtk.Button(
            label=_("Activate"), valign=Gtk.Align.CENTER
        )
        activate_button.connect("clicked", lambda *_: self._activate())
        self._license_row.add_suffix(activate_button)

        # Rayforge decides whether there is an upgrade to offer, from the
        # manifest's purchase_url. With it empty the button hides itself,
        # the row hides with it, and the addon never has to know whether
        # the tier is for sale.
        self._buy_row = Adw.ActionRow()
        self._buy_button = AddonPurchaseButton(ADDON_NAME)
        self._buy_row.add_suffix(self._buy_button)
        self._buy_row.set_visible(self._buy_button.get_visible())
        group.add(self._buy_row)

        return group

    def _on_license_changed(self, row) -> None:
        """Stores the licence key as it is typed."""
        settings = self._current()
        save_settings(settings)
        self._settings = settings

    def _current(self) -> Settings:
        settings = load_settings()
        settings.server_url = self._url_row.get_text().strip()
        settings.license_key = self._license_row.get_text().strip()
        return settings

    def _activate(self) -> None:
        """Sends the licence to the server, which decides the tier."""
        settings = self._current()
        if not settings.api_key:
            self._tier_row.set_subtitle(_("Add an API key first."))
            return
        if not settings.license_key:
            self._tier_row.set_subtitle(_("Enter a licence key first."))
            return

        save_settings(settings)
        self._tier_row.set_subtitle(_("Checking the licence..."))

        async def run():
            return await DepthClient(settings).claim_license(
                settings.license_product_id, settings.license_key
            )

        self._run_async(run, self._on_activated)

    def _on_activated(self, tier: str) -> None:
        if not tier:
            self._tier_row.set_subtitle(
                _("The licence did not unlock a tier.")
            )
            return
        self._tier_row.set_subtitle(tier)
        self._status.set_title(_("Activated. Test the connection."))

    def _run_async(self, factory, on_success) -> None:
        """Runs a coroutine on the task manager loop, on the main thread."""
        future = asyncio.run_coroutine_threadsafe(factory(), task_mgr.loop)

        def done(fut):
            try:
                value = fut.result()
            except DepthServiceError as error:
                message = str(error)
            except aiohttp.ClientError as error:
                message = _("Network error: %s") % error
            except Exception as error:
                logger.exception("Licence activation failed")
                message = _("Could not activate: %s") % error
            else:
                task_mgr.schedule_on_main_thread(on_success, value)
                return
            task_mgr.schedule_on_main_thread(
                self._tier_row.set_subtitle, message
            )

        future.add_done_callback(done)

    def _save(self):
        save_settings(self._current())
        self._status.set_subtitle(_("Saved"))

    def _test(self):
        """Checks the connection, provisioning a key if there is none.

        The user should never have to obtain an API key by hand: the
        server issues free ones, so the page asks for one when it is
        missing and then reports the limits it got.
        """
        settings = self._current()
        save_settings(settings)
        self._status.set_subtitle(_("Checking…"))

        async def run():
            return await self._provision_and_check(settings)

        future = asyncio.run_coroutine_threadsafe(run(), task_mgr.loop)

        def done(fut):
            try:
                message = fut.result()
            except DepthServiceError as error:
                message = str(error)
            except aiohttp.ClientError as error:
                message = _("Network error: %s") % error
            except Exception as error:
                logger.exception("Connection test failed")
                message = _("Could not connect: %s") % error
            task_mgr.schedule_on_main_thread(
                self._status.set_subtitle, message
            )

        future.add_done_callback(done)

    async def _provision_and_check(self, settings: Settings) -> str:
        """Returns a status line, issuing a key first when needed."""
        client = DepthClient(settings)
        if not settings.api_key:
            issued = await client.request_key(label=_("AI Depth"))
            settings.api_key = str(issued["api_key"])
            save_settings(settings)
            task_mgr.schedule_on_main_thread(
                self._on_key_issued, settings.api_key
            )
            # The response already carries the limits, so there is no
            # need for a second round trip just to print them.
            limits = issued.get("limits") or {}
            return _(
                "Connected on the free plan, %(requests)s conversions a day."
            ) % {"requests": limits.get("daily_requests", 0)}

        return await client.check()

    def _on_key_issued(self, api_key: str) -> None:
        """Shows that a key now exists without revealing it."""
        self._settings = load_settings()
        self._status.set_subtitle(
            _("API key issued automatically (%s…)") % api_key[:6]
        )

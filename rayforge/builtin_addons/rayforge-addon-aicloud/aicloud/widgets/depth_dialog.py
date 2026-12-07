"""The Generate Depth Map dialog.

Shows the part being converted, lets the user adjust the two settings
that matter for engraving, and inserts the result as a new part.
"""

from __future__ import annotations

import asyncio
import logging
from gettext import gettext as _

import pyvips
from gi.repository import Adw, Gdk, GLib, Gtk

from rayforge.shared.tasker import task_mgr
from rayforge.ui_gtk.shared.addon_link import AddonSettingsLink
from rayforge.ui_gtk.shared.patched_dialog_window import PatchedDialogWindow
from rayforge.ui_gtk.shared.slider import create_slider_row

from ..client import DepthClient, DepthServiceError
from ..services.parts import insert_depth_part
from ..services.source_image import preview_texture_bytes, workpiece_to_png
from ..settings import (
    MAX_PROCESS_RES,
    MIN_PROCESS_RES,
    load_settings,
    save_settings,
)
from ..telemetry import track_depth_generated, track_depth_view

logger = logging.getLogger(__name__)

ADDON_NAME = "aicloud"
DEFAULT_WIDTH = 640


class DepthMapDialog(PatchedDialogWindow):
    """Converts the selected part into a grayscale depth map."""

    def __init__(self, parent, editor, workpiece):
        super().__init__(transient_for=parent, skip_usage_tracking=True)
        self._editor = editor
        self._workpiece = workpiece
        self._settings = load_settings()
        self._source_png: bytes | None = None
        self._running = False

        self.set_title(_("Generate Depth Map"))
        self.set_default_size(DEFAULT_WIDTH, -1)

        view = Adw.ToolbarView()
        view.add_top_bar(self._build_header())
        view.set_content(self._build_page())
        self.set_content(view)

        self._load_preview()
        track_depth_view()

    def _build_header(self) -> Adw.HeaderBar:
        header = Adw.HeaderBar()
        self._cancel_button = Gtk.Button(label=_("Cancel"))
        self._cancel_button.connect("clicked", lambda *_: self.close())
        header.pack_start(self._cancel_button)

        self._generate_button = Gtk.Button(label=_("Generate"))
        self._generate_button.add_css_class("suggested-action")
        self._generate_button.connect("clicked", lambda *_: self._start())
        header.pack_end(self._generate_button)
        return header

    def _build_page(self) -> Gtk.Widget:
        box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=18,
            margin_top=18,
            margin_bottom=18,
            margin_start=18,
            margin_end=18,
        )

        self._preview = Gtk.Picture()
        self._preview.set_can_shrink(True)
        self._preview.set_content_fit(Gtk.ContentFit.CONTAIN)
        self._preview.set_size_request(-1, 220)
        frame = Gtk.Frame()
        frame.set_child(self._preview)
        box.append(frame)

        self._status = Gtk.Label(
            label=_("Converting %s") % self._workpiece.name,
            wrap=True,
            xalign=0.0,
        )
        self._status.add_css_class("caption")
        box.append(self._status)

        # The free plan has a daily cap, and the place to raise it is the
        # addon's settings page. A quiet link here is enough: the dialog
        # is not the place for a sales pitch, and the same link is what
        # the quota message points at.
        self._settings_link = AddonSettingsLink(
            ADDON_NAME,
            text=_("Free plan limits and API key"),
            parent_window=self,
        )
        self._settings_link.add_css_class("caption")
        box.append(self._settings_link)

        self._progress = Gtk.ProgressBar()
        self._progress.set_visible(False)
        box.append(self._progress)

        group = Adw.PreferencesGroup(title=_("Depth"))
        self._enhance_row = Adw.SwitchRow(
            title=_("Enhance Relief"),
            subtitle=_(
                "Bring out surface detail. Turn off to keep the model's "
                "own depth range, which is flatter but strictly faithful."
            ),
            active=self._settings.enhance,
        )
        group.add(self._enhance_row)

        self._invert_row = Adw.SwitchRow(
            title=_("Invert"),
            subtitle=_("Bright areas become the deepest cuts."),
            active=self._settings.invert,
        )
        group.add(self._invert_row)

        self._clip_scale_adjustment = Gtk.Adjustment(
            value=self._settings.clip_limit,
            lower=1.0,
            upper=6.0,
            step_increment=0.5,
        )
        self._clip_row, self._clip_scale = create_slider_row(
            title=_("Enhancement Strength"),
            adjustment=self._clip_scale_adjustment,
            subtitle=_("Higher lifts more relief, and more noise."),
            digits=1,
        )
        self._clip_row.set_visible(self._settings.enhance)
        self._enhance_row.connect(
            "notify::active",
            lambda row, _p: self._clip_row.set_visible(row.get_active()),
        )
        group.add(self._clip_row)
        box.append(group)

        detail = Adw.PreferencesGroup(title=_("Detail"))
        self._res_adjustment = Gtk.Adjustment(
            value=float(self._settings.process_res),
            lower=float(MIN_PROCESS_RES),
            upper=float(MAX_PROCESS_RES),
            step_increment=128.0,
            page_increment=256.0,
        )
        self._res_row, self._res_scale = create_slider_row(
            title=_("Resolution"),
            adjustment=self._res_adjustment,
            subtitle=_(
                "Pixels the model works at. Higher keeps finer surface "
                "detail and costs more time."
            ),
            digits=0,
        )
        detail.add(self._res_row)
        box.append(detail)

        return box

    def _load_preview(self):
        try:
            self._source_png = workpiece_to_png(self._workpiece)
        except (ValueError, OSError, pyvips.Error) as error:
            # Rendering goes through the part's image stack and then
            # vips: ValueError is the "nothing to render" case raised by
            # the helper, OSError covers a decode failure, and
            # pyvips.Error a write failure. All three mean the same
            # thing to the user, so they share one message.
            logger.warning("Could not render the part: %s", error)
            self._show_error(_("This part cannot be converted: %s") % error)
            self._generate_button.set_sensitive(False)
            return

        texture = self._texture_from(self._source_png)
        if texture is not None:
            self._preview.set_paintable(texture)

    def _texture_from(
        self, png: bytes, max_edge: int = 640
    ) -> Gdk.Texture | None:
        try:
            return Gdk.Texture.new_from_bytes(
                GLib.Bytes.new(preview_texture_bytes(png, max_edge))
            )
        except Exception:
            logger.debug("Could not build a preview texture", exc_info=True)
            return None

    def _current_settings(self):
        settings = load_settings()
        settings.enhance = self._enhance_row.get_active()
        settings.invert = self._invert_row.get_active()
        settings.clip_limit = float(self._clip_scale_adjustment.get_value())
        settings.process_res = int(self._res_adjustment.get_value())
        return settings

    def _start(self):
        if self._running or self._source_png is None:
            return
        from gettext import gettext as _

        settings = self._current_settings()
        if not settings.configured:
            self._show_error(
                _("No API key configured. Add one under Settings - AI Depth.")
            )
            return

        save_settings(settings)
        self._running = True
        self._set_busy(True)
        self._status.set_text(_("Generating depth map..."))

        future = asyncio.run_coroutine_threadsafe(
            self._generate(self._source_png, settings), task_mgr.loop
        )
        future.add_done_callback(self._on_done)

    async def _generate(self, png: bytes, settings):
        client = DepthClient(settings)
        return await client.generate(png)

    def _on_done(self, future):
        try:
            result = future.result()
        except DepthServiceError as error:
            task_mgr.schedule_on_main_thread(self._on_error, str(error))
            return
        except Exception as error:
            logger.exception("Depth generation failed")
            task_mgr.schedule_on_main_thread(
                self._on_error, _("Conversion failed: %s") % error
            )
            return
        task_mgr.schedule_on_main_thread(self._on_success, result)

    def _on_success(self, result):
        self._running = False
        self._set_busy(False)
        try:
            insert_depth_part(self._editor, result.png, self._workpiece)
        except Exception as error:
            logger.exception("Could not insert the depth part")
            self._show_error(_("Could not add the result: %s") % error)
            return

        track_depth_generated(enhanced=True, model=result.model)
        self._editor.notification_requested.send(
            self,
            message=_("Added %s") % (self._workpiece.name + " (depth)"),
        )
        self.close()

    def _on_error(self, message: str):
        self._running = False
        self._set_busy(False)
        self._show_error(message)

    def _show_error(self, message: str):
        self._status.set_text(message)
        self._status.add_css_class("error")

    def _set_busy(self, busy: bool):
        self._progress.set_visible(busy)
        if busy:
            self._progress.pulse()
        self._generate_button.set_sensitive(not busy)
        self._cancel_button.set_sensitive(not busy)

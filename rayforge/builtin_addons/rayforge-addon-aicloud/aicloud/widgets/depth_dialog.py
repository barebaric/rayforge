"""The Generate Depth Map dialog.

Shows the part being converted, lets the user adjust the two settings
that matter for engraving, and previews the resulting depth map before
it is added to the document as a new part.
"""

from __future__ import annotations

import asyncio
import logging
from gettext import gettext as _

import pyvips
from gi.repository import Adw, Gdk, GLib, Gtk, Pango

from rayforge.context import get_context
from rayforge.shared.tasker import task_mgr
from rayforge.ui_gtk.shared.patched_dialog_window import PatchedDialogWindow
from rayforge.ui_gtk.shared.slider import create_slider_row

from ..client import DepthResponse, DepthServiceError
from ..provider import (
    RayforgeCloudProvider,
    ensure_provider_config,
    find_provider_config,
)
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

DEFAULT_WIDTH = 640


class DepthMapDialog(PatchedDialogWindow):
    """Converts the selected part into a grayscale depth map."""

    def __init__(self, parent, editor, workpiece):
        super().__init__(transient_for=parent, skip_usage_tracking=True)
        self._editor = editor
        self._workpiece = workpiece
        self._settings = load_settings()
        self._source_png: bytes | None = None
        self._result: DepthResponse | None = None
        self._params: dict = {}
        self._running = False

        self.set_title(_("Generate Depth Map"))
        self.set_default_size(DEFAULT_WIDTH, -1)

        view = Adw.ToolbarView()
        view.add_top_bar(self._build_header())
        view.set_content(self._build_page())
        self.set_content(view)

        self._load_preview()
        track_depth_view()
        self._load_plan()

    def _load_plan(self) -> None:
        """Shows the current plan, without making the user ask for it."""
        config = find_provider_config()
        if config is None:
            self._plan_row.set_subtitle(_("Set up automatically on first use"))
            return
        if not config.api_key:
            self._plan_row.set_subtitle(
                _("A key is issued automatically on first use")
            )
            return

        provider = RayforgeCloudProvider(config)
        future = asyncio.run_coroutine_threadsafe(
            provider.check(), task_mgr.loop
        )

        def done(fut):
            try:
                message = fut.result()
            except Exception:
                logger.debug("Could not read the plan", exc_info=True)
                return
            task_mgr.schedule_on_main_thread(
                self._plan_row.set_subtitle, message
            )

        future.add_done_callback(done)

    def _build_header(self) -> Adw.HeaderBar:
        header = Adw.HeaderBar()
        self._cancel_button = Gtk.Button(label=_("Cancel"))
        self._cancel_button.connect("clicked", lambda *_: self.close())
        header.pack_start(self._cancel_button)

        self._generate_button = Gtk.Button(label=_("Generate"))
        self._generate_button.add_css_class("suggested-action")
        self._generate_button.connect(
            "clicked", self._on_generate_button_clicked
        )
        header.pack_end(self._generate_button)
        return header

    def _build_page(self) -> Gtk.Widget:
        """The dialog body, laid out like the other settings dialogs.

        An Adw.PreferencesPage rather than a hand-rolled Gtk.Box: it
        brings the same 24px margins, clamping and row spacing the step
        settings dialog has, so this dialog does not look like it
        belongs to a different application.
        """
        page = Adw.PreferencesPage()

        preview_group = Adw.PreferencesGroup(
            title=_("Preview"),
            description=_(
                "The part that will be converted, then the depth map "
                "it produces."
            ),
        )
        self._preview = Gtk.Picture()
        self._preview.set_can_shrink(True)
        self._preview.set_content_fit(Gtk.ContentFit.CONTAIN)
        self._preview.set_size_request(-1, 220)
        # The spinner takes over the preview area while the request is
        # in flight, and the depth map replaces the source image once
        # it arrives.
        self._spinner = Gtk.Spinner()
        self._spinner.set_size_request(36, 36)
        self._spinner.set_visible(False)
        overlay = Gtk.Overlay()
        overlay.set_child(self._preview)
        overlay.add_overlay(self._spinner)
        frame = Gtk.Frame()
        frame.set_child(overlay)
        frame.add_css_class("card")
        preview_group.add(frame)
        page.add(preview_group)

        group = Adw.PreferencesGroup(
            title=_("Depth"),
            description=_(
                "How the height map is derived. Changes apply immediately."
            ),
        )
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
        page.add(group)

        detail = Adw.PreferencesGroup(
            title=_("Detail"),
            description=_(
                "Pixels the model works at. Higher keeps finer surface "
                "detail and costs more time."
            ),
        )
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
            digits=0,
        )
        detail.add(self._res_row)
        page.add(detail)

        plan = Adw.PreferencesGroup(
            title=_("Plan"),
            description=_(
                "The free plan includes a few conversions a day. A "
                "licence raises the limit; the server checks it and "
                "applies the new limit to your API key."
            ),
        )
        self._plan_row = Adw.ActionRow(
            title=_("Free plan"),
            subtitle=_("Set up automatically on first use"),
        )
        # A flat button rather than a text link: inside a row suffix a
        # wrapped label breaks mid-word ("Man-age"). The child label is
        # told not to wrap for the same reason.
        manage = Gtk.Button(
            valign=Gtk.Align.CENTER,
            has_frame=False,
        )
        manage.set_child(
            Gtk.Label(
                label=_("Manage"),
                wrap=False,
                ellipsize=Pango.EllipsizeMode.END,
            )
        )
        manage.add_css_class("flat")
        manage.connect("clicked", self._on_manage_clicked)
        self._plan_row.add_suffix(manage)
        plan.add(self._plan_row)
        page.add(plan)

        self._status = Gtk.Label(wrap=True, xalign=0.0, visible=False)
        self._status.add_css_class("caption")
        status_group = Adw.PreferencesGroup()
        status_group.add(self._status)
        page.add(status_group)

        return page

    def _on_manage_clicked(self, _button) -> None:
        """Opens the AI settings page from the plan row."""
        window = self.get_transient_for()
        presenter = getattr(window, "open_app_settings", None)
        if presenter is None:
            logger.warning("No window can open the application settings")
            return
        presenter("ai")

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

    def _on_generate_button_clicked(self, _button) -> None:
        """Generates, or — once a result is previewed — inserts it."""
        if self._result is not None:
            self._insert_result()
            return
        self._start()

    def _start(self):
        if self._running or self._source_png is None:
            return

        settings = self._current_settings()
        save_settings(settings)
        self._params = {
            "process_res": settings.process_res,
            "enhance": settings.enhance,
            "invert": settings.invert,
            "clip_limit": settings.clip_limit,
        }
        self._running = True
        self._set_busy(True)
        self._show_status(_("Preparing…"))

        future = asyncio.run_coroutine_threadsafe(
            self._generate(self._source_png, self._params), task_mgr.loop
        )
        future.add_done_callback(self._on_done)

    async def _generate(self, png: bytes, params: dict):
        """Converts, obtaining a free API key first if there is none."""
        config = ensure_provider_config()
        provider = RayforgeCloudProvider(config)
        settings = provider.settings_for(params)
        if not settings.api_key:
            issued = await provider.client(settings).request_key(
                label=_("AI Depth")
            )
            settings.api_key = str(issued["api_key"])
            config.api_key = settings.api_key
            get_context().ai_config_mgr.save()
            task_mgr.schedule_on_main_thread(
                self._show_status, _("Generating depth map…")
            )
        return await provider.generate(png, params=params)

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
        """Previews the depth map, and offers it for insertion.

        The document is not touched yet: the preview is the point. The
        header button becomes the insert action, so adding the part
        stays one click away once the result looks right.
        """
        self._running = False
        self._set_busy(False)
        self._result = result

        texture = self._texture_from(result.png)
        if texture is not None:
            self._preview.set_paintable(texture)
        self._generate_button.set_label(_("Add to Document"))
        self._generate_button.set_sensitive(True)
        self._cancel_button.set_label(_("Close"))
        self._show_status(_("Check the preview, then add it to the document."))

    def _insert_result(self):
        """Adds the previewed depth map to the document, and closes."""
        if self._result is None:
            return
        result = self._result
        try:
            insert_depth_part(self._editor, result.png, self._workpiece)
        except Exception as error:
            logger.exception("Could not insert the depth part")
            self._show_error(_("Could not add the result: %s") % error)
            return

        track_depth_generated(
            enhanced=bool(self._params.get("enhance")), model=result.model
        )
        self._editor.notification_requested.send(
            self,
            message=_("Added %s") % (self._workpiece.name + " (depth)"),
        )
        self.close()

    def _on_error(self, message: str):
        self._running = False
        self._set_busy(False)
        self._show_error(message)

    def _show_status(self, message: str) -> None:
        """Shows a neutral status line, clearing any previous error."""
        self._status.remove_css_class("error")
        self._status.set_text(message)
        self._status.set_visible(True)

    def _show_error(self, message: str):
        self._status.set_text(message)
        self._status.add_css_class("error")
        self._status.set_visible(True)

    def _set_busy(self, busy: bool):
        """Runs the spinner inside the preview area while converting."""
        if busy:
            self._spinner.start()
        else:
            self._spinner.stop()
        self._spinner.set_visible(busy)
        self._preview.set_visible(not busy)
        self._generate_button.set_sensitive(not busy)

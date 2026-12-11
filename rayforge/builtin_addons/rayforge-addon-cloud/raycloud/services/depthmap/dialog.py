"""The Generate Depth Map dialog.

Shows the part being converted on the left and the conversion settings
on the right, laid out like the camera image settings dialog. A
dedicated Preview button runs the conversion so the depth map can be
judged in place; the header's accept button adds the result to the
document as a new part.
"""

from __future__ import annotations

import asyncio
import logging
from gettext import gettext as _

import pyvips
from gi.repository import Adw, Gdk, GLib, Gtk

from rayforge.shared.tasker import task_mgr
from rayforge.ui_gtk.shared.patched_dialog_window import PatchedDialogWindow
from rayforge.ui_gtk.shared.slider import create_slider_row
from rayforge.usage import get_usage_tracker

from ...provider import CloudProvider, CloudServiceError
from ...settings import load_settings, save_settings
from .parts import insert_depth_part
from .service import DepthMapService, DepthResponse
from .settings import (
    MAX_PROCESS_RES,
    MIN_PROCESS_RES,
    DepthMapSettings,
)
from .source_image import preview_texture_bytes, workpiece_to_png

logger = logging.getLogger(__name__)

DEFAULT_WIDTH = 1150
DEFAULT_HEIGHT = 750

SERVICE_NAME = "depthmap"


def _load_depth_settings() -> DepthMapSettings:
    """Reads the service's serialized settings from the addon store."""
    return DepthMapSettings.from_dict(
        load_settings().service_settings.get(SERVICE_NAME, {})
    )


def _save_depth_settings(settings: DepthMapSettings) -> None:
    """Stores the service's settings through the addon store."""
    cloud_settings = load_settings()
    cloud_settings.service_settings[SERVICE_NAME] = settings.to_dict()
    save_settings(cloud_settings)


DEPTH_VIEW_PATH = "/addons/raycloud/depth"
DEPTH_DONE_PATH = "/addons/raycloud/depth-generated"


def _track(path: str, title: str) -> None:
    try:
        get_usage_tracker().track_page_view(path, title)
    except Exception:
        # Analytics must never break a user action.
        logger.debug("Usage tracking failed for %s", path, exc_info=True)


def _track_depth_view() -> None:
    """Reported when the dialog opens."""
    _track(DEPTH_VIEW_PATH, _("Depth Map"))


def _track_depth_generated(*, enhanced: bool, model: str) -> None:
    """Reported after a successful conversion."""
    del model  # The server reports the model; a path would fragment it.
    suffix = "enhanced" if enhanced else "faithful"
    _track(
        f"{DEPTH_DONE_PATH}/{suffix}",
        _("Depth Map Generated"),
    )


class DepthMapDialog(PatchedDialogWindow):
    """Converts the selected part into a grayscale depth map."""

    def __init__(self, parent, editor, workpiece):
        super().__init__(
            transient_for=parent,
            skip_usage_tracking=True,
            default_width=DEFAULT_WIDTH,
            default_height=DEFAULT_HEIGHT,
        )
        self._editor = editor
        self._workpiece = workpiece
        self._settings = _load_depth_settings()
        self._source_png: bytes | None = None
        self._result: DepthResponse | None = None
        self._params: dict = {}
        self._running = False

        self.set_title(_("Generate Depth Map"))

        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.set_content(content)
        content.append(self._build_header())

        body = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=16)
        body.set_margin_start(32)
        body.set_margin_end(32)
        body.set_margin_top(12)
        body.set_margin_bottom(12)
        content.append(body)

        body.append(self._build_preview_pane())
        body.append(self._build_settings_pane())

        self._load_preview()
        self._refresh_status()
        _track_depth_view()

    def _build_header(self) -> Adw.HeaderBar:
        header = Adw.HeaderBar()
        self._cancel_button = Gtk.Button(label=_("Cancel"))
        self._cancel_button.connect("clicked", lambda *_: self.close())
        header.pack_start(self._cancel_button)

        # The header button accepts: it is what adds the previewed
        # result to the document and closes. Generating has its own
        # button next to the preview.
        self._add_button = Gtk.Button(label=_("Add to Document"))
        self._add_button.add_css_class("suggested-action")
        self._add_button.set_sensitive(False)
        self._add_button.connect("clicked", lambda *_: self._insert_result())
        header.pack_end(self._add_button)
        return header

    def _build_preview_pane(self) -> Gtk.Widget:
        """The image.

        The picture never collapses: the spinner is drawn over it while
        the request is in flight, so the layout keeps its height and
        the source stays visible under the spinner.
        """
        left_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        left_box.set_hexpand(True)
        left_box.set_vexpand(True)

        self._preview = Gtk.Picture()
        self._preview.set_can_shrink(True)
        self._preview.set_content_fit(Gtk.ContentFit.CONTAIN)
        self._preview.set_size_request(-1, 320)
        self._preview.set_hexpand(True)
        self._preview.set_vexpand(True)
        self._preview.set_halign(Gtk.Align.FILL)

        self._spinner = Gtk.Spinner()
        self._spinner.set_size_request(48, 48)
        self._spinner.set_visible(False)
        self._spinner.set_halign(Gtk.Align.CENTER)
        self._spinner.set_valign(Gtk.Align.CENTER)

        overlay = Gtk.Overlay()
        overlay.set_child(self._preview)
        overlay.add_overlay(self._spinner)
        overlay.set_hexpand(True)
        overlay.set_vexpand(True)

        frame = Gtk.Frame()
        frame.set_child(overlay)
        frame.add_css_class("card")
        left_box.append(frame)
        return left_box

    def _build_settings_pane(self) -> Gtk.Widget:
        """The conversion settings, as a scrolled column on the right."""
        right_scroll = Gtk.ScrolledWindow()
        right_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)

        settings_box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=12,
            width_request=500,
            hexpand=False,
        )
        settings_box.set_margin_start(12)
        settings_box.set_margin_top(4)
        settings_box.set_margin_bottom(12)
        right_scroll.set_child(settings_box)

        group = Adw.PreferencesGroup(
            title=_("Depth"),
            description=_(
                "How the height map is derived. Changes apply to the "
                "next preview."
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
        group.add(self._res_row)
        settings_box.append(group)

        action_group = Adw.PreferencesGroup(
            title=_("Preview and Status"),
            description=_(
                "Run the conversion and check the result before adding "
                "it to the document."
            ),
        )
        self._preview_row = Adw.ActionRow(
            title=_("Preview"),
            subtitle=_("Runs the conversion and shows the result here."),
        )
        self._preview_button = Gtk.Button(label=_("Preview"))
        self._preview_button.set_valign(Gtk.Align.CENTER)
        self._preview_button.connect("clicked", lambda *_: self._start())
        self._preview_row.add_suffix(self._preview_button)
        self._preview_row.set_activatable_widget(self._preview_button)
        action_group.add(self._preview_row)

        self._status_row = Adw.ActionRow(
            title=_("Status"),
            subtitle=_("Checking your plan…"),
        )
        action_group.add(self._status_row)
        settings_box.append(action_group)
        return right_scroll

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
            self._preview_button.set_sensitive(False)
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
        settings = _load_depth_settings()
        settings.enhance = self._enhance_row.get_active()
        settings.invert = self._invert_row.get_active()
        settings.clip_limit = float(self._clip_scale_adjustment.get_value())
        settings.process_res = int(self._res_adjustment.get_value())
        return settings

    def _start(self):
        """Runs the conversion, replacing the preview with the result."""
        if self._running or self._source_png is None:
            return

        settings = self._current_settings()
        _save_depth_settings(settings)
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
        cloud_settings = load_settings()
        provider = CloudProvider(cloud_settings)
        issued = await provider.ensure_ready(label=_("Depth Map"))
        if issued:
            save_settings(cloud_settings)
            task_mgr.schedule_on_main_thread(
                self._show_status, _("Generating depth map…")
            )
        service = DepthMapService(
            provider, DepthMapSettings.from_params(params)
        )
        return await service.generate(png)

    def _on_done(self, future):
        try:
            result = future.result()
        except CloudServiceError as error:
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
        """Shows the depth map, and arms the accept button."""
        self._running = False
        self._set_busy(False)
        self._result = result

        texture = self._texture_from(result.png)
        if texture is not None:
            self._preview.set_paintable(texture)
        self._add_button.set_sensitive(True)
        self._refresh_status()

    def _refresh_status(self) -> None:
        """Shows the plan and the depth service's remaining allowance.

        Without a key there is nothing to ask the server, so the row
        explains that a key is issued on first use instead. A part that
        failed to render keeps its error in the row.
        """
        if self._source_png is None:
            return
        cloud_settings = load_settings()
        if not cloud_settings.api_key:
            self._show_status(_("A key is issued automatically on first use."))
            return

        service = DepthMapService(CloudProvider(cloud_settings))
        future = asyncio.run_coroutine_threadsafe(
            service.quota(), task_mgr.loop
        )

        def done(fut):
            try:
                quota = fut.result()
            except CloudServiceError as error:
                task_mgr.schedule_on_main_thread(self._show_status, str(error))
                return
            except Exception:
                logger.debug("Could not read the usage", exc_info=True)
                return
            task_mgr.schedule_on_main_thread(self._show_usage, quota)

        future.add_done_callback(done)

    def _show_usage(self, quota) -> None:
        """Renders the remaining depth allowance for the status row."""
        requests = quota.resource("requests")
        if requests is None:
            self._show_status(_("Plan: %s") % quota.plan.capitalize())
            return
        self._show_status(
            _(
                "%(plan)s plan: %(left)d of %(total)d depth conversions "
                "left today."
            )
            % {
                "plan": quota.plan.capitalize(),
                "left": int(requests.remaining),
                "total": int(requests.limit),
            }
        )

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

        _track_depth_generated(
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
        """Shows a neutral status message in the status row."""
        self._status_row.remove_css_class("error")
        self._status_row.set_subtitle(message)

    def _show_error(self, message: str):
        self._status_row.set_subtitle(message)
        self._status_row.add_css_class("error")

    def _set_busy(self, busy: bool):
        """Spins the preview while converting, without collapsing it.

        The picture stays visible under the spinner; only the controls
        lock, so the layout keeps its height throughout.
        """
        if busy:
            self._spinner.start()
        else:
            self._spinner.stop()
        self._spinner.set_visible(busy)
        self._preview.set_opacity(0.4 if busy else 1.0)
        self._preview_button.set_sensitive(not busy)

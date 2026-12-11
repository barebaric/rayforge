"""The Ask Rayforge bottom-panel assistant.

The panel follows the console's footprint: a scrolling conversation,
a clear button in the console's toggle corner, and a single input line.
The conversation itself uses messenger-style bubbles.
"""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from concurrent.futures import CancelledError as FutureCancelledError
from concurrent.futures import Future
from datetime import datetime, timedelta
from gettext import gettext as _

from gi.repository import Adw, Gdk, GLib, Gtk, Pango

from rayforge.core.ai.provider import ChatMessage
from rayforge.shared.tasker import task_mgr
from rayforge.ui_gtk.icons import get_icon
from rayforge.ui_gtk.shared.gtk import apply_css
from rayforge.ui_gtk.shared.markdown import MarkdownView

from ...provider import CloudProvider, CloudServiceError
from ...quota import QuotaReport
from ...settings import load_settings, save_settings
from .context import collect_context
from .service import AssistantService

logger = logging.getLogger(__name__)

#: The server rejects conversations over 8,000 characters. Keep a
#: little room for the request's own formatting.
MAX_HISTORY_CHARS = 7_000
#: Show a sender avatar only after this gap, or when the sender changes.
AVATAR_GAP = timedelta(minutes=5)
#: Coalesce streaming Markdown re-renders to keep the UI responsive.
MARKDOWN_UPDATE_MS = 80
#: Give the footer a few frames to reach the scrollable height.
FOOTER_SCROLL_MS = 30
FOOTER_SCROLL_ATTEMPTS = 3
#: Inset the bubble on the side away from its avatar.
BUBBLE_SIDE_MARGIN = 50
_CITATION_RE = re.compile(
    r"\s*(?:\bsources?\s*)?\[\d+\](?:\s*\[\d+\])*",
    re.IGNORECASE,
)

css = """
.assistant-bubble {
    background-color: alpha(@window_fg_color, 0.06);
    border-radius: 10px;
    padding: 8px 10px;
}
.assistant-bubble-user {
    background-color: alpha(@accent_bg_color, 0.22);
    border-radius: 10px;
    padding: 8px 10px;
}

.assistant-input {
    background-color: transparent;
    border: none;
    padding: 4px;
    box-shadow: none;
}
.assistant-input:focus {
    outline: none;
    box-shadow: none;
}
.assistant-input-scrolled {
    background-color: alpha(@window_fg_color, 0.05);
    border-radius: 4px;
}
.assistant-preparing {
    font-style: italic;
}
"""

apply_css(css)


def _trim_history(
    messages: list[ChatMessage], limit: int = MAX_HISTORY_CHARS
) -> list[ChatMessage]:
    """Keeps the newest messages that fit the server's input cap."""
    kept: list[ChatMessage] = []
    total = 0
    for message in reversed(messages):
        size = len(message.content)
        if kept and total + size > limit:
            break
        kept.append(message)
        total += size
    return list(reversed(kept))


class AssistantPanel(Gtk.Box):
    """One Rayforge question-and-answer conversation."""

    def __init__(self):
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.set_hexpand(True)
        self.set_vexpand(True)
        self.set_halign(Gtk.Align.FILL)
        self.set_margin_start(0)
        self.set_margin_end(0)
        self.set_margin_top(9)
        self.set_margin_bottom(9)
        self._history: list[ChatMessage] = []
        self._busy = False
        self._request: Future | None = None
        self._provider: CloudProvider | None = None
        self._service: AssistantService | None = None
        self._request_key = ""
        self._async_task: (
            asyncio.Task[tuple[str, QuotaReport | None]] | None
        ) = None
        self._request_id = 0
        self._cancel_requested = False
        self._reasoning_label: Gtk.Label | None = None
        self._reasoning_expander: Gtk.Expander | None = None
        self._reasoning_auto_folded = False
        self._reasoning_text: list[str] = []
        self._answer_view: MarkdownView | None = None
        self._answer_bubble: Gtk.Box | None = None
        self._answer_body: Gtk.Box | None = None
        self._answer_text: list[str] = []
        self._markdown_scheduled = False
        self._placeholder_active = False
        self._last_bubble_at: datetime | None = None
        self._last_role = ""
        self._pending_user: ChatMessage | None = None
        self._sent_at = datetime.now()
        self._build()
        self._new_chat()
        self.connect("destroy", self._on_destroy)

    def _build(self) -> None:
        self._messages = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL, spacing=8
        )
        self._messages.set_hexpand(True)
        self._messages.set_margin_start(9)
        self._messages.set_margin_end(9)
        self._messages.set_margin_top(6)
        self._messages.set_margin_bottom(6)

        self._scrolled = Gtk.ScrolledWindow()
        self._scrolled.set_policy(
            Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC
        )
        self._scrolled.set_hexpand(True)
        self._scrolled.set_vexpand(True)
        self._scrolled.set_child(self._messages)
        self._auto_scroll = True
        self._scrolling_to_bottom = False
        self._scroll_scheduled = False
        self._footer_scroll_scheduled = False
        adjustment = self._scrolled.get_vadjustment()
        self._last_scroll_value = adjustment.get_value()
        self._last_scroll_upper = adjustment.get_upper()
        self._content_shrinking = False
        adjustment.connect("changed", self._on_adjustment_changed)
        adjustment.connect("value-changed", self._on_adjustment_value_changed)

        self._overlay = Gtk.Overlay()
        self._overlay.set_hexpand(True)
        self._overlay.set_child(self._scrolled)

        self._clear_button = Gtk.Button(child=get_icon("edit-clear-symbolic"))
        self._clear_button.set_tooltip_text(_("Clear chat"))
        self._clear_button.add_css_class("flat")
        self._clear_button.set_halign(Gtk.Align.END)
        self._clear_button.set_valign(Gtk.Align.START)
        self._clear_button.set_margin_top(9)
        self._clear_button.set_margin_end(9)
        self._clear_button.connect("clicked", lambda *_: self._new_chat())
        self._overlay.add_overlay(self._clear_button)
        self.append(self._overlay)

        self._entry = Gtk.Entry()
        self._entry.set_has_frame(False)
        self._entry.set_placeholder_text(_("Ask a question..."))
        self._entry.add_css_class("assistant-input")
        self._entry.set_hexpand(True)
        self._entry.connect("activate", lambda *_: self._on_send())

        self._send_area = Gtk.Button(child=get_icon("magic-symbolic"))
        self._send_area.set_tooltip_text(_("Ask"))
        self._send_area.set_valign(Gtk.Align.CENTER)
        self._send_area.set_margin_end(4)
        self._send_area.set_focus_on_click(False)
        self._send_area.add_css_class("flat")
        self._send_area.connect("clicked", self._on_send_or_stop)

        self._input_box = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL, spacing=0
        )
        self._input_box.set_hexpand(True)
        self._input_box.add_css_class("assistant-input-scrolled")
        self._input_box.append(self._entry)
        self._input_box.append(self._send_area)
        self.append(self._input_box)

        panel_keys = Gtk.EventControllerKey()
        panel_keys.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)
        panel_keys.connect("key-pressed", self._on_panel_key_pressed)
        self.add_controller(panel_keys)

    def _on_destroy(self, *_args) -> None:
        """Stops an in-flight request when the panel is destroyed."""
        self._cancel_requested = True
        try:
            if self._provider is not None:
                task_mgr.loop.call_soon_threadsafe(self._provider.abort_stream)
            if self._async_task is not None:
                task_mgr.loop.call_soon_threadsafe(self._async_task.cancel)
        except RuntimeError:
            pass
        if self._request is not None:
            self._request.cancel()
            self._request = None

    def focus_input(self) -> None:
        """Focuses the question entry when the panel is shown."""
        self._entry.grab_focus()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._clear_button.set_sensitive(not busy)
        self._send_area.set_child(
            get_icon("stop-symbolic" if busy else "magic-symbolic")
        )
        self._send_area.set_tooltip_text(_("Stop") if busy else _("Ask"))

    def _message_shell(self, role: str) -> Gtk.Box:
        """Adds a message row and returns its empty bubble."""
        now = datetime.now()
        show_avatar = (
            self._last_bubble_at is None
            or self._last_role != role
            or now - self._last_bubble_at >= AVATAR_GAP
        )
        self._last_bubble_at = now
        self._last_role = role

        row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        row.set_hexpand(True)
        row.set_halign(Gtk.Align.FILL)
        avatar_slot = Gtk.Box()
        avatar_slot.set_size_request(28, -1)
        avatar_slot.set_valign(Gtk.Align.START)
        avatar_slot.set_margin_top(5)
        if show_avatar:
            name = (
                "avatar-default-symbolic"
                if role == "user"
                else "org.rayforge.rayforge"
            )
            avatar = get_icon(name)
            avatar.set_pixel_size(22)
            avatar.set_valign(Gtk.Align.START)
            avatar_slot.append(avatar)

        bubble = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        if role == "user":
            bubble.add_css_class("assistant-bubble-user")
            bubble.set_halign(Gtk.Align.END)
            bubble.set_margin_start(BUBBLE_SIDE_MARGIN)
            spacer = Gtk.Box()
            spacer.set_hexpand(True)
            row.append(spacer)
            row.append(bubble)
            row.append(avatar_slot)
        else:
            bubble.add_css_class("assistant-bubble")
            bubble.set_hexpand(True)
            bubble.set_halign(Gtk.Align.FILL)
            bubble.set_margin_end(BUBBLE_SIDE_MARGIN)
            row.append(avatar_slot)
            row.append(bubble)
        self._messages.append(row)
        return bubble

    @staticmethod
    def _body(hexpand: bool) -> Gtk.Box:
        body = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        body.set_hexpand(hexpand)
        return body

    def _bubble(
        self, role: str, text: str = ""
    ) -> tuple[Gtk.Box, Gtk.Box, Gtk.Label]:
        """Adds one text message and returns its bubble, body and label."""
        bubble = self._message_shell(role)
        body = self._body(role != "user")
        label = Gtk.Label(label=text)
        label.set_wrap(True)
        label.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        label.set_selectable(True)
        label.set_xalign(0)
        label.set_hexpand(role != "user")
        label.set_max_width_chars(50 if role == "user" else -1)
        body.append(label)
        bubble.append(body)
        self._scroll_to_end()
        return bubble, body, label

    def _add_footer(
        self,
        bubble: Gtk.Box,
        body: Gtk.Box,
        sent_at: datetime,
        quota: QuotaReport | None = None,
    ) -> None:
        """Adds usage and time, or puts the time beside short text."""
        requests = quota.resource("requests") if quota else None
        if requests is None or not requests.limit:
            time_label = Gtk.Label(label=sent_at.strftime("%H:%M"))
            time_label.set_valign(Gtk.Align.END)
            time_label.add_css_class("dim-label")
            time_label.add_css_class("caption")
            body.append(time_label)
            self._reveal_footer()
            return

        footer = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        footer.set_hexpand(True)
        usage = Gtk.Label(
            label=_("Used %(used)s of %(total)s today")
            % {
                "used": int(requests.used),
                "total": int(requests.limit),
            }
        )
        usage.set_xalign(0)
        usage.set_hexpand(True)
        usage.add_css_class("dim-label")
        usage.add_css_class("caption")
        footer.append(usage)
        time_label = Gtk.Label(label=sent_at.strftime("%H:%M"))
        time_label.set_xalign(1)
        time_label.add_css_class("dim-label")
        time_label.add_css_class("caption")
        footer.append(time_label)
        bubble.append(footer)
        self._reveal_footer()

    def _reveal_footer(self, force: bool = False) -> None:
        """Follows the footer while its layout reaches the content height."""
        if force:
            self._auto_scroll = True
        if not self._auto_scroll or self._footer_scroll_scheduled:
            return
        self._footer_scroll_scheduled = True
        self._footer_scroll_attempts = 0
        GLib.timeout_add(FOOTER_SCROLL_MS, self._scroll_after_footer)

    def _scroll_after_footer(self) -> bool:
        self._footer_scroll_attempts += 1
        if not self._auto_scroll:
            self._footer_scroll_scheduled = False
            return GLib.SOURCE_REMOVE
        self._scroll_scheduled = False
        self._messages.queue_resize()
        self._scroll_to_bottom()
        if self._footer_scroll_attempts < FOOTER_SCROLL_ATTEMPTS:
            GLib.timeout_add(FOOTER_SCROLL_MS, self._scroll_after_footer)
        else:
            self._footer_scroll_scheduled = False
        return GLib.SOURCE_REMOVE

    def _is_at_bottom(self) -> bool:
        adjustment = self._scrolled.get_vadjustment()
        page_size = adjustment.get_page_size()
        if page_size == 0:
            return True
        max_value = adjustment.get_upper() - page_size
        threshold = min(page_size * 0.1, 50.0)
        return adjustment.get_value() >= max_value - threshold

    def _on_adjustment_value_changed(self, adjustment) -> None:
        """Tracks scrolling whether it comes from a wheel or scrollbar."""
        value = adjustment.get_value()
        if self._scrolling_to_bottom:
            self._last_scroll_value = value
            self._last_scroll_upper = adjustment.get_upper()
            return
        upper = adjustment.get_upper()
        shrank = self._content_shrinking or (
            upper < self._last_scroll_upper - 0.5
        )
        fits = upper <= adjustment.get_page_size() + 0.5
        if fits:
            self._auto_scroll = True
        elif shrank:
            if self._is_at_bottom():
                self._auto_scroll = True
        elif value < self._last_scroll_value - 0.5:
            self._auto_scroll = False
        elif self._is_at_bottom():
            self._auto_scroll = True
        self._last_scroll_upper = upper
        self._last_scroll_value = value
        self._content_shrinking = False

    def _on_adjustment_changed(self, adjustment) -> None:
        upper = adjustment.get_upper()
        if upper < self._last_scroll_upper - 0.5:
            self._content_shrinking = True
            GLib.idle_add(self._clear_content_shrinking)
        self._last_scroll_upper = upper
        if self._auto_scroll:
            self._scroll_to_bottom()

    def _clear_content_shrinking(self) -> bool:
        self._content_shrinking = False
        return GLib.SOURCE_REMOVE

    def _scroll_to_bottom(self) -> bool:
        self._scroll_scheduled = False
        if not self._auto_scroll:
            return GLib.SOURCE_REMOVE
        adjustment = self._scrolled.get_vadjustment()
        target = max(
            adjustment.get_lower(),
            adjustment.get_upper() - adjustment.get_page_size(),
        )
        if adjustment.get_value() >= target:
            return GLib.SOURCE_REMOVE
        self._scrolling_to_bottom = True
        try:
            adjustment.set_value(target)
        finally:
            self._scrolling_to_bottom = False
        self._last_scroll_value = adjustment.get_value()
        return GLib.SOURCE_REMOVE

    def _scroll_to_end(self) -> None:
        if self._auto_scroll and not self._scroll_scheduled:
            self._scroll_scheduled = True
            GLib.idle_add(self._scroll_to_bottom)

    def _scroll_to_bottom_and_follow(self) -> bool:
        self._auto_scroll = True
        return self._scroll_to_bottom()

    def _append_text(self, label: Gtk.Label, text: str) -> None:
        label.set_text(label.get_text() + text)
        self._scroll_to_end()

    def _on_send(self, *_args) -> None:
        if self._busy:
            return
        text = self._entry.get_text().strip()
        if not text:
            return
        if not load_settings().assistant_consent_date:
            self._ask_for_consent(text)
            return
        self._send_question(text)

    def _ask_for_consent(self, text: str) -> None:
        """Shows the first-use privacy notice before sending anything."""
        notice = Gtk.Label(
            label=_(
                "By using the assistant you agree to sending the "
                '<a href="https://rayforge.org/docs/troubleshooting/debug">'
                "debug information</a> to Rayforge Cloud, along with "
                "anything you include in the message to the assistant."
                "\n\nAssistant messages may be analyzed using AI to "
                "improve future releases of Rayforge."
            ),
            use_markup=True,
            wrap=True,
            max_width_chars=60,
            halign=Gtk.Align.START,
            margin_top=12,
        )
        dialog = Adw.AlertDialog()
        dialog.set_heading(_("Before You Use the Assistant"))
        dialog.set_extra_child(notice)
        dialog.add_response("cancel", _("Cancel"))
        dialog.add_response("agree", _("Agree"))
        dialog.set_response_appearance(
            "agree", Adw.ResponseAppearance.SUGGESTED
        )
        dialog.set_default_response("agree")
        dialog.set_close_response("cancel")

        def on_response(dialog, response_id):
            if response_id == "agree":
                settings = load_settings()
                settings.assistant_consent_date = datetime.now().isoformat()
                save_settings(settings)
                self._send_question(text)
            dialog.close()

        dialog.connect("response", on_response)
        root = self.get_root()
        dialog.present(root if isinstance(root, Gtk.Window) else None)

    def _send_question(self, text: str) -> None:
        self._entry.set_text("")
        self._entry.grab_focus()
        message = ChatMessage(role="user", content=text)
        self._history.append(message)
        self._pending_user = message
        self._sent_at = datetime.now()
        self._auto_scroll = True
        bubble, body, _label = self._bubble("user", text)
        self._add_footer(bubble, body, self._sent_at)
        self._reasoning_label = None
        self._reasoning_expander = None
        self._reasoning_auto_folded = False
        self._reasoning_text = []
        self._answer_view = None
        self._answer_bubble = None
        self._answer_body = None
        self._answer_text = []
        self._markdown_scheduled = False
        self._placeholder_active = True
        self._ensure_answer_bubble()
        if self._answer_view is not None:
            self._answer_view.add_css_class("assistant-preparing")
            self._answer_view.set_text(_("Preparing response..."))
        self._cancel_requested = False
        self._request_id += 1
        request_id = self._request_id
        self._request_key = uuid.uuid4().hex
        self._set_busy(True)

        history = _trim_history(self._history)
        self._request = asyncio.run_coroutine_threadsafe(
            self._run_request(history, request_id, self._request_key),
            task_mgr.loop,
        )
        self._request.add_done_callback(
            lambda future, rid=request_id: self._on_done(rid, future)
        )

    async def _run_request(
        self, history: list[ChatMessage], request_id: int, request_key: str
    ) -> tuple[str, QuotaReport | None]:
        """Runs one request as a cancellable asyncio task."""
        task = asyncio.current_task()
        if isinstance(task, asyncio.Task):
            self._async_task = task
        try:
            return await self._ask(history, request_id, request_key)
        finally:
            self._async_task = None

    async def _ask(
        self, history: list[ChatMessage], request_id: int, request_key: str
    ) -> tuple[str, QuotaReport | None]:
        """Asks the assistant, obtaining a free key first if needed."""
        cloud_settings = load_settings()
        provider = CloudProvider(cloud_settings)
        self._provider = provider
        issued = await provider.ensure_ready(label=_("Rayforge Assistant"))
        if issued:
            save_settings(cloud_settings)
        service = AssistantService(provider)
        self._service = service
        context = await asyncio.to_thread(collect_context)

        parts: list[str] = []
        messages = [
            {"role": message.role, "content": message.content}
            for message in history
        ]
        async for event in service.stream(
            messages, context=context, request_id=request_key
        ):
            name = event.get("event")
            data = event.get("data") or {}
            if name == "reasoning":
                text = str(data.get("text") or "")
                if text:
                    task_mgr.schedule_on_main_thread(
                        self._append_stream_text,
                        request_id,
                        "reasoning",
                        text,
                    )
            elif name == "delta":
                text = str(data.get("text") or "")
                if text:
                    parts.append(text)
                    task_mgr.schedule_on_main_thread(
                        self._append_stream_text,
                        request_id,
                        "delta",
                        text,
                    )

        try:
            quota = await service.quota()
        except CloudServiceError:
            quota = None
        return "".join(parts), quota

    def _on_send_or_stop(self, _button) -> None:
        if self._busy:
            self._cancel_request()
        else:
            self._on_send()

    def _cancel_request(self) -> None:
        """Stops the running request and returns the entry to Ask."""
        if not self._busy:
            return
        self._cancel_requested = True
        self._request_id += 1
        if (
            self._pending_user is not None
            and self._history
            and self._history[-1] is self._pending_user
        ):
            self._history.pop()
        self._pending_user = None
        if self._service is not None and self._request_key:
            task_mgr.loop.call_soon_threadsafe(
                self._cancel_remote, self._service, self._request_key
            )
        if self._provider is not None:
            task_mgr.loop.call_soon_threadsafe(self._provider.abort_stream)
        if self._async_task is not None:
            task_mgr.loop.call_soon_threadsafe(self._async_task.cancel)
        if self._request is not None:
            self._request.cancel()
            self._request = None
        self._set_busy(False)
        self._entry.grab_focus()
        self._fold_reasoning_once()
        if self._answer_view is not None:
            if self._placeholder_active and not self._answer_text:
                self._answer_text = [_("Cancelled.")]
            else:
                self._answer_text.append("\n\n" + _("Cancelled."))
            self._placeholder_active = False
            self._flush_answer()
            if (
                self._answer_bubble is not None
                and self._answer_body is not None
            ):
                self._add_footer(
                    self._answer_bubble, self._answer_body, datetime.now()
                )

    @staticmethod
    def _cancel_remote(service: AssistantService, request_key: str) -> None:
        asyncio.ensure_future(service.cancel(request_key))

    def _on_panel_key_pressed(
        self, _controller, keyval, _keycode, _state
    ) -> bool:
        if keyval == Gdk.KEY_Escape and self._busy:
            self._cancel_request()
            return True
        return False

    def _append_stream_text(
        self, request_id: int, kind: str, text: str
    ) -> None:
        if request_id != self._request_id:
            return
        if kind == "reasoning":
            self._append_reasoning(text)
        else:
            self._append_answer(text)

    def _ensure_answer_bubble(self) -> None:
        if self._answer_bubble is not None:
            return
        bubble = self._message_shell("assistant")
        body = self._body(True)
        self._answer_view = MarkdownView(selectable=True)
        self._answer_view.set_hexpand(True)
        body.append(self._answer_view)
        bubble.append(body)
        self._answer_bubble = bubble
        self._answer_body = body

    def _append_reasoning(self, text: str) -> None:
        self._ensure_answer_bubble()
        self._clear_placeholder()
        if self._reasoning_expander is None:
            self._reasoning_expander = Gtk.Expander(label=_("Thinking"))
            title = self._reasoning_expander.get_label_widget()
            if isinstance(title, Gtk.Label):
                title.add_css_class("dim-label")
            self._reasoning_expander.set_expanded(True)
            self._reasoning_label = Gtk.Label()
            self._reasoning_label.set_wrap(True)
            self._reasoning_label.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
            self._reasoning_label.set_selectable(True)
            self._reasoning_label.set_xalign(0)
            self._reasoning_label.set_hexpand(True)
            self._reasoning_label.set_max_width_chars(-1)
            self._reasoning_label.add_css_class("dim-label")
            self._reasoning_expander.set_child(self._reasoning_label)
            if self._answer_bubble is not None:
                self._answer_bubble.prepend(self._reasoning_expander)
        if self._reasoning_label is not None:
            self._reasoning_text.append(text)
            self._reasoning_label.set_text(
                _CITATION_RE.sub("", "".join(self._reasoning_text))
            )
            self._scroll_to_end()

    def _fold_reasoning_once(self) -> None:
        if self._reasoning_expander is None or self._reasoning_auto_folded:
            return
        self._reasoning_auto_folded = True
        self._reasoning_expander.set_expanded(False)

    def _append_answer(self, text: str) -> None:
        self._ensure_answer_bubble()
        self._clear_placeholder()
        self._fold_reasoning_once()
        self._answer_text.append(text)
        if not self._markdown_scheduled:
            self._markdown_scheduled = True
            GLib.timeout_add(MARKDOWN_UPDATE_MS, self._flush_answer)

    def _clear_placeholder(self) -> None:
        if self._placeholder_active:
            self._placeholder_active = False
            if self._answer_view is not None:
                self._answer_view.remove_css_class("assistant-preparing")
                self._answer_view.set_text("")

    def _flush_answer(self) -> bool:
        self._markdown_scheduled = False
        if self._answer_view is not None:
            self._answer_view.set_text("".join(self._answer_text))
            self._scroll_to_end()
        return GLib.SOURCE_REMOVE

    def _on_done(self, request_id: int, future: Future) -> None:
        if (
            request_id != self._request_id
            or future.cancelled()
            or self._cancel_requested
        ):
            return
        try:
            result = future.result()
        except FutureCancelledError:
            return
        except CloudServiceError as error:
            task_mgr.schedule_on_main_thread(self._on_error, str(error))
            return
        except Exception as error:
            logger.exception("The Rayforge assistant failed")
            task_mgr.schedule_on_main_thread(
                self._on_error, _("The answer failed: %s") % error
            )
            return
        task_mgr.schedule_on_main_thread(self._on_answer, result)

    def _on_answer(self, result) -> None:
        answer, quota = result
        follow = self._auto_scroll
        self._request = None
        self._pending_user = None
        self._set_busy(False)
        self._entry.grab_focus()
        if self._answer_view is None:
            self._ensure_answer_bubble()
        if answer:
            self._history.append(ChatMessage(role="assistant", content=answer))
        self._fold_reasoning_once()
        if not answer:
            answer = _("The answer was empty.")
        self._placeholder_active = False
        if self._answer_view is not None:
            self._answer_view.remove_css_class("assistant-preparing")
        self._answer_text = [answer]
        self._auto_scroll = follow
        self._flush_answer()
        if self._answer_bubble is not None and self._answer_body is not None:
            self._add_footer(
                self._answer_bubble,
                self._answer_body,
                self._sent_at,
                quota,
            )
        self._reveal_footer(force=follow)
        self._scroll_to_end()

    def _on_error(self, message: str) -> None:
        follow = self._auto_scroll
        self._request = None
        self._pending_user = None
        self._set_busy(False)
        self._entry.grab_focus()
        self._fold_reasoning_once()
        if (
            self._answer_bubble is not None
            and not "".join(self._answer_text).strip()
        ):
            row = self._answer_bubble.get_parent()
            if row is not None:
                self._messages.remove(row)
            self._answer_bubble = None
            self._answer_body = None
            self._answer_view = None
            self._reasoning_expander = None
            self._reasoning_label = None
            self._reasoning_text = []
        bubble, body, label = self._bubble(
            "assistant", _("Error: %s") % message
        )
        label.add_css_class("error")
        self._add_footer(bubble, body, datetime.now())
        self._reveal_footer(force=follow)
        self._scroll_to_end()

    def _new_chat(self) -> None:
        if self._busy:
            return
        while child := self._messages.get_first_child():
            child.unparent()
        self._history = []
        self._reasoning_label = None
        self._reasoning_expander = None
        self._reasoning_auto_folded = False
        self._reasoning_text = []
        self._answer_view = None
        self._answer_bubble = None
        self._answer_body = None
        self._answer_text = []
        self._markdown_scheduled = False
        self._placeholder_active = False
        self._pending_user = None
        bubble, body, _label = self._bubble(
            "assistant",
            _(
                "Hi, I'm Rayforge Assistant. Ask me about Rayforge "
                "features, settings, or workflows."
            ),
        )
        self._add_footer(bubble, body, datetime.now())
        self._auto_scroll = True
        GLib.idle_add(self._scroll_to_bottom_and_follow)
        self._entry.grab_focus()

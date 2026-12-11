"""The Ask Rayforge bottom-panel assistant.

The panel follows the console's footprint: a scrolling conversation,
a clear button in the console's toggle corner, and a single input line.
The conversation itself uses bubbles, not a monospace transcript.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta
from gettext import gettext as _

from gi.repository import Gdk, GLib, Gtk

from rayforge.core.ai.provider import ChatMessage
from rayforge.shared.tasker import task_mgr
from rayforge.ui_gtk.icons import get_icon, get_icon_pixbuf
from rayforge.ui_gtk.shared.gtk import apply_css

from ...provider import CloudProvider, CloudServiceError
from ...settings import load_settings, save_settings
from .service import AssistantService

logger = logging.getLogger(__name__)

#: The server rejects conversations over 8,000 characters. Keep a
#: little room for the request's own formatting.
MAX_HISTORY_CHARS = 7_000
#: Show a sender avatar only after this gap, or when the sender changes.
AVATAR_GAP = timedelta(minutes=5)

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
.assistant-bubble-reasoning {
    background-color: alpha(@window_fg_color, 0.03);
    border-radius: 10px;
    padding: 6px 9px;
}
.assistant-input {
    font-family: Monospace;
    font-size: 10pt;
    background-color: transparent;
    border: none;
    padding: 4px;
    padding-right: 34px;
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
.assistant-send {
    color: @accent_color;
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
        self._reasoning_label: Gtk.Label | None = None
        self._answer_label: Gtk.Label | None = None
        self._answer_bubble: Gtk.Box | None = None
        self._last_bubble_at: datetime | None = None
        self._last_role = ""
        self._sent_at = datetime.now()
        self._build()
        self._new_chat()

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

        self._input_scrolled = Gtk.ScrolledWindow()
        self._input_scrolled.set_policy(
            Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC
        )
        self._input_scrolled.set_hexpand(True)
        self._input_scrolled.set_min_content_height(24)
        self._input_scrolled.set_max_content_height(72)
        self._input_scrolled.set_propagate_natural_height(True)

        self._input_view = Gtk.TextView()
        self._input_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self._input_view.add_css_class("assistant-input")
        self._input_view.set_hexpand(True)
        key_controller = Gtk.EventControllerKey()
        key_controller.connect("key-pressed", self._on_input_key_pressed)
        self._input_view.add_controller(key_controller)
        self._input_scrolled.set_child(self._input_view)

        pixbuf = get_icon_pixbuf("magic-symbolic", 16)
        if pixbuf is not None:
            magic = Gtk.Image.new_from_pixbuf(pixbuf)
        else:
            magic = get_icon("magic-symbolic")
            magic.set_pixel_size(16)
        self._send_area = Gtk.Button(child=magic)
        self._send_area.set_tooltip_text(_("Ask"))
        self._send_area.set_halign(Gtk.Align.END)
        self._send_area.set_valign(Gtk.Align.CENTER)
        self._send_area.set_margin_end(4)
        self._send_area.set_size_request(24, 24)
        self._send_area.set_has_frame(False)
        self._send_area.add_css_class("flat")
        self._send_area.add_css_class("assistant-send")
        self._send_area.connect("clicked", lambda *_: self._on_send())

        self._input_box = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL, spacing=0
        )
        self._input_box.set_hexpand(True)
        self._input_box.add_css_class("assistant-input-scrolled")
        self._input_box.append(self._input_scrolled)
        self._input_box.append(self._send_area)
        self.append(self._input_box)

    def focus_input(self) -> None:
        """Focuses the question entry when the panel is shown."""
        self._input_view.grab_focus()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._input_view.set_sensitive(not busy)
        self._send_area.set_sensitive(not busy)
        self._clear_button.set_sensitive(not busy)

    def _bubble(
        self, role: str, text: str = "", sent_at: datetime | None = None
    ) -> tuple[Gtk.Box, Gtk.Label]:
        """Adds one message row and returns its bubble and text label."""
        now = datetime.now()
        show_avatar = (
            self._last_bubble_at is None
            or self._last_role != role
            or now - self._last_bubble_at >= AVATAR_GAP
        )
        self._last_bubble_at = now
        self._last_role = role

        row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        row.set_halign(Gtk.Align.START)
        avatar_slot = Gtk.Box()
        avatar_slot.set_size_request(28, -1)
        avatar_slot.set_valign(Gtk.Align.START)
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
        row.append(avatar_slot)

        bubble = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        if role == "user":
            bubble.add_css_class("assistant-bubble-user")
        elif role == "reasoning":
            bubble.add_css_class("assistant-bubble-reasoning")
        else:
            bubble.add_css_class("assistant-bubble")

        label = Gtk.Label(label=text)
        label.set_wrap(True)
        label.set_selectable(True)
        label.set_xalign(0)
        label.set_max_width_chars(32)
        if role == "reasoning":
            label.add_css_class("dim-label")
        bubble.append(label)
        if sent_at is not None:
            self._add_time(bubble, sent_at)
        row.append(bubble)
        self._messages.append(row)
        self._scroll_to_end()
        return bubble, label

    @staticmethod
    def _add_time(bubble: Gtk.Box, sent_at: datetime) -> None:
        label = Gtk.Label(label=sent_at.strftime("%H:%M"))
        label.set_halign(Gtk.Align.END)
        label.add_css_class("dim-label")
        label.add_css_class("caption")
        bubble.append(label)

    def _scroll_to_end(self) -> None:
        def scroll() -> bool:
            adjustment = self._scrolled.get_vadjustment()
            adjustment.set_value(adjustment.get_upper())
            return GLib.SOURCE_REMOVE

        GLib.idle_add(scroll)

    def _append_text(self, label: Gtk.Label, text: str) -> None:
        current = label.get_text()
        label.set_text(current + text)
        self._scroll_to_end()

    def _on_send(self, *_args) -> None:
        if self._busy:
            return
        buffer = self._input_view.get_buffer()
        text = buffer.get_text(
            buffer.get_start_iter(), buffer.get_end_iter(), False
        ).strip()
        if not text:
            return

        buffer.set_text("")
        self._history.append(ChatMessage(role="user", content=text))
        self._sent_at = datetime.now()
        self._bubble("user", text, sent_at=self._sent_at)
        self._reasoning_label = None
        self._answer_label = None
        self._answer_bubble = None
        self._set_busy(True)

        history = _trim_history(self._history)
        future = asyncio.run_coroutine_threadsafe(
            self._ask(history), task_mgr.loop
        )
        future.add_done_callback(self._on_done)

    async def _ask(self, history):
        """Asks the assistant, obtaining a free key first if needed."""
        cloud_settings = load_settings()
        provider = CloudProvider(cloud_settings)
        issued = await provider.ensure_ready(label=_("Rayforge Assistant"))
        if issued:
            save_settings(cloud_settings)
        service = AssistantService(provider)

        parts: list[str] = []
        sources: list[dict] = []
        meta: dict = {}
        messages = [
            {"role": message.role, "content": message.content}
            for message in history
        ]
        async for event in service.stream(messages):
            name = event.get("event")
            data = event.get("data") or {}
            if name == "sources":
                sources = list(data.get("sources") or [])
                meta["source_commit"] = data.get("source_commit") or ""
            elif name == "reasoning":
                text = str(data.get("text") or "")
                if text:
                    task_mgr.schedule_on_main_thread(
                        self._append_reasoning, text
                    )
            elif name == "delta":
                text = str(data.get("text") or "")
                if text:
                    parts.append(text)
                    task_mgr.schedule_on_main_thread(self._append_answer, text)
            elif name == "done":
                meta.update(data)

        try:
            quota = await service.quota()
        except CloudServiceError:
            quota = None
        return "".join(parts), sources, meta, quota

    def _on_input_key_pressed(
        self, _controller, keyval, _keycode, state
    ) -> bool:
        if keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter) and not (
            state & Gdk.ModifierType.SHIFT_MASK
        ):
            self._on_send()
            return True
        return False

    def _append_reasoning(self, text: str) -> None:
        if self._reasoning_label is None:
            self._reasoning_bubble, self._reasoning_label = self._bubble(
                "reasoning", _("Reasoning") + "\n"
            )
        self._append_text(self._reasoning_label, text)

    def _append_answer(self, text: str) -> None:
        if self._answer_label is None:
            self._answer_bubble, self._answer_label = self._bubble("assistant")
        self._append_text(self._answer_label, text)

    def _on_done(self, future) -> None:
        try:
            result = future.result()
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
        answer, sources, meta, quota = result
        self._set_busy(False)
        if self._answer_label is None:
            self._answer_bubble, self._answer_label = self._bubble("assistant")
        if not self._answer_label.get_text():
            self._answer_label.set_text(answer or _("The answer was empty."))
        if answer:
            self._history.append(ChatMessage(role="assistant", content=answer))
        self._render_sources(sources)
        self._append_footer(meta, quota)
        if self._answer_bubble is not None:
            self._add_time(self._answer_bubble, self._sent_at)
        self._scroll_to_end()

    def _render_sources(self, sources) -> None:
        if not sources or self._answer_bubble is None:
            return
        heading = Gtk.Label(label=_("Sources"))
        heading.set_xalign(0)
        heading.add_css_class("caption-heading")
        self._answer_bubble.append(heading)
        for source in sources:
            if not isinstance(source, dict):
                continue
            path = str(source.get("path") or "")
            start = source.get("start_line") or 0
            end = source.get("end_line") or 0
            if not path:
                continue
            link = Gtk.LinkButton.new_with_label(
                str(source.get("url") or ""),
                f"{path}:{start}-{end}",
            )
            link.set_halign(Gtk.Align.START)
            link.add_css_class("caption")
            self._answer_bubble.append(link)

    def _append_footer(self, meta, quota) -> None:
        model = str(meta.get("model") or "")
        commit = str(meta.get("source_commit") or "")
        parts = []
        if model:
            parts.append(model)
        if commit:
            parts.append(commit[:7])
        requests = quota.resource("requests") if quota else None
        if requests is not None and requests.limit:
            parts.append(
                _("Used %(used)s of %(total)s today")
                % {
                    "used": int(requests.used),
                    "total": int(requests.limit),
                }
            )
        if parts and self._answer_bubble is not None:
            label = Gtk.Label(label=" · ".join(parts))
            label.set_xalign(0)
            label.add_css_class("dim-label")
            label.add_css_class("caption")
            self._answer_bubble.append(label)

    def _on_error(self, message: str) -> None:
        self._set_busy(False)
        _bubble, label = self._bubble(
            "assistant", _("Error: %s") % message, sent_at=datetime.now()
        )
        label.add_css_class("error")
        self._scroll_to_end()

    def _new_chat(self) -> None:
        if self._busy:
            return
        while child := self._messages.get_first_child():
            child.unparent()
        self._history = []
        self._reasoning_label = None
        self._answer_label = None
        self._answer_bubble = None
        self._bubble(
            "assistant",
            _(
                "Hi, I'm Rayforge Assistant. Ask me about Rayforge "
                "features, settings, or source code."
            ),
            sent_at=datetime.now(),
        )
        self._input_view.grab_focus()

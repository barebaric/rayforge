"""Tests for the assistant dialog helpers."""

from __future__ import annotations

from raycloud.services.assistant.panel import _trim_history

from rayforge.core.ai.provider import ChatMessage


def test_history_is_trimmed_to_the_newest_fitting_messages():
    messages = [
        ChatMessage(role="user", content="a" * 40),
        ChatMessage(role="assistant", content="b" * 40),
        ChatMessage(role="user", content="c" * 40),
    ]

    trimmed = _trim_history(messages, limit=100)

    assert [message.content[0] for message in trimmed] == ["b", "c"]


def test_citation_markers_are_removed_from_reasoning():
    from raycloud.services.assistant.panel import _CITATION_RE

    assert _CITATION_RE.sub("", "I saw Source [4] and [2][3].") == (
        "I saw and."
    )

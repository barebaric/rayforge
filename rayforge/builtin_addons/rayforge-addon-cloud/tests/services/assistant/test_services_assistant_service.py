"""Tests for the assistant service."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from raycloud.provider import CloudProvider, CloudServiceError
from raycloud.services.assistant.service import (
    CHAT_ENDPOINT,
    REQUEST_TIMEOUT_SECONDS,
    AssistantService,
)
from raycloud.settings import Settings


class _FakeProvider(CloudProvider):
    def __init__(
        self,
        *,
        response: dict | None = None,
        events: list[dict] | None = None,
    ):
        super().__init__(Settings(api_key="k"))
        self._response = response or {}
        self._events = events or []
        self.captured: dict = {}

    async def post_json(
        self, path, payload, *, timeout=30, authenticated=True
    ):
        self.captured["path"] = path
        self.captured["payload"] = payload
        self.captured["timeout"] = timeout
        return self._response

    async def post_stream(
        self, path, payload, *, timeout=30
    ) -> AsyncIterator[dict]:
        self.captured["path"] = path
        self.captured["payload"] = payload
        self.captured["timeout"] = timeout
        for event in self._events:
            yield event


@pytest.mark.asyncio
async def test_chat_posts_the_conversation_and_parses_citations():
    provider = _FakeProvider(
        response={
            "answer": "Use the Machines page.",
            "sources": [
                {
                    "index": 1,
                    "path": "website/docs/machines.md",
                    "start_line": 10,
                    "end_line": 20,
                    "kind": "docs",
                    "url": "https://example.test/machines.md#L10-L20",
                }
            ],
            "model": "qwen",
            "usage": {"total_tokens": 7},
            "source_commit": "abc123",
            "mode": "deep",
        }
    )
    service = AssistantService(provider)

    result = await service.chat(
        [{"role": "user", "content": "How do I add a machine?"}],
        mode="deep",
    )

    assert result.answer == "Use the Machines page."
    assert result.sources[0].path == "website/docs/machines.md"
    assert result.sources[0].start_line == 10
    assert result.model == "qwen"
    assert result.source_commit == "abc123"
    assert provider.captured["path"] == CHAT_ENDPOINT
    assert provider.captured["payload"]["mode"] == "deep"
    assert provider.captured["timeout"] == REQUEST_TIMEOUT_SECONDS


@pytest.mark.asyncio
async def test_stream_forwards_events_and_raises_server_errors():
    provider = _FakeProvider(
        events=[
            {"event": "sources", "data": {"sources": []}},
            {"event": "reasoning", "data": {"text": "Thinking "}},
            {"event": "delta", "data": {"text": "Hello "}},
            {"event": "delta", "data": {"text": "world"}},
            {"event": "done", "data": {"mode": "fast"}},
        ]
    )
    service = AssistantService(provider)

    events = [
        event
        async for event in service.stream(
            [{"role": "user", "content": "Hi"}],
            context="Rayforge version: 1.2.3",
        )
    ]

    assert [event["event"] for event in events] == [
        "sources",
        "reasoning",
        "delta",
        "delta",
        "done",
    ]
    assert provider.captured["payload"]["stream"] is True
    assert provider.captured["payload"]["context"] == "Rayforge version: 1.2.3"


@pytest.mark.asyncio
async def test_stream_turns_an_error_event_into_an_exception():
    provider = _FakeProvider(
        events=[
            {
                "event": "error",
                "data": {"message": "The assistant is unavailable."},
            }
        ]
    )
    service = AssistantService(provider)

    with pytest.raises(CloudServiceError, match="unavailable"):
        async for _event in service.stream(
            [{"role": "user", "content": "Hi"}]
        ):
            pass


def test_service_name_matches_the_server_capability():
    assert AssistantService.name == "assistant"

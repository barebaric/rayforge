"""The Ask Rayforge assistant service.

The server performs retrieval and grounding; this service builds the
chat request and interprets the answer, citations, and streamed events.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from dataclasses import dataclass
from gettext import gettext as _
from typing import Any

from ...provider import CloudServiceError
from ..base import CloudService

CHAT_ENDPOINT = "/assistant/v1"
CANCEL_ENDPOINT = "/assistant/v1/cancel"

#: The server bounds its own answer; this is the outer client timeout.
REQUEST_TIMEOUT_SECONDS = 600


@dataclass
class ChatSource:
    index: int
    path: str
    start_line: int
    end_line: int
    kind: str
    url: str


@dataclass
class ChatResult:
    answer: str
    sources: list[ChatSource]
    model: str
    usage: dict[str, Any]
    source_commit: str
    mode: str


class AssistantService(CloudService):
    """Answers Rayforge questions from the indexed source checkout."""

    #: The server capability id; the folder is named assistant.
    name = "assistant"

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        mode: str = "fast",
        max_sources: int = 20,
        context: str = "",
        request_id: str = "",
    ) -> ChatResult:
        """Asks a question and returns the answer with its citations."""
        data = await self.provider.post_json(
            CHAT_ENDPOINT,
            {
                "messages": messages,
                "mode": mode,
                "max_sources": max_sources,
                "context": context,
                "request_id": request_id,
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        if not isinstance(data, dict):
            raise CloudServiceError(
                _("The assistant returned an unexpected response.")
            )
        return _chat_result(data)

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        mode: str = "fast",
        max_sources: int = 20,
        context: str = "",
        request_id: str = "",
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Streams the server's sources, delta, and done events."""
        async for event in self.provider.post_stream(
            CHAT_ENDPOINT,
            {
                "messages": messages,
                "mode": mode,
                "max_sources": max_sources,
                "context": context,
                "request_id": request_id,
                "stream": True,
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        ):
            if event["event"] == "error":
                data = event.get("data") or {}
                raise CloudServiceError(
                    str(data.get("message") or _("The assistant failed."))
                )
            yield event

    async def cancel(self, request_id: str) -> bool:
        """Asks the server to stop an in-flight streaming answer."""
        if not request_id:
            return False
        data = await self.provider.post_json(
            CANCEL_ENDPOINT,
            {"request_id": request_id},
            timeout=10,
        )
        return bool(isinstance(data, dict) and data.get("cancelled"))


def _chat_result(data: dict[str, Any]) -> ChatResult:
    """Builds a :class:`ChatResult` from the service response."""
    sources: list[ChatSource] = []
    for raw in data.get("sources") or []:
        if not isinstance(raw, dict):
            continue
        sources.append(
            ChatSource(
                index=int(raw.get("index") or 0),
                path=str(raw.get("path") or ""),
                start_line=int(raw.get("start_line") or 0),
                end_line=int(raw.get("end_line") or 0),
                kind=str(raw.get("kind") or ""),
                url=str(raw.get("url") or ""),
            )
        )
    return ChatResult(
        answer=str(data.get("answer") or ""),
        sources=sources,
        model=str(data.get("model") or ""),
        usage=dict(data.get("usage") or {}),
        source_commit=str(data.get("source_commit") or ""),
        mode=str(data.get("mode") or "fast"),
    )

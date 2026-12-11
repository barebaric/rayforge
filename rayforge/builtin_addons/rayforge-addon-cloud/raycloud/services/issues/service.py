"""The Rayforge issue reporting service."""

from __future__ import annotations

from dataclasses import dataclass
from gettext import gettext as _

from ...provider import CloudServiceError
from ..base import CloudService

ISSUE_ENDPOINT = "/issues/v1"
REQUEST_TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class IssueResult:
    """The GitHub issue created by the server."""

    number: int
    url: str


class IssueService(CloudService):
    """Opens a GitHub issue with version and debug dump."""

    name = "issues"

    async def report(
        self,
        description: str,
        version: str,
        debug_dump: str,
        contact: str = "",
        notes: str = "",
        title: str = "",
        debug_dump_zip: str = "",
    ) -> IssueResult:
        """Sends one report and returns the created issue."""
        data = await self.provider.post_json(
            ISSUE_ENDPOINT,
            {
                "title": title,
                "description": description,
                "version": version,
                "debug_dump": debug_dump,
                "debug_dump_zip": debug_dump_zip,
                "contact": contact,
                "notes": notes,
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        if not isinstance(data, dict):
            raise CloudServiceError(
                _("The server returned an unexpected issue response.")
            )
        return IssueResult(
            number=int(data.get("id") or 0),
            url=str(data.get("url") or ""),
        )

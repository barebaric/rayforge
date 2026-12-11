"""Base class shared by Rayforge Cloud services.

A service is the non-protocol part of a capability: it builds its own
request and interprets the response. The provider owns transport and
authentication; services never open a session themselves.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..quota import QuotaReport, QuotaResource

if TYPE_CHECKING:
    from ..provider import CloudProvider


class CloudService:
    """A capability hosted by Rayforge Cloud."""

    name = ""

    def __init__(self, provider: CloudProvider):
        self._provider = provider

    @property
    def provider(self) -> CloudProvider:
        """The shared cloud provider used by this service."""
        return self._provider

    async def ensure_ready(self, label: str = "") -> bool:
        """Makes the account usable for this service."""
        return await self._provider.ensure_ready(label)

    async def quota(self) -> QuotaReport:
        """Returns this service's structured quota report."""
        data = await self._provider.account()
        key = data.get("key") or {}
        tier = (data.get("tier") or {}).get("name") or ""
        services = data.get("services") or {}
        service = services.get(self.name) or {}
        resources = {
            name: QuotaResource.from_dict(value)
            for name, value in service.items()
            if isinstance(value, dict)
        }
        return QuotaReport(
            plan=str(tier or key.get("plan", "unknown")),
            resources=resources,
        )

"""Generic quota models shared by Rayforge Cloud services.

The server reports quota as a structured resource map per service. A
service consumes these values through :class:`CloudService`; no service
needs its own quota model.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QuotaResource:
    """One quota resource reported by the server."""

    service: str
    resource: str
    used: float
    limit: float
    resets_at: str
    retry_after: int

    @classmethod
    def from_dict(cls, data: dict) -> QuotaResource:
        return cls(
            service=str(data.get("service") or ""),
            resource=str(data.get("resource") or ""),
            used=float(data.get("used", 0.0)),
            limit=float(data.get("limit", 0.0)),
            resets_at=str(data.get("resets_at") or ""),
            retry_after=int(data.get("retry_after", 0)),
        )

    @property
    def remaining(self) -> float:
        return max(self.limit - self.used, 0.0)


@dataclass(frozen=True)
class QuotaReport:
    """The quota resources a service reported for the current account."""

    plan: str
    resources: dict[str, QuotaResource]

    def resource(self, name: str) -> QuotaResource | None:
        return self.resources.get(name)

"""The depth map service.

The service owns the depth-specific form and response parsing; the
provider owns transport and authentication.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...provider import CloudProvider, CloudResponse
from ..base import CloudService
from .settings import DepthMapSettings

#: A warm conversion takes about a second, but a cold start loads a
#: 1.4 GB model, and the card is shared with other work: a single forward
#: pass has been measured at 85 s under contention. The server's own
#: queue waits longer than this, so this is the outer bound.
REQUEST_TIMEOUT_SECONDS = 600

#: Capabilities are versioned independently on the server; see its
#: README. Bump only when this addon is ready for a new version.
DEPTH_ENDPOINT = "/depth/v1"


@dataclass
class DepthResponse:
    png: bytes
    width: int
    height: int
    model: str
    process_res: int
    seconds: float


@dataclass
class DepthUsage:
    """The depth service's view of the account's daily allowances."""

    plan: str
    requests_used: int
    requests_limit: int
    megapixels_used: float
    megapixels_limit: float
    resets_at: str = ""


class DepthMapService(CloudService):
    """Runs one depth map conversion."""

    name = "depthmap"

    def __init__(
        self,
        provider: CloudProvider,
        settings: DepthMapSettings | None = None,
    ):
        super().__init__(provider)
        self._settings = settings or DepthMapSettings()

    async def generate(self, image: bytes) -> DepthResponse:
        """Turns an image into its grayscale depth map."""
        response = await self.provider.post_multipart(
            DEPTH_ENDPOINT,
            fields={
                "process_res": self._settings.process_res,
                "enhance": str(self._settings.enhance).lower(),
                "invert": str(self._settings.invert).lower(),
                "clip_limit": self._settings.clip_limit,
            },
            files={"image": ("input.png", image, "image/png")},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        return DepthResponse(
            png=response.content,
            width=_int_header(response, "X-Depth-Width"),
            height=_int_header(response, "X-Depth-Height"),
            model=response.headers.get("X-Depth-Model", ""),
            process_res=_int_header(response, "X-Depth-Process-Res"),
            seconds=_float_header(response, "X-Depth-Seconds"),
        )

    async def usage(self) -> DepthUsage:
        """Returns the plan and the depth-specific daily allowance."""
        data = await self.provider.account()
        key = data.get("key") or {}
        tier = (data.get("tier") or {}).get("name") or ""
        services = data.get("services") or {}
        depth = services.get("depth") or {}
        if depth:
            requests = depth.get("requests") or {}
            megapixels = depth.get("megapixels") or {}
            return DepthUsage(
                plan=str(tier or key.get("plan", "unknown")),
                requests_used=int(requests.get("used", 0)),
                requests_limit=int(requests.get("limit", 0)),
                megapixels_used=float(megapixels.get("used", 0.0)),
                megapixels_limit=float(megapixels.get("limit", 0.0)),
                resets_at=str(requests.get("resets_at") or ""),
            )

        limits = data.get("limits") or {}
        today = data.get("today") or {}
        return DepthUsage(
            plan=str(tier or key.get("plan", "unknown")),
            requests_used=int(today.get("requests", 0)),
            requests_limit=int(limits.get("daily_requests", 0)),
            megapixels_used=float(today.get("megapixels", 0.0)),
            megapixels_limit=float(limits.get("daily_megapixels", 0.0)),
        )


def _int_header(response: CloudResponse, name: str) -> int:
    try:
        return int(response.headers.get(name, 0))
    except (TypeError, ValueError):
        return 0


def _float_header(response: CloudResponse, name: str) -> float:
    try:
        return float(response.headers.get(name, 0))
    except (TypeError, ValueError):
        return 0.0

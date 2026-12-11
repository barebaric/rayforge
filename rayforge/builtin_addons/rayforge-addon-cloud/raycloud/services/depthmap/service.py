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
DEPTH_ENDPOINT = "/depthmap/v1"


@dataclass
class DepthResponse:
    png: bytes
    width: int
    height: int
    model: str
    process_res: int
    seconds: float


class DepthMapService(CloudService):
    """Runs one depth map conversion."""

    #: The server capability id; the folder is named depthmap.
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

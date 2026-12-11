"""The depth map service entry point.

The service owns the depth-specific client and conversion defaults; the
generic cloud provider only routes an image to it.
"""

from __future__ import annotations

from ...settings import Settings
from .client import DepthClient, DepthResponse
from .settings import DepthMapSettings


class DepthMapService:
    """Runs one depth map conversion."""

    def __init__(
        self,
        settings: Settings,
        depth_settings: DepthMapSettings | None = None,
    ):
        self._client = DepthClient(
            settings, depth_settings or DepthMapSettings()
        )

    async def generate(self, image: bytes) -> DepthResponse:
        """Turns an image into its grayscale depth map."""
        return await self._client.generate(image)

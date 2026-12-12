"""Canvas operations for the ``canvas`` v1 API."""

from __future__ import annotations

import base64
import logging
from typing import Any

from ...document.v1.helpers import DocumentView

logger = logging.getLogger(__name__)

SETTLE_TIMEOUT = 60.0


class CanvasOperations:
    """Handlers for rendering the visible canvas."""

    async def preview(self, context, _args: dict[str, Any]) -> Any:
        view = DocumentView(context)
        snapshot = context.require("snapshot")
        settled = False
        try:
            await view.editor.wait_until_settled(SETTLE_TIMEOUT)
            settled = True
        except TimeoutError:
            logger.warning("The document did not settle before the preview")
        png = await view.on_main(snapshot)
        return {
            "png_base64": base64.b64encode(png).decode("ascii"),
            "settled": settled,
        }

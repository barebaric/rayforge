"""Canvas operations for the ``canvas`` v1 API."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import cast

from rayforge.core.api import ApiContext

from ...document.v1.helpers import DocumentView
from .results import PreviewResult

logger = logging.getLogger(__name__)

SETTLE_TIMEOUT = 60.0


class CanvasOperations:
    """Handlers for rendering the visible canvas."""

    async def preview(
        self, context: ApiContext, _params: object
    ) -> PreviewResult:
        view = DocumentView(context)
        snapshot = cast(Callable[[], bytes], context.require("snapshot"))
        settled = False
        try:
            await view.editor.wait_until_settled(SETTLE_TIMEOUT)
            settled = True
        except TimeoutError:
            logger.warning("The document did not settle before the preview")
        png = await view.on_main(snapshot)
        return PreviewResult(png=png, settled=settled)

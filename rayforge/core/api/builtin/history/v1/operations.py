"""History operations for the ``history`` v1 API."""

from __future__ import annotations

from rayforge.core.api import ApiContext

from ...document.v1.helpers import DocumentView
from .results import HistoryResult


class HistoryOperations:
    """Handlers for the document undo history."""

    async def undo(
        self, context: ApiContext, _params: object
    ) -> HistoryResult:
        view = DocumentView(context)
        return await view.on_main(self._step, view, "undo")

    async def redo(
        self, context: ApiContext, _params: object
    ) -> HistoryResult:
        view = DocumentView(context)
        return await view.on_main(self._step, view, "redo")

    def _step(self, view: DocumentView, direction: str) -> HistoryResult:
        history = view.history
        can = history.can_undo() if direction == "undo" else history.can_redo()
        if not can:
            return HistoryResult(done=False)
        getattr(history, direction)()
        return HistoryResult(done=True)

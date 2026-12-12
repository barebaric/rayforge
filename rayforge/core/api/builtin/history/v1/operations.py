"""History operations for the ``history`` v1 API."""

from __future__ import annotations

from typing import Any

from ...document.v1.helpers import DocumentView


class HistoryOperations:
    """Handlers for the document undo history."""

    async def undo(self, context, _args: dict[str, Any]) -> Any:
        view = DocumentView(context)
        return await view.on_main(self._step, view, "undo")

    async def redo(self, context, _args: dict[str, Any]) -> Any:
        view = DocumentView(context)
        return await view.on_main(self._step, view, "redo")

    def _step(self, view: DocumentView, direction: str) -> dict[str, Any]:
        history = view.history
        can = history.can_undo() if direction == "undo" else history.can_redo()
        if not can:
            return {"done": False}
        getattr(history, direction)()
        return {"done": True}

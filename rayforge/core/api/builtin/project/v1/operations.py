"""Project operations for the ``project`` v1 API."""

from __future__ import annotations

from pathlib import Path

from rayforge.core.api import ApiContext

from ...document.v1.helpers import DocumentView
from .params import SaveProjectParams
from .results import SaveResult


class ProjectOperations:
    """Handlers for the project file."""

    async def save(
        self, context: ApiContext, params: SaveProjectParams
    ) -> SaveResult:
        view = DocumentView(context)
        path = Path(params.path).expanduser().resolve()
        if path.suffix != ".ryp":
            path = path.with_name(path.name + ".ryp")
        saved = await view.on_main(view.editor.file.save_project_to_path, path)
        if not saved:
            raise ValueError(f"Could not save the project to {path}")
        return SaveResult(path=path)

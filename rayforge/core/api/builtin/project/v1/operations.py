"""Project operations for the ``project`` v1 API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ...document.v1.helpers import DocumentView


class ProjectOperations:
    """Handlers for the project file."""

    async def save(self, context, args: dict[str, Any]) -> Any:
        view = DocumentView(context)
        path = Path(args["path"]).expanduser().resolve()
        if path.suffix != ".ryp":
            path = path.with_suffix(".ryp")
        saved = await view.on_main(view.editor.file.save_project_to_path, path)
        if not saved:
            raise ValueError(f"Could not save the project to {path}")
        return {"path": str(path)}

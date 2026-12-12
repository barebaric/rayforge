"""Document-level operations for the ``document`` v1 API."""

from __future__ import annotations

import mimetypes
from typing import Any

from .helpers import DocumentView


class DocumentOperations:
    """Handlers for reading and editing the open document."""

    async def get(self, context, _args: dict[str, Any]) -> Any:
        view = DocumentView(context)
        return await view.on_main(view.snapshot)

    async def import_file(self, context, args: dict[str, Any]) -> Any:
        view = DocumentView(context)
        path = view.import_path(args["path"])
        mode = args.get("mode", "auto")
        workflow_uid = args.get("workflow_uid")
        if workflow_uid is not None:
            await view.on_main(view.find_workflow, workflow_uid)
        spec = view.import_spec(mode, workflow_uid)

        mime_type, _ = mimetypes.guess_type(path)
        mime_type = view.editor.file.resolve_import_mime_type(path, mime_type)
        result = await view.editor.file._load_file_async(path, mime_type, spec)
        if (
            result is None
            or result.payload is None
            or not result.payload.items
        ):
            raise ValueError(f"The importer produced no items for {path.name}")

        def finalize() -> list[str]:
            before = {item.uid for item in view.doc.content_items}
            view.editor.file._finalize_import_on_main_thread(
                result.payload, path, None, spec
            )
            return [
                item.uid
                for item in view.doc.content_items
                if item.uid not in before
            ]

        uids = await view.on_main(finalize)
        if uids and any(
            args.get(key) is not None for key in ("x", "y", "width", "height")
        ):
            await view.on_main(
                self._transform_items,
                view,
                {
                    "uids": uids,
                    **{
                        key: args[key]
                        for key in ("x", "y", "width", "height")
                        if args.get(key) is not None
                    },
                },
            )

        def items_info() -> list[dict[str, Any]]:
            return [view.item_info(view.find(uid)) for uid in uids]

        return await view.on_main(items_info)

    async def transform_items(self, context, args: dict[str, Any]) -> Any:
        view = DocumentView(context)
        return await view.on_main(self._transform_items, view, args)

    def _transform_items(
        self, view: DocumentView, args: dict[str, Any]
    ) -> Any:
        items = view.find_many(args.get("uids"))
        x = args.get("x")
        y = args.get("y")
        width = args.get("width")
        height = args.get("height")
        angle = args.get("angle")
        if all(value is None for value in (x, y, width, height, angle)):
            raise ValueError(
                "Nothing to change; give a position, size or angle"
            )
        for name, value in (("width", width), ("height", height)):
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be greater than zero")

        transform = view.editor.transform
        if width is not None or height is not None:
            transform.set_size_group(
                items,
                width,
                height,
                fixed_ratio=bool(args.get("keep_ratio", True)),
            )
        if angle is not None:
            transform.set_angle_group(items, float(angle))
        if x is not None or y is not None:
            current_x, current_y = transform.get_position_group(items) or (
                0.0,
                0.0,
            )
            transform.set_position_group(
                items,
                current_x if x is None else float(x),
                current_y if y is None else float(y),
            )
        return [view.item_info(item) for item in items]

    async def delete_items(self, context, args: dict[str, Any]) -> Any:
        view = DocumentView(context)
        return await view.on_main(self._delete_items, view, args.get("uids"))

    def _delete_items(self, view: DocumentView, uids: Any) -> dict[str, Any]:
        items = view.find_many(uids)
        view.editor.edit.remove_items(items)
        return {"deleted": [item.uid for item in items]}

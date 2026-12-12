"""Document-level operations for the ``document`` v1 API."""

from __future__ import annotations

import mimetypes

from rayforge.core.api import ApiContext
from rayforge.core.item import DocItem

from .helpers import DocumentView
from .params import (
    DeleteItemsParams,
    ImportFileParams,
    TransformItemsParams,
)
from .results import DeletedItems, DocumentSnapshot, ItemInfo


class DocumentOperations:
    """Handlers for reading and editing the open document."""

    async def get(
        self, context: ApiContext, _params: object
    ) -> DocumentSnapshot:
        view = DocumentView(context)
        return await view.on_main(view.snapshot)

    async def import_file(
        self, context: ApiContext, params: ImportFileParams
    ) -> tuple[ItemInfo, ...]:
        view = DocumentView(context)
        path = view.import_path(params.path)
        if params.workflow_uid is not None:
            await view.on_main(view.find_workflow, params.workflow_uid)
        spec = view.import_spec(params.mode, params.workflow_uid)

        mime_type, _ = mimetypes.guess_type(path)
        mime_type = view.editor.file.resolve_import_mime_type(path, mime_type)
        payload = await view.editor.file.load_import_payload(
            path, mime_type, spec
        )

        def finalize() -> list[str]:
            before = {item.uid for item in view.doc.content_items}
            view.editor.file.finalize_import(payload, path, None, spec)
            return [
                item.uid
                for item in view.doc.content_items
                if item.uid not in before
            ]

        uids = await view.on_main(finalize)
        if uids and any(
            value is not None
            for value in (
                params.x,
                params.y,
                params.width,
                params.height,
            )
        ):
            await view.on_main(
                self._transform_items,
                view,
                TransformItemsParams(
                    uids=tuple(uids),
                    x=params.x,
                    y=params.y,
                    width=params.width,
                    height=params.height,
                ),
            )

        def items_info() -> tuple[ItemInfo, ...]:
            return tuple(view.item_info(view.find(uid)) for uid in uids)

        return await view.on_main(items_info)

    async def transform_items(
        self, context: ApiContext, params: TransformItemsParams
    ) -> tuple[ItemInfo, ...]:
        view = DocumentView(context)
        return await view.on_main(self._transform_items, view, params)

    def _transform_items(
        self, view: DocumentView, params: TransformItemsParams
    ) -> tuple[ItemInfo, ...]:
        items: list[DocItem] = view.find_many(params.uids)
        transform = view.editor.transform
        if params.width is not None or params.height is not None:
            transform.set_size_group(
                items,
                params.width,
                params.height,
                fixed_ratio=params.keep_ratio,
            )
        if params.angle is not None:
            transform.set_angle_group(items, params.angle)
        if params.x is not None or params.y is not None:
            current_x, current_y = transform.get_position_group(items) or (
                0.0,
                0.0,
            )
            transform.set_position_group(
                items,
                current_x if params.x is None else params.x,
                current_y if params.y is None else params.y,
            )
        return tuple(view.item_info(item) for item in items)

    async def delete_items(
        self, context: ApiContext, params: DeleteItemsParams
    ) -> DeletedItems:
        view = DocumentView(context)
        return await view.on_main(self._delete_items, view, params)

    def _delete_items(
        self, view: DocumentView, params: DeleteItemsParams
    ) -> DeletedItems:
        items: list[DocItem] = view.find_many(params.uids)
        view.editor.edit.remove_items(items)
        return DeletedItems(deleted=tuple(item.uid for item in items))

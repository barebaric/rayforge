"""The ``document`` API, version 1."""

from rayforge.core.api import Api, ApiOperation

from ...context import BASE_CONTEXT
from .operations import DocumentOperations
from .params import (
    DeleteItemsParams,
    ImportFileParams,
    TransformItemsParams,
)
from .results import DeletedItems, DocumentSnapshot, ItemInfo

_OPERATIONS = DocumentOperations()

API = Api(
    name="document",
    version=1,
    title="Document",
    description=(
        "Read and edit the open document: machine and work area, "
        "setups, parts and groups, and imported files."
    ),
    operations={
        "get": ApiOperation(
            name="get",
            title="Get document",
            description=(
                "Read the open document: machine and work area, "
                "setups, parts and groups with position and size, "
                "workflows and their steps with settings."
            ),
            handler=_OPERATIONS.get,
            result_type=DocumentSnapshot,
            read_only=True,
            idempotent=True,
            required_context=BASE_CONTEXT,
        ),
        "import_file": ApiOperation(
            name="import_file",
            title="Import a file",
            description=(
                "Import an SVG, DXF, PDF, PNG, JPG or other supported "
                "file as parts in the document. Optionally place the "
                "imported group at a machine position or give it a "
                "size in millimeters."
            ),
            handler=_OPERATIONS.import_file,
            params_type=ImportFileParams,
            result_type=tuple[ItemInfo, ...],
            idempotent=False,
            required_context=BASE_CONTEXT,
        ),
        "transform_items": ApiOperation(
            name="transform_items",
            title="Transform parts",
            description=(
                "Move, resize or rotate parts or groups. Positions and "
                "sizes are machine coordinates in mm; with several "
                "items the bounding box of the whole selection is "
                "transformed."
            ),
            handler=_OPERATIONS.transform_items,
            params_type=TransformItemsParams,
            result_type=tuple[ItemInfo, ...],
            idempotent=False,
            required_context=BASE_CONTEXT,
        ),
        "delete_items": ApiOperation(
            name="delete_items",
            title="Delete parts",
            description=(
                "Delete parts or groups from the document. Steps that "
                "target them lose the target."
            ),
            handler=_OPERATIONS.delete_items,
            params_type=DeleteItemsParams,
            result_type=DeletedItems,
            destructive=True,
            idempotent=False,
            required_context=BASE_CONTEXT,
        ),
    },
)

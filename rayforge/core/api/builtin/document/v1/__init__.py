"""The ``document`` API, version 1."""

from rayforge.core.api import Api, ApiOperation

from .helpers import BASE_CONTEXT, EMPTY_SCHEMA, UIDS_SCHEMA
from .operations import DocumentOperations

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
            input_schema=EMPTY_SCHEMA,
            handler=_OPERATIONS.get,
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
            input_schema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path of the file to import",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["auto", "vector", "trace"],
                        "description": (
                            "auto lets the importer decide; vector "
                            "parses paths; trace converts a bitmap"
                        ),
                    },
                    "workflow_uid": {
                        "type": "string",
                        "description": (
                            "Add the imported parts to this workflow "
                            "instead of the first one (vector mode)"
                        ),
                    },
                    "x": {
                        "type": "number",
                        "description": (
                            "Machine x of the imported group's "
                            "bounding-box origin corner, in mm"
                        ),
                    },
                    "y": {
                        "type": "number",
                        "description": (
                            "Machine y of the imported group's "
                            "bounding-box origin corner, in mm"
                        ),
                    },
                    "width": {
                        "type": "number",
                        "description": "Target width in mm",
                    },
                    "height": {
                        "type": "number",
                        "description": "Target height in mm",
                    },
                },
                "required": ["path"],
            },
            handler=_OPERATIONS.import_file,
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
            input_schema={
                "type": "object",
                "properties": {
                    "uids": UIDS_SCHEMA,
                    "x": {
                        "type": "number",
                        "description": (
                            "Machine x of the bounding-box origin "
                            "corner, in mm"
                        ),
                    },
                    "y": {
                        "type": "number",
                        "description": (
                            "Machine y of the bounding-box origin "
                            "corner, in mm"
                        ),
                    },
                    "width": {
                        "type": "number",
                        "description": "Target width in mm",
                    },
                    "height": {
                        "type": "number",
                        "description": "Target height in mm",
                    },
                    "angle": {
                        "type": "number",
                        "description": "Rotation in degrees",
                    },
                    "keep_ratio": {
                        "type": "boolean",
                        "description": (
                            "Keep the aspect ratio when only one of "
                            "width or height is given (default true)"
                        ),
                    },
                },
                "required": ["uids"],
            },
            handler=_OPERATIONS.transform_items,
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
            input_schema={
                "type": "object",
                "properties": {"uids": UIDS_SCHEMA},
                "required": ["uids"],
            },
            handler=_OPERATIONS.delete_items,
            destructive=True,
            idempotent=False,
            required_context=BASE_CONTEXT,
        ),
    },
)

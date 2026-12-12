"""The ``canvas`` API, version 1."""

from rayforge.core.api import Api, ApiOperation

from ...document.v1.helpers import BASE_CONTEXT, EMPTY_SCHEMA
from .operations import CanvasOperations

_OPERATIONS = CanvasOperations()

API = Api(
    name="canvas",
    version=1,
    title="Canvas",
    description="Render the visible document canvas.",
    operations={
        "preview": ApiOperation(
            name="preview",
            title="Preview the canvas",
            description=(
                "Render the visible canvas to a PNG and return it as "
                "base64, so the result can be checked visually."
            ),
            input_schema=EMPTY_SCHEMA,
            handler=_OPERATIONS.preview,
            read_only=True,
            idempotent=True,
            required_context=BASE_CONTEXT | {"snapshot"},
        ),
    },
)

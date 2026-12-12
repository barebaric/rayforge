"""The ``canvas`` API, version 1."""

from rayforge.core.api import Api, ApiOperation

from ...context import BASE_CONTEXT
from .operations import CanvasOperations
from .results import PreviewResult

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
                "Render the visible canvas to a PNG so the result can "
                "be checked visually."
            ),
            handler=_OPERATIONS.preview,
            result_type=PreviewResult,
            read_only=True,
            idempotent=True,
            required_context=BASE_CONTEXT | {"snapshot"},
        ),
    },
)

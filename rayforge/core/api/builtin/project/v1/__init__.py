"""The ``project`` API, version 1."""

from rayforge.core.api import Api, ApiOperation

from ...document.v1.helpers import BASE_CONTEXT
from .operations import ProjectOperations

_OPERATIONS = ProjectOperations()

API = Api(
    name="project",
    version=1,
    title="Project",
    description="Save the document as a Rayforge project file.",
    operations={
        "save": ApiOperation(
            name="save",
            title="Save the project",
            description=(
                "Save the document as a .ryp project file. The path is "
                "created if needed; a missing suffix becomes .ryp."
            ),
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            handler=_OPERATIONS.save,
            idempotent=True,
            required_context=BASE_CONTEXT,
        ),
    },
)

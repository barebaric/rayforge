"""The ``project`` API, version 1."""

from rayforge.core.api import Api, ApiOperation

from ...context import BASE_CONTEXT
from .operations import ProjectOperations
from .params import SaveProjectParams
from .results import SaveResult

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
            handler=_OPERATIONS.save,
            params_type=SaveProjectParams,
            result_type=SaveResult,
            idempotent=True,
            required_context=BASE_CONTEXT,
        ),
    },
)

"""The versioned APIs that ship with Rayforge."""

from rayforge.core.api import ApiRegistry

from .canvas.v1 import API as CANVAS_V1
from .document.v1 import API as DOCUMENT_V1
from .history.v1 import API as HISTORY_V1
from .project.v1 import API as PROJECT_V1
from .recipe.v1 import API as RECIPE_V1
from .step.v1 import API as STEP_V1
from .workflow.v1 import API as WORKFLOW_V1

BUILTIN_APIS = (
    CANVAS_V1,
    DOCUMENT_V1,
    HISTORY_V1,
    PROJECT_V1,
    RECIPE_V1,
    STEP_V1,
    WORKFLOW_V1,
)


def register_builtin_apis(registry: ApiRegistry) -> None:
    """Registers every built-in API version with ``registry``.

    Existing versions are left alone so repeated startup, as in tests
    that rebuild the application context, does not fail. Built-ins are
    registered before addons load, so an addon cannot claim a built-in
    version first.
    """
    for api in BUILTIN_APIS:
        if registry.get(api.name, api.version) is not None:
            continue
        registry.register(api)

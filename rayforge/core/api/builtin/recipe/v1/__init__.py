"""The ``recipe`` API, version 1."""

from rayforge.core.api import Api, ApiOperation

from ...context import BASE_CONTEXT
from ...step.v1.results import StepInfo
from .operations import RecipeOperations
from .params import ApplyRecipeParams
from .results import RecipeInfo

_OPERATIONS = RecipeOperations()

API = Api(
    name="recipe",
    version=1,
    title="Recipes",
    description=("List the saved material recipes and apply one to a step."),
    operations={
        "list": ApiOperation(
            name="list",
            title="List recipes",
            description=(
                "List the saved material recipes with their settings "
                "and the step types they apply to."
            ),
            handler=_OPERATIONS.list,
            result_type=tuple[RecipeInfo, ...],
            read_only=True,
            idempotent=True,
            required_context=BASE_CONTEXT,
        ),
        "apply": ApiOperation(
            name="apply",
            title="Apply a recipe",
            description=(
                "Apply a recipe's settings to a step as one undoable change."
            ),
            handler=_OPERATIONS.apply,
            params_type=ApplyRecipeParams,
            result_type=StepInfo,
            idempotent=False,
            required_context=BASE_CONTEXT,
        ),
    },
)

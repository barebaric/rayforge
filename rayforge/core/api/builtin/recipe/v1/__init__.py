"""The ``recipe`` API, version 1."""

from rayforge.core.api import Api, ApiOperation

from ...document.v1.helpers import BASE_CONTEXT, EMPTY_SCHEMA
from .operations import RecipeOperations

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
            input_schema=EMPTY_SCHEMA,
            handler=_OPERATIONS.list,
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
            input_schema={
                "type": "object",
                "properties": {
                    "step_uid": {"type": "string"},
                    "recipe_uid": {"type": "string"},
                },
                "required": ["step_uid", "recipe_uid"],
            },
            handler=_OPERATIONS.apply,
            idempotent=False,
            required_context=BASE_CONTEXT,
        ),
    },
)

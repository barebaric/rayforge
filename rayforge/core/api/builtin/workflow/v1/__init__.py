"""The ``workflow`` API, version 1."""

from rayforge.core.api import Api, ApiOperation

from ...document.v1.helpers import BASE_CONTEXT, EMPTY_SCHEMA
from .operations import WorkflowOperations

_OPERATIONS = WorkflowOperations()

API = Api(
    name="workflow",
    version=1,
    title="Workflows",
    description=(
        "Read and change the workflows a setup runs, including their "
        "run order, name, state, and color."
    ),
    operations={
        "list_types": ApiOperation(
            name="list_types",
            title="List workflow types",
            description=(
                "List the workflow run orders: step by step or part by "
                "part, with the label and description to use with "
                "add and set."
            ),
            input_schema=EMPTY_SCHEMA,
            handler=_OPERATIONS.list_types,
            read_only=True,
            idempotent=True,
            required_context=BASE_CONTEXT,
        ),
        "add": ApiOperation(
            name="add",
            title="Add a workflow",
            description=(
                "Add a workflow that runs with a setup. A new workflow "
                "has no steps yet. The workflow type picks the run "
                "order; it defaults to step by step."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "setup_uid": {
                        "type": "string",
                        "description": (
                            "Setup to use; defaults to the active one"
                        ),
                    },
                    "workflow_type": {
                        "type": "string",
                        "description": (
                            "Workflow class from list_types, for example "
                            "WorkflowByStep"
                        ),
                    },
                },
            },
            handler=_OPERATIONS.add,
            idempotent=False,
            required_context=BASE_CONTEXT,
        ),
        "set": ApiOperation(
            name="set",
            title="Change a workflow",
            description=(
                "Rename a workflow, enable or disable it, set its "
                "color, or convert it to another run order."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workflow_uid": {"type": "string"},
                    "name": {"type": "string"},
                    "enabled": {"type": "boolean"},
                    "color": {
                        "type": "string",
                        "description": "Hex color, or empty to clear",
                    },
                    "workflow_type": {
                        "type": "string",
                        "description": (
                            "Convert the workflow to this class from "
                            "list_types"
                        ),
                    },
                },
                "required": ["workflow_uid"],
            },
            handler=_OPERATIONS.set,
            idempotent=False,
            required_context=BASE_CONTEXT,
        ),
    },
)

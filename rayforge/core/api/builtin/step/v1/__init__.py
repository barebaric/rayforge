"""The ``step`` API, version 1."""

from rayforge.core.api import Api, ApiOperation

from ...document.v1.helpers import BASE_CONTEXT, EMPTY_SCHEMA, UIDS_SCHEMA
from .operations import StepOperations

_OPERATIONS = StepOperations()

API = Api(
    name="step",
    version=1,
    title="Steps",
    description=(
        "Read and change the operation steps in a workflow, "
        "including their targets and recipe settings."
    ),
    operations={
        "list_types": ApiOperation(
            name="list_types",
            title="List step types",
            description="List the operation types a step can be made of.",
            input_schema=EMPTY_SCHEMA,
            handler=_OPERATIONS.list_types,
            read_only=True,
            idempotent=True,
            required_context=BASE_CONTEXT,
        ),
        "add": ApiOperation(
            name="add",
            title="Add a step",
            description=(
                "Add an operation step to a workflow. Without "
                "target_uids the step runs on everything the workflow "
                "already runs for, or on every part when it is empty. "
                "The best matching recipe is applied when one exists."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workflow_uid": {"type": "string"},
                    "type": {
                        "type": "string",
                        "description": (
                            "Step type name from list_types, for "
                            "example ContourStep or EngraveStep"
                        ),
                    },
                    "name": {"type": "string"},
                    "target_uids": UIDS_SCHEMA,
                },
                "required": ["workflow_uid", "type"],
            },
            handler=_OPERATIONS.add,
            idempotent=False,
            required_context=BASE_CONTEXT,
        ),
        "remove": ApiOperation(
            name="remove",
            title="Remove a step",
            description="Remove a step from its workflow.",
            input_schema={
                "type": "object",
                "properties": {"step_uid": {"type": "string"}},
                "required": ["step_uid"],
            },
            handler=_OPERATIONS.remove,
            destructive=True,
            idempotent=False,
            required_context=BASE_CONTEXT,
        ),
        "describe": ApiOperation(
            name="describe",
            title="Describe a step",
            description=(
                "Read one step's settings, including bounds and "
                "choices, so they can be passed to set."
            ),
            input_schema={
                "type": "object",
                "properties": {"step_uid": {"type": "string"}},
                "required": ["step_uid"],
            },
            handler=_OPERATIONS.describe,
            read_only=True,
            idempotent=True,
            required_context=BASE_CONTEXT,
        ),
        "set": ApiOperation(
            name="set",
            title="Change a step",
            description=(
                "Rename a step, enable or disable it, change its "
                "targets, or change settings such as power, speed and "
                "passes in one undoable transaction."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "step_uid": {"type": "string"},
                    "name": {"type": "string"},
                    "enabled": {"type": "boolean"},
                    "visible": {"type": "boolean"},
                    "target_uids": UIDS_SCHEMA,
                    "settings": {
                        "type": "object",
                        "description": (
                            "Setting names from describe, with their "
                            "new values"
                        ),
                    },
                    "passes": {
                        "type": "integer",
                        "minimum": 1,
                        "description": (
                            "Convenience for the Multi-Pass "
                            "transformer's passes setting"
                        ),
                    },
                },
                "required": ["step_uid"],
            },
            handler=_OPERATIONS.set,
            idempotent=False,
            required_context=BASE_CONTEXT,
        ),
    },
)

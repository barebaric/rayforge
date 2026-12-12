"""The ``step`` API, version 1."""

from rayforge.core.api import Api, ApiOperation

from ...context import BASE_CONTEXT
from .operations import StepOperations
from .params import (
    AddStepParams,
    DescribeStepParams,
    RemoveStepParams,
    SetStepParams,
)
from .results import (
    RemovedStep,
    StepDescription,
    StepInfo,
    StepTypeInfo,
)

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
            handler=_OPERATIONS.list_types,
            result_type=tuple[StepTypeInfo, ...],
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
            handler=_OPERATIONS.add,
            params_type=AddStepParams,
            result_type=StepInfo,
            idempotent=False,
            required_context=BASE_CONTEXT,
        ),
        "remove": ApiOperation(
            name="remove",
            title="Remove a step",
            description="Remove a step from its workflow.",
            handler=_OPERATIONS.remove,
            params_type=RemoveStepParams,
            result_type=RemovedStep,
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
            handler=_OPERATIONS.describe,
            params_type=DescribeStepParams,
            result_type=StepDescription,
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
            handler=_OPERATIONS.set,
            params_type=SetStepParams,
            result_type=StepInfo,
            idempotent=False,
            required_context=BASE_CONTEXT,
        ),
    },
)

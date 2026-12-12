"""The ``workflow`` API, version 1."""

from rayforge.core.api import Api, ApiOperation

from ...context import BASE_CONTEXT
from .operations import WorkflowOperations
from .params import AddWorkflowParams, SetWorkflowParams
from .results import WorkflowInfo, WorkflowTypeInfo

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
            handler=_OPERATIONS.list_types,
            result_type=tuple[WorkflowTypeInfo, ...],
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
            handler=_OPERATIONS.add,
            params_type=AddWorkflowParams,
            result_type=WorkflowInfo,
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
            handler=_OPERATIONS.set,
            params_type=SetWorkflowParams,
            result_type=WorkflowInfo,
            idempotent=False,
            required_context=BASE_CONTEXT,
        ),
    },
)

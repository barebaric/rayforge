"""The ``history`` API, version 1."""

from rayforge.core.api import Api, ApiOperation

from ...context import BASE_CONTEXT
from .operations import HistoryOperations
from .results import HistoryResult

_OPERATIONS = HistoryOperations()

API = Api(
    name="history",
    version=1,
    title="History",
    description="Step through the document undo history.",
    operations={
        "undo": ApiOperation(
            name="undo",
            title="Undo",
            description="Undo the last document change.",
            handler=_OPERATIONS.undo,
            result_type=HistoryResult,
            idempotent=False,
            required_context=BASE_CONTEXT,
        ),
        "redo": ApiOperation(
            name="redo",
            title="Redo",
            description="Redo the last undone document change.",
            handler=_OPERATIONS.redo,
            result_type=HistoryResult,
            idempotent=False,
            required_context=BASE_CONTEXT,
        ),
    },
)

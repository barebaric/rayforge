"""The ``history`` API, version 1."""

from rayforge.core.api import Api, ApiOperation

from ...document.v1.helpers import BASE_CONTEXT, EMPTY_SCHEMA
from .operations import HistoryOperations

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
            input_schema=EMPTY_SCHEMA,
            handler=_OPERATIONS.undo,
            idempotent=False,
            required_context=BASE_CONTEXT,
        ),
        "redo": ApiOperation(
            name="redo",
            title="Redo",
            description="Redo the last undone document change.",
            input_schema=EMPTY_SCHEMA,
            handler=_OPERATIONS.redo,
            idempotent=False,
            required_context=BASE_CONTEXT,
        ),
    },
)

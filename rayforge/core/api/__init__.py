"""A protocol-neutral API layer for the application facade.

The machinery in this package knows nothing about documents, GTK, or
any transport. Versioned built-in APIs live under ``builtin``; addons
register their own versioned APIs with the shared registry.
"""

from .api import Api
from .context import ApiContext
from .errors import (
    ApiContextError,
    ApiError,
    ApiInputError,
    ApiNotFound,
)
from .operation import ApiOperation
from .registry import ApiRegistry, api_registry
from .schema import validate_arguments

__all__ = [
    "Api",
    "ApiContext",
    "ApiContextError",
    "ApiError",
    "ApiInputError",
    "ApiNotFound",
    "ApiOperation",
    "ApiRegistry",
    "api_registry",
    "validate_arguments",
]

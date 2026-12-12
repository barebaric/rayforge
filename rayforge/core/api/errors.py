"""Errors raised by the protocol-neutral API layer."""


class ApiError(Exception):
    """Base class for API layer failures."""


class ApiNotFound(ApiError):
    """No API or operation matches the requested name and version."""


class ApiInputError(ApiError):
    """Arguments do not match an operation's input schema."""


class ApiContextError(ApiError):
    """The caller did not provide a service the operation requires."""

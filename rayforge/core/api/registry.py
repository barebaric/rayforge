"""The registry that holds every versioned API."""

import logging

from blinker import Signal

from .api import Api
from .context import ApiContext
from .errors import ApiContextError, ApiInputError, ApiNotFound

logger = logging.getLogger(__name__)


class ApiRegistry:
    """Maps ``(name, version)`` to a versioned API.

    Each API version is registered once. An addon may add a new API or
    a new version of an existing API, but it cannot replace one that is
    already registered. Duplicate versions are rejected so consumers
    that pin a version keep seeing the same contract.
    """

    def __init__(self) -> None:
        self._apis: dict[tuple[str, int], tuple[Api, str]] = {}
        self.changed = Signal()

    def register(self, api: Api, addon_name: str = "") -> None:
        """Registers one API version.

        Raises:
            ValueError: when this ``(name, version)`` is already
                registered.
        """
        key = (api.name, api.version)
        if key in self._apis:
            raise ValueError(
                f"API '{api.name}' v{api.version} is already registered"
            )
        self._apis[key] = (api, addon_name)
        logger.debug("Registered API %s", api.qualified_name)
        self.changed.send(self)

    def unregister(self, name: str, version: int) -> bool:
        """Removes one API version. Returns whether it was present."""
        removed = self._apis.pop((name, version), None)
        if removed is None:
            return False
        logger.debug("Unregistered API %s v%s", name, version)
        self.changed.send(self)
        return True

    def get(self, name: str, version: int) -> Api | None:
        """Returns one API version, or ``None``."""
        entry = self._apis.get((name, version))
        return entry[0] if entry is not None else None

    def versions(self, name: str) -> list[int]:
        """Returns the registered versions of one API, ascending."""
        return sorted(
            version for api_name, version in self._apis if api_name == name
        )

    def latest(self, name: str) -> Api | None:
        """Returns the highest registered version of one API."""
        versions = self.versions(name)
        if not versions:
            return None
        return self.get(name, versions[-1])

    def all(self) -> list[Api]:
        """Returns every registered API, by name and then version."""
        return [
            api
            for (_name, _version), (api, _addon) in sorted(self._apis.items())
        ]

    def unregister_all_from_addon(self, addon_name: str) -> int:
        """Removes every API an addon registered. Returns the count."""
        doomed = [
            key
            for key, (_api, owner) in self._apis.items()
            if owner == addon_name
        ]
        for key in doomed:
            del self._apis[key]
        if doomed:
            logger.info("Removed %d APIs from %r", len(doomed), addon_name)
            self.changed.send(self)
        return len(doomed)

    async def call(
        self,
        name: str,
        version: int,
        operation: str,
        params: object,
        context: ApiContext,
    ) -> object:
        """Checks the parameter type and runs one operation.

        The result is returned as ``object`` because the registry is a
        dynamic dispatcher; the operation's ``result_type`` describes
        the concrete value for callers that need to narrow it.

        Raises:
            ApiNotFound: when the API, version, or operation is missing.
            ApiInputError: when the parameters do not match
                ``params_type``.
            ApiContextError: when a required service is missing.
        """
        api = self.get(name, version)
        if api is None:
            raise ApiNotFound(f"No API '{name}' v{version}")
        entry = api.get_operation(operation)
        if entry is None:
            raise ApiNotFound(
                f"No operation '{operation}' in API '{name}' v{version}"
            )
        expected = entry.params_type
        if expected is None:
            if params is not None:
                raise ApiInputError(
                    f"Operation '{entry.name}' takes no parameters"
                )
        elif not isinstance(params, expected):
            raise ApiInputError(
                f"Operation '{entry.name}' expects {expected.__name__}, "
                f"got {type(params).__name__}"
            )
        missing = entry.required_context.difference(context.services)
        if missing:
            raise ApiContextError(
                "The API context is missing: " + ", ".join(sorted(missing))
            )
        return await entry.handler(context, params)


#: The single registry the application and addons share.
api_registry = ApiRegistry()

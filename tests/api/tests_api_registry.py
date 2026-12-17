"""Tests for the versioned API registry."""

from dataclasses import dataclass

import pytest

from rayforge.core.api import (
    Api,
    ApiContext,
    ApiContextError,
    ApiInputError,
    ApiNotFound,
    ApiOperation,
    ApiRegistry,
)

CONTEXT = ApiContext({"service": "available"})


@dataclass(frozen=True)
class EchoParams:
    """A typed parameter object."""

    value: str


async def _echo(context, params: EchoParams) -> str:
    return f"{params.value}:{context.get('service')}"


async def _ping(context, params: None) -> str:
    return "pong"


def _operation(required_context=frozenset()):
    return ApiOperation(
        name="run",
        title="Run",
        description="Runs the operation.",
        handler=_echo,
        params_type=EchoParams,
        result_type=str,
        required_context=required_context,
    )


def _ping_operation():
    return ApiOperation(
        name="ping",
        title="Ping",
        description="Takes no parameters.",
        handler=_ping,
        result_type=str,
    )


def _api(name="example", version=1):
    return Api(
        name=name,
        version=version,
        title="Example",
        description="An example API.",
        operations={
            "run": _operation(),
            "ping": _ping_operation(),
        },
    )


def test_register_and_look_up_a_version():
    registry = ApiRegistry()
    api = _api()

    registry.register(api, addon_name="test")

    assert registry.get("example", 1) is api
    assert registry.versions("example") == [1]
    assert registry.latest("example") is api
    assert registry.all() == [api]


def test_versions_of_the_same_api_coexist():
    registry = ApiRegistry()
    v1 = _api(version=1)
    v2 = _api(version=2)

    registry.register(v1)
    registry.register(v2)

    assert registry.get("example", 1) is v1
    assert registry.get("example", 2) is v2
    assert registry.versions("example") == [1, 2]
    assert registry.latest("example") is v2


def test_a_version_cannot_be_registered_twice():
    registry = ApiRegistry()
    registry.register(_api())

    with pytest.raises(ValueError, match="already registered"):
        registry.register(_api())


def test_unregister_removes_one_version():
    registry = ApiRegistry()
    registry.register(_api(version=1))
    registry.register(_api(version=2))

    assert registry.unregister("example", 1) is True
    assert registry.get("example", 1) is None
    latest = registry.latest("example")
    assert latest is not None
    assert latest.version == 2
    assert registry.unregister("example", 1) is False


def test_an_addon_can_remove_only_its_own_apis():
    registry = ApiRegistry()
    registry.register(_api(name="example", version=1), addon_name="one")
    registry.register(_api(name="example", version=2), addon_name="two")

    assert registry.unregister_all_from_addon("one") == 1
    latest = registry.latest("example")
    assert latest is not None
    assert latest.version == 2
    assert registry.unregister_all_from_addon("missing") == 0


def test_changed_fires_for_registration_and_removal():
    registry = ApiRegistry()
    seen = []
    registry.changed.connect(lambda sender: seen.append(sender), weak=False)

    registry.register(_api())
    registry.unregister("example", 1)

    assert len(seen) == 2


@pytest.mark.asyncio
async def test_call_passes_typed_params_to_the_handler():
    registry = ApiRegistry()
    registry.register(_api())

    result = await registry.call(
        "example", 1, "run", EchoParams("hello"), CONTEXT
    )

    assert result == "hello:available"


@pytest.mark.asyncio
async def test_call_passes_none_to_a_no_parameter_operation():
    registry = ApiRegistry()
    registry.register(_api())

    assert await registry.call("example", 1, "ping", None, CONTEXT) == "pong"


@pytest.mark.asyncio
async def test_call_rejects_the_wrong_parameter_type():
    registry = ApiRegistry()
    registry.register(_api())

    with pytest.raises(ApiInputError, match="expects EchoParams"):
        await registry.call("example", 1, "run", {"value": "hello"}, CONTEXT)


@pytest.mark.asyncio
async def test_call_rejects_params_for_a_no_parameter_operation():
    registry = ApiRegistry()
    registry.register(_api())

    with pytest.raises(ApiInputError, match="takes no parameters"):
        await registry.call("example", 1, "ping", EchoParams("hello"), CONTEXT)


@pytest.mark.asyncio
async def test_call_reports_an_unknown_api_or_operation():
    registry = ApiRegistry()
    registry.register(_api())

    with pytest.raises(ApiNotFound, match="No API 'missing'"):
        await registry.call("missing", 1, "run", EchoParams("x"), CONTEXT)
    with pytest.raises(ApiNotFound, match="No API 'example' v2"):
        await registry.call("example", 2, "run", EchoParams("x"), CONTEXT)
    with pytest.raises(ApiNotFound, match="No operation 'missing'"):
        await registry.call("example", 1, "missing", EchoParams("x"), CONTEXT)


@pytest.mark.asyncio
async def test_call_checks_required_context_services():
    registry = ApiRegistry()
    api = Api(
        name="example",
        version=1,
        title="Example",
        description="",
        operations={"run": _operation(required_context=frozenset({"editor"}))},
    )
    registry.register(api)

    with pytest.raises(ApiContextError, match="editor"):
        await registry.call("example", 1, "run", EchoParams("x"), CONTEXT)


@pytest.mark.asyncio
async def test_a_pinned_version_does_not_change_when_a_new_one_arrives():
    registry = ApiRegistry()

    async def v1_handler(context, params):
        return "v1"

    async def v2_handler(context, params):
        return "v2"

    v1 = Api(
        name="example",
        version=1,
        title="Example",
        description="",
        operations={
            "run": ApiOperation(
                name="run",
                title="Run",
                description="",
                handler=v1_handler,
            )
        },
    )
    v2 = Api(
        name="example",
        version=2,
        title="Example",
        description="",
        operations={
            "run": ApiOperation(
                name="run",
                title="Run",
                description="",
                handler=v2_handler,
            )
        },
    )
    registry.register(v1)
    registry.register(v2)

    assert await registry.call("example", 1, "run", None, CONTEXT) == "v1"
    assert await registry.call("example", 2, "run", None, CONTEXT) == "v2"

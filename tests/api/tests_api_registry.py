"""Tests for the versioned API registry."""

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

SCHEMA = {
    "type": "object",
    "properties": {"value": {"type": "string"}},
}
CONTEXT = ApiContext({"service": "available"})


async def _echo(context, arguments):
    return {
        "value": arguments.get("value"),
        "service": context.get("service"),
    }


def _operation(required_context=frozenset()):
    return ApiOperation(
        name="run",
        title="Run",
        description="Runs the operation.",
        input_schema=SCHEMA,
        handler=_echo,
        required_context=required_context,
    )


def _api(name="example", version=1):
    return Api(
        name=name,
        version=version,
        title="Example",
        description="An example API.",
        operations={"run": _operation()},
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


def test_describe_lists_every_registered_api():
    registry = ApiRegistry()
    registry.register(_api(name="zeta"))
    registry.register(_api(name="alpha"))

    described = registry.describe()

    assert [entry["name"] for entry in described] == ["alpha", "zeta"]


def test_changed_fires_for_registration_and_removal():
    registry = ApiRegistry()
    seen = []
    registry.changed.connect(lambda sender: seen.append(sender), weak=False)

    registry.register(_api())
    registry.unregister("example", 1)

    assert len(seen) == 2


@pytest.mark.asyncio
async def test_call_validates_and_runs_an_operation():
    registry = ApiRegistry()
    registry.register(_api())

    result = await registry.call(
        "example", 1, "run", {"value": "hello"}, CONTEXT
    )

    assert result == {"value": "hello", "service": "available"}


@pytest.mark.asyncio
async def test_call_reports_an_unknown_api_or_operation():
    registry = ApiRegistry()
    registry.register(_api())

    with pytest.raises(ApiNotFound, match="No API 'missing'"):
        await registry.call("missing", 1, "run", {}, CONTEXT)
    with pytest.raises(ApiNotFound, match="No API 'example' v2"):
        await registry.call("example", 2, "run", {}, CONTEXT)
    with pytest.raises(ApiNotFound, match="No operation 'missing'"):
        await registry.call("example", 1, "missing", {}, CONTEXT)


@pytest.mark.asyncio
async def test_call_validates_the_input_schema():
    registry = ApiRegistry()
    registry.register(_api())

    with pytest.raises(ApiInputError, match="must be of type string"):
        await registry.call("example", 1, "run", {"value": 2}, CONTEXT)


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
        await registry.call("example", 1, "run", {}, CONTEXT)


@pytest.mark.asyncio
async def test_a_pinned_version_does_not_change_when_a_new_one_arrives():
    registry = ApiRegistry()

    async def v1_handler(context, arguments):
        return "v1"

    async def v2_handler(context, arguments):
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
                input_schema=SCHEMA,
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
                input_schema=SCHEMA,
                handler=v2_handler,
            )
        },
    )
    registry.register(v1)
    registry.register(v2)

    assert await registry.call("example", 1, "run", {}, CONTEXT) == "v1"
    assert await registry.call("example", 2, "run", {}, CONTEXT) == "v2"

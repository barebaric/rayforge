---
description:
  "The protocol-neutral, versioned API layer that application features expose to transports, UIs,
  and addons."
---

# Core API Layer

The core API layer is the protocol-neutral facade for application capabilities. A transport such as
MCP, a future web service, an addon, or a third-party UI calls versioned operations instead of
importing editor internals. The layer lives in `rayforge/core/api/` and knows nothing about GTK,
JSON-RPC, or a particular user interface.

## Structure

```
rayforge/core/api/
  errors.py          # ApiError and narrow subclasses
  context.py         # ApiContext: the services a call may use
  operation.py       # ApiOperation: name, schema, metadata, handler
  api.py             # Api: one named API at one version
  registry.py        # ApiRegistry and the shared api_registry
  schema.py          # the JSON Schema subset used for arguments
  builtin/
    document/v1/
      __init__.py    # the Api object and its operations
      operations.py  # handlers
      helpers.py     # shared implementation details
    workflow/v1/
    step/v1/
    recipe/v1/
    canvas/v1/
    project/v1/
    history/v1/
```

The machinery files import only the standard library and `blinker`. The built-in APIs live
separately and may use the document editor. Tests mirror the API tree, for example
`tests/api/builtin/document/v1/tests_api_builtin_document_v1_operations.py`.

## Versioning is per API

Every API is a named interface with its own version. The registry key is `(name, version)`, so
`document` v1 and `document` v2 can coexist:

- Consumers pin the version they use; nothing upgrades silently.
- A new operation or optional input can stay in the same version.
- Removing or renaming an operation, tightening validation, or changing semantics requires a new
  version.
- Old versions remain registered until they are explicitly retired.
- Duplicate `(name, version)` registration is rejected. An addon can add a new API or a new version,
  but it cannot replace an existing contract.

`Api.describe()` and `ApiOperation.describe()` return JSON-friendly metadata for discovery. A
transport can use that metadata to expose its own versioned routes without importing implementation
code.

## Context services

Operations do not reach into application globals. They receive an `ApiContext`, a read-only mapping
of services, and declare the keys they need with `required_context`:

```python
ApiOperation(
    name="get",
    title="Get document",
    description="Read the open document.",
    input_schema={"type": "object", "properties": {}},
    handler=operations.get,
    required_context=frozenset({"editor", "run_on_main"}),
)
```

The registry checks the required keys before calling the handler and raises `ApiContextError` when
one is missing. The built-in document APIs use `editor`, `run_on_main`, and `snapshot`; a headless
caller can provide its own equivalents.

## Registering an API

Built-in APIs are registered during application startup. Addons register their own versioned APIs
from their frontend entry point:

```python
from rayforge.core.api import Api, ApiOperation, api_registry

api = Api(
    name="workpiece",
    version=1,
    title="Workpieces",
    description="Generate workpieces.",
    operations={
        "generate": ApiOperation(
            name="generate",
            title="Generate a workpiece",
            description="Create a workpiece from a prompt.",
            input_schema={
                "type": "object",
                "properties": {"prompt": {"type": "string"}},
                "required": ["prompt"],
            },
            handler=generate,
            required_context=frozenset({"editor", "run_on_main"}),
        )
    },
)
api_registry.register(api, addon_name="my_addon")
```

The registry tracks the addon name, so disabling the addon removes its APIs automatically.

## Calling an operation

```python
result = await api_registry.call(
    "document",
    1,
    "get",
    {},
    ApiContext({"editor": editor, "run_on_main": run_on_main}),
)
```

The registry validates the arguments, checks the required context, and runs the async handler.
Transports map their own names and schemas to these operations; they do not share protocol types.

## Relationship to hooks

Hooks remain the mechanism for UI contributions such as menus, panels, and settings pages.
Capabilities that read or change the document should be exposed as versioned APIs instead. The API
layer is intended to become the sole application facade; existing addons migrate incrementally, and
new document capabilities should be added here rather than as new hooks.

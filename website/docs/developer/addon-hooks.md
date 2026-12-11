---
description:
  "Add-on hooks in Rayforge - lifecycle events and extension points for integrating custom
  functionality into the laser cutting workflow."
---

# Addon Hooks

Hooks are the connection points between your addon and Rayforge. When something happens in the
application—a step is created, a dialog opens, or the window initializes—Rayforge calls any
registered hooks so your addon can respond.

## How Hooks Work

Rayforge uses [pluggy](https://pluggy.readthedocs.io/) for its hook system. To implement a hook,
decorate a function with `@pluggy.HookimplMarker("rayforge")`:

```python
import pluggy

hookimpl = pluggy.HookimplMarker("rayforge")

@hookimpl
def rayforge_init(context):
    # Your code runs when Rayforge finishes initializing
    pass
```

You don't have to implement every hook—just the ones you need. All hooks are optional.

## Lifecycle Hooks

These hooks handle the overall lifecycle of your addon.

### `rayforge_init(context)`

This is your main entry point. Rayforge calls this hook after the application context is fully
initialized, meaning all managers, configs, and hardware are ready. Use this for general setup,
logging, or injecting UI elements.

The `context` parameter is a `RayforgeContext` instance that gives you access to everything in
Rayforge. See [Accessing Rayforge Data](./addon-overview.md#accessing-rayforges-data) for details.

```python
@hookimpl
def rayforge_init(context):
    logger.info("My addon is starting up!")
    machine = context.machine
    if machine:
        logger.info(f"Running on machine: {machine.id}")
```

### `register_unloads(unload_registry)`

Registers a callback that runs when your addon is disabled or unloaded. Use it to clean up
resources, close connections, or unregister handlers.

Only the addon being unloaded has its callback called. Other addons are unaffected, so it is safe to
tear down anything you created at setup. The callback runs on the main thread and must not assume
any other addon is still loaded.

```python
@hookimpl
def register_unloads(unload_registry):
    unload_registry.register("my_addon", _teardown)


def _teardown():
    logger.info("My addon is shutting down")
    # Close connections, destroy windows, unsubscribe handlers
```

This replaces the old `on_unload` hook, which was a broadcast: disabling one addon ran every addon's
cleanup. An `api_version: 25` addon that still defines `on_unload` keeps loading, but the function
is never called — migrate it and set `api_version: 26`.

### `register_activations(activation_registry)`

Registers a callback that runs when your addon starts being in effect. Use it for the setup an addon
needs before it is useful: asking for an API key, choosing preferences, or showing a first-run page.

It fires **at startup** for an already-enabled addon, and **again whenever the user enables the
addon** in the Addon Manager. That second case is why it exists: `rayforge_init` and
`main_window_ready` run only once at startup, so an addon enabled later would otherwise never get a
chance to configure itself.

Registering a callback rather than implementing a hook method is deliberate. Pluggy hooks broadcast
to every addon, so they cannot address a single one.

```python
@hookimpl
def register_activations(activation_registry):
    activation_registry.register("my_addon", on_activate)


def on_activate(context):
    # context.reason is one of STARTUP, ENABLED, TIER_CHANGED.
    # context.tier is the resolved licence tier, or "".
    if context.reason is ActivationReason.ENABLED:
        settings_page = ...
        show_setup_dialog(settings_page)
```

Keep the callback quick and present a dialog rather than blocking on input. A callback that raises
is logged, and the addon stays loaded: it has already been imported and registered, so a failure
here must not leave the application half-configured.

### `main_window_ready(main_window)`

This hook fires when the main window is fully initialized. It's useful for registering UI pages,
commands, or other components that need the main window to exist first.

The `main_window` parameter is the `MainWindow` instance.

```python
@hookimpl
def main_window_ready(main_window):
    # Add a custom page to the main window
    from .my_page import MyCustomPage
    main_window.add_page("my-page", MyCustomPage())
```

## Job Monitoring Hooks

These hooks report the lifecycle and progress of jobs running on a machine, so addons can react when
a job starts, progresses, pauses, resumes, or finishes—for example, to run external commands or
update a smart-home system.

All of them receive a `JobStatus` snapshot (`rayforge.machine.job_status.JobStatus`), an immutable
object with these fields:

- `machine_id` and `machine_name`: identify the machine running the job
- `kind`: `JobKind.SEND` for burn jobs, `JobKind.FRAME` for outline traces
- `phase`: `JobPhase.RUNNING` or `JobPhase.PAUSED`
- `started_at`: wall-clock time (seconds since the epoch) when the job started
- `elapsed_seconds`: seconds elapsed since the job started
- `total_distance` and `traveled_distance`: total and completed path length in millimeters
- `progress_fraction`: completed fraction of the job, from `0.0` to `1.0`
- `eta_seconds`: estimated remaining seconds, or `None` when unknown
- `estimated_seconds`: total modeled job duration in seconds, or `None` when unknown

Handlers run on the main thread and must return quickly; hand longer work (such as launching
subprocesses or network calls) to a background thread.

### `on_job_started(status)`

Called when a job starts executing on a machine.

```python
@hookimpl
def on_job_started(status):
    logger.info(f"Job on {status.machine_name} started")
```

### `on_job_updated(status)`

Called with progress updates while a job runs, at most about once per second.

```python
@hookimpl
def on_job_updated(status):
    print(
        f"Progress: {status.progress_fraction:.0%}, "
        f"ETA {status.eta_seconds}s"
    )
```

### `on_job_paused(status)` / `on_job_resumed(status)`

Called when the running job enters or leaves a feed hold (pause).

### `on_job_finished(status, outcome, message="")`

Called when a job finishes, regardless of how it ended. The `outcome` argument is a `JobOutcome`
member—`COMPLETED`, `CANCELLED`, or `FAILED`—and `message` carries error details when the outcome is
`FAILED`. For completed jobs, the snapshot's `progress_fraction` is `1.0`.

```python
@hookimpl
def on_job_finished(status, outcome, message=""):
    if outcome == JobOutcome.FAILED:
        notify(f"Job failed: {message}")
    else:
        notify(f"Job {outcome.name.lower()} on {status.machine_name}")
```

The latest snapshot can also be polled between events: while a job runs, `machine.current_job`
returns its `JobStatus`, or `None` when no job is running.

Here is a complete addon that runs a shell command on every job state change:

```python
import subprocess

import pluggy

from rayforge.machine.job_status import JobOutcome

hookimpl = pluggy.HookimplMarker("rayforge")


@hookimpl
def on_job_started(status):
    subprocess.Popen(["/usr/local/bin/notify-ha", "started"])


@hookimpl
def on_job_paused(status):
    subprocess.Popen(["/usr/local/bin/notify-ha", "paused"])


@hookimpl
def on_job_resumed(status):
    subprocess.Popen(["/usr/local/bin/notify-ha", "resumed"])


@hookimpl
def on_job_finished(status, outcome, message=""):
    subprocess.Popen(["/usr/local/bin/notify-ha", outcome.name.lower()])
```

## Registration Hooks

These hooks let you register custom components with Rayforge's various registries.

### `register_machines(machine_manager)`

Use this to register new machine drivers. The `machine_manager` is a `MachineManager` instance that
manages all machine configurations.

```python
@hookimpl
def register_machines(machine_manager):
    from .my_driver import MyCustomMachine
    machine_manager.register("my_custom_machine", MyCustomMachine)
```

### `register_steps(step_registry)`

Register custom step types that appear in the operations panel. The `step_registry` is a
`StepRegistry` instance.

```python
@hookimpl
def register_steps(step_registry):
    from .my_step import MyCustomStep
    step_registry.register(MyCustomStep)
```

### `register_producers(producer_registry)`

Register custom ops producers that generate toolpaths. The `producer_registry` is a
`ProducerRegistry` instance.

```python
@hookimpl
def register_producers(producer_registry):
    from .my_producer import MyProducer
    producer_registry.register(MyProducer)
```

### `register_transformers(transformer_registry)`

Register custom ops transformers for post-processing operations. Transformers modify operations
after producers generate them. The `transformer_registry` is a `TransformerRegistry` instance.

```python
@hookimpl
def register_transformers(transformer_registry):
    from .my_transformer import MyTransformer
    transformer_registry.register(MyTransformer)
```

### `register_commands(command_registry)`

Register editor commands that extend the document editor's functionality. The `command_registry` is
a `CommandRegistry` instance.

```python
@hookimpl
def register_commands(command_registry):
    from .commands import MyCustomCommand
    command_registry.register("my_command", MyCustomCommand)
```

### `register_actions(action_registry)`

Register window actions with optional menu and toolbar placement. Actions are how you add buttons,
menu items, and keyboard shortcuts. The `action_registry` is an `ActionRegistry` instance.

```python
from gi.repository import Gio
from rayforge.ui_gtk.action_registry import MenuPlacement, ToolbarPlacement

@hookimpl
def register_actions(action_registry):
    action = Gio.SimpleAction.new("my-action", None)
    action.connect("activate", on_my_action_activated)

    action_registry.register(
        action_name="my-action",
        action=action,
        addon_name="my_addon",
        label="My Action",
        icon_name="document-new-symbolic",
        shortcut="<Ctrl><Alt>m",
        menu=MenuPlacement(menu_id="tools", priority=50),
        toolbar=ToolbarPlacement(group="main", priority=50),
    )
```

### `register_bottom_panel_items(bottom_panel_registry)`

Contribute a tab to the bottom dock. The registry stores a factory, so the widget is created only
when the dock is built and removed when the addon is disabled. `bottom_panel_registry` is a
`BottomPanelRegistry` instance.

```python
from rayforge.core.panel_registry import BottomPanelItem

@hookimpl
def register_bottom_panel_items(bottom_panel_registry):
    bottom_panel_registry.register(
        BottomPanelItem(
            name="my-panel",
            label="My Panel",
            icon_name="document-new-symbolic",
            factory=MyPanel,
            buddy="controls",
        ),
        addon_name="my_addon",
    )
```

`name` is the stable identifier used by actions and saved layouts. `factory` takes no arguments and
returns the widget. Set `buddy` to the name of another dock item to choose the area that hosts the
item by default; leave it empty for the assets area. `expands=False` keeps the item at its natural
width.

### `register_layout_strategies(layout_registry)`

Register custom layout strategies for arranging content in the document. The `layout_registry` is a
`LayoutStrategyRegistry` instance. Note that UI metadata like labels and shortcuts should be
registered via `register_actions`, not here.

```python
@hookimpl
def register_layout_strategies(layout_registry):
    from .my_layout import MyLayoutStrategy
    layout_registry.register(MyLayoutStrategy, name="my_layout")
```

### `register_asset_types(asset_type_registry)`

Register custom asset types that can be stored in documents. This enables dynamic deserialization of
addon-provided assets. The `asset_type_registry` is an `AssetTypeRegistry` instance.

```python
@hookimpl
def register_asset_types(asset_type_registry):
    from .my_asset import MyCustomAsset
    asset_type_registry.register(MyCustomAsset, type_name="my_asset")
```

### `register_renderers(renderer_registry)`

Register custom renderers for displaying your asset types in the UI. The `renderer_registry` is a
`RendererRegistry` instance.

```python
@hookimpl
def register_renderers(renderer_registry):
    from .my_renderer import MyAssetRenderer
    renderer_registry.register(MyAssetRenderer())
```

### `register_exporters(exporter_registry)`

Register file exporters for custom export formats. The `exporter_registry` is an `ExporterRegistry`
instance.

```python
@hookimpl
def register_exporters(exporter_registry):
    from .my_exporter import MyCustomExporter
    exporter_registry.register(MyCustomExporter)
```

### `register_importers(importer_registry)`

Register file importers for custom import formats. The `importer_registry` is an `ImporterRegistry`
instance.

```python
@hookimpl
def register_importers(importer_registry):
    from .my_importer import MyCustomImporter
    importer_registry.register(MyCustomImporter)
```

### `register_material_libraries(library_manager)`

Register additional material libraries. Call `library_manager.add_library_from_path(path)` to
register directories containing material YAML files. By default, registered libraries are read-only.

```python
@hookimpl
def register_material_libraries(library_manager):
    from pathlib import Path
    lib_path = Path(__file__).parent / "materials"
    library_manager.add_library_from_path(lib_path)
```

### `register_ai_provider_kinds(ai_provider_kind_registry)`

Register a new kind of AI provider. A kind tells the AI settings page how to present a provider (it
supplies the label and the extra configuration fields) and how to build the provider object from the
saved values. The built-in OpenAI-compatible kind is registered the same way.

```python
from rayforge.core.ai import AICapability, AIProviderKind, FieldSpec


@hookimpl
def register_ai_provider_kinds(ai_provider_kind_registry):
    ai_provider_kind_registry.register(
        AIProviderKind(
            id="my_ai",
            label="My AI Service",
            factory=MyProvider.from_config,
            capabilities={AICapability.CHAT},
            extra_fields=[
                FieldSpec(key="endpoint", label="Endpoint"),
            ],
        )
    )
```

Providers declare what they can do through `capabilities`; consumers ask the service for a provider
by capability rather than by type, so a provider implemented by an addon is used exactly like a
built-in one.

## UI Extension Hooks

These hooks let you extend existing UI components.

### `step_settings_loaded(dialog, step, producer)`

Rayforge calls this when a step settings dialog is being populated. You can add custom widgets to
the dialog based on the step's producer type.

The `dialog` is a `GeneralStepSettingsView` instance. The `step` is the `Step` being configured. The
`producer` is the `OpsProducer` instance, or `None` if not available.

```python
@hookimpl
def step_settings_loaded(dialog, step, producer):
    # Only add widgets for specific producer types
    if producer and producer.__class__.__name__ == "MyCustomProducer":
        from .my_widget import create_custom_widget
        dialog.add_widget(create_custom_widget(step))
```

### `transformer_settings_loaded(dialog, step, transformer)`

Called when post-processing settings are being populated. Add custom widgets for your transformers
here.

The `dialog` is a `PostProcessingSettingsView` instance. The `step` is the `Step` being configured.
The `transformer` is the `OpsTransformer` instance.

```python
@hookimpl
def transformer_settings_loaded(dialog, step, transformer):
    if transformer.__class__.__name__ == "MyCustomTransformer":
        from .my_widget import create_transformer_widget
        dialog.add_widget(create_transformer_widget(transformer))
```

## API Version History

Hooks are versioned to maintain backwards compatibility. When new hooks are added or existing ones
change, the API version is incremented. Your addon's `api_version` field must be at least the
minimum supported version.

The current API version is 24. Here's what changed in recent versions:

**Version 24** added the job monitoring hooks `on_job_started`, `on_job_updated`, `on_job_paused`,
`on_job_resumed`, and `on_job_finished`, plus the `Machine.current_job` pull API.

**Version 9** added `main_window_ready`, `register_exporters`, `register_importers`, and
`register_renderers`.

**Version 8** added `register_asset_types` for custom asset types.

**Version 7** added `register_material_libraries`.

**Version 6** added `register_transformers`.

**Version 5** replaced `register_step_widgets` with `step_settings_loaded` and
`transformer_settings_loaded`.

**Version 4** removed `register_menu_items` and consolidated action registration into
`register_actions`.

**Version 2** added `register_layout_strategies`.

**Version 1** was the initial release with core hooks for addon lifecycle, resource registration,
and UI integration.

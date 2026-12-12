import pluggy

hookspec = pluggy.HookspecMarker("rayforge")
hookimpl = pluggy.HookimplMarker("rayforge")

MINIMUM_API_VERSION = 27
PLUGIN_API_VERSION = 28


"""
API Changelog
=============

Version 28
----------
A step's targets are explicit ``StepTarget`` objects
(``rayforge.core.step_target``). A target names a part or group and may
carry ``source_layer_ids``, which limits the step to the geometry from
those source layers inside the target. ``Step.targets`` is the list;
``Step.target_uids`` remains a compatibility projection whose setter
keeps the scope of any uid that stays, so existing addons keep working.
Imported multi-layer blocks now target the block once per layer with the
layer as the scope, which lets a Part by Part workflow finish each part
through all its layers.

This is additive: ``MINIMUM_API_VERSION`` stays at 27, so addons
declaring ``api_version: 27`` keep loading. Set 28 to use
``StepTarget``.

Version 27
----------
An import is described by one ``ImportSpec``
(``rayforge.core.import_spec``) instead of a bag of arguments.
``Importer.get_doc_items`` takes it, and the vectorization phase
receives only ``ImportSpec.vectorization``; the layer selection, the
workflow mapping and the run order live on the import spec. A segment
stores the spec that produced it in ``SourceAssetSegment.import_spec``
instead of ``vectorization_spec``, and older projects are migrated on
load.

The fields that describe the document moved from ``PassthroughSpec`` to
``ImportSpec``: ``active_layer_ids``, ``layer_import_mode``,
``target_workflow_uid`` and ``step_type_of_color``.
``LayerImportMode`` and ``RunOrder`` moved from
``rayforge.core.vectorization_spec`` to ``rayforge.core.import_spec``.
``Importer.get_doc_items_for_reimport`` takes the spec too, and
``NormalizationEngine.calculate_layout`` now expects an ``ImportSpec``.

``ImportSpec`` is Rayforge's request for an import;
``raygeo.importing.ImportSpec`` with the same name is a reader's own
options and is not the same type.

This is a breaking change: ``MINIMUM_API_VERSION`` is raised to 27, so
addons declaring an older ``api_version`` no longer load. Addons that
call ``get_doc_items``, subclass ``Importer``, or build a
``SourceAssetSegment`` must be migrated; after migrating, set
``api_version: 27`` in the addon manifest.

Version 26
----------
Added the ``register_activations`` hook and the global
``activation_registry`` (``rayforge.core.addon_mgr.activation``). An
addon registers a callback there and Rayforge invokes it when the addon
starts being in effect: at startup for an already-enabled addon, and
again when the user enables it at runtime. ``rayforge_init`` and
``main_window_ready`` fire only once at startup, so before this an addon
enabled from the Addon Manager had no way to run setup or ask for
configuration.

Also added the ``register_ai_provider_kinds`` hook, which lets an addon
add a kind of AI provider. A kind appears in the AI settings type list
and is configured there like the built-in OpenAI-compatible kind;
providers declare what they can do through ``AICapability``, so
consumers ask for a provider by capability rather than by type.

Also added the ``register_unloads`` hook and the global
``unload_registry`` (``rayforge.core.addon_mgr.unload``), and **removed
the ``on_unload`` hook**. A broadcast hook cannot address the addon
being disabled — ``on_unload`` ran for every addon whenever any addon
was unloaded, so addons tore one another down. Implement
``register_unloads`` and register the teardown function instead; it
runs when that addon, and only that addon, is unloaded. An
``api_version: 25`` addon keeps loading, but an ``on_unload`` it leaves
behind no longer runs — migrate it to ``register_unloads`` and set
``api_version: 26``.

This is otherwise additive: ``MINIMUM_API_VERSION`` stays at 25, so
addons declaring ``api_version: 25`` keep loading. Set 26 to use the
new hooks.

Version 25
----------
The document model is flat. ``rayforge.core.layer.Layer`` and the
``Doc.layers``, ``Doc.active_layer``, and ``Doc.active_layer_changed``
APIs are removed; parts, groups, workflows, setups, and stock are
children of the ``Doc`` itself. Query them with ``Doc.all_workpieces``,
``Doc.content_items``, ``Doc.workflows``, ``Doc.enabled_workflows``,
``Doc.steps``, ``Doc.setups``, and ``Doc.stock_items``, and add items
with ``Doc.add_child``. ``WorkPiece.layer`` is gone: a step renders
the parts listed in its ``Step.target_uids``. Workflow-level
settings (color, visibility, post-processors) stay on the
``Workflow``; WCS and rotary settings moved to the new
``rayforge.core.setup.Setup``. In the canvas, ``LayerElement`` was
replaced by ``DocumentElement``
(``rayforge.ui_gtk.canvas2d.elements.document``), which manages all
document parts and the steps of every workflow.

This is a breaking change: ``MINIMUM_API_VERSION`` is raised to 25,
so addons declaring an older ``api_version`` no longer load. After
migrating, set ``api_version: 25`` in the addon manifest.

Version 24
----------
Added the job monitoring hooks ``on_job_started``, ``on_job_updated``,
``on_job_paused``, ``on_job_resumed``, and ``on_job_finished``. Addons
receive ``JobStatus`` snapshots
(``rayforge.machine.job_status.JobStatus``) describing the running
job; ``on_job_updated`` is rate-limited to roughly one call per
second and all handlers run on the main thread. The latest snapshot
is also available via ``Machine.current_job``.

Version 23
----------
Added the ``register_image_edits`` hook and the global
``image_edit_registry`` (``rayforge.core.image_edit``). Addons register
``ImageEditOp`` subclasses there; a workpiece applies its
``image_edits`` stack in ``WorkPiece.get_processed_image()``.
``WorkPiece.get_vips_image()`` is now the private
``_get_vips_image()`` and returns the unedited render; callers that
want what the user sees use ``get_processed_image()``.

Version 22
----------
``action_registry.register()`` accepts an ``enabled_when`` predicate that
receives the ``ActionManager`` and is evaluated on every action state
update. Addons that used ``action_extension_registry`` only to enable and
disable their action can now register directly in the
``register_actions`` hook. That hook is also invoked again when an addon
is enabled while the window exists, so runtime-enabled addons no longer
need ``action_extension_registry`` to have their actions created.

Version 21
----------
Renamed ``WorkOriginElement.set_coordinate_space(space)`` to
``set_axis_direction(x_axis_right, y_axis_down)``. The element no longer
accepts a MachineSpace; it consumes the two display-facing booleans
exposed by ``MachinePanel``. Addons that configure the work-origin symbol
must pass those booleans instead of a coordinate space.

Version 20
----------
Removed the ``transformer_settings_loaded`` hook. Transformer settings
widgets are now registered ahead of time via the new
``register_transformer_widgets`` hook and the global
``transformer_widget_registry``
(``rayforge.ui_gtk.doceditor.post_processor.registry``); pages look up
widget classes from the registry when building the post-processing UI
instead of constructing them through the hook at page-build time.

Removed the ``step_settings_loaded`` hook. Step settings page classes
are now registered ahead of time via the new
``register_step_settings_pages`` hook and the global
``step_settings_page_registry``
(``rayforge.ui_gtk.doceditor.step_settings.page_registry``). The step
settings dialog looks up the page class by the step's assembler name
and builds extra pages from the page class's ``extra_pages`` producer
methods instead of constructing them through the hook at dialog-build
time.

Version 19
----------
The ``rayforge.ui_gtk.shared.unit_spin_row`` module was split into a
package: ``rayforge.ui_gtk.shared.pref_rows``, with one module per
widget (``base``, ``unit_spin_row``, ``length_spin_row``,
``angle_spin_row``, ``speed_spin_row``, ``acceleration_spin_row``).
Addons importing the old module path must update their imports. Added
``LengthChoiceSpinRow``: a length row with a per-row unit dropdown
(defaulting to the user's preferred unit).

Version 18
----------
Added ``register_services`` hook: addons publish services under a
string key via the global ``service_registry``, and other addons
resolve them by key (no cross-package import). Added
``register_settings_pages`` hook so addons can contribute pages to the
main Settings dialog. Addon ``requires`` is now enforced at load time:
dependencies are loaded before dependents, and an addon whose
``requires`` is unsatisfied is skipped.

Version 17
----------
Raygeo 0.15: adaptive_entry, generate_helix_spiral, EntryMethod,
AdaptiveEntryOptions removed (use Workplan). ToroidOptions: renamed
step_distance -> step_over, z -> target_z. Assembler option structs:
renamed radius -> tool_radius, cut_z -> target_z.

Version 16
----------
Raygeo 0.14: CoolantMode::Air split into AirAssistMode and
HeadCoolantMode. Module raygeo.ops.assembly.entry moved to
raygeo.cnc.machining.entry. adaptive_entry/adaptive_wavefronts
return AssemblyResult. Various geo functions renamed with verb
prefixes (any_overlap -> does_any_overlap, point_line_distance
-> get_point_line_distance, etc.).

Version 15
----------
Raygeo 0.6 adds tab operations, merge overlapping lines, overscan,
lead-in/out, concave hull (shrink-wrap), and full-sweep raster scan
mode. Image processing delegated to raygeo.image.

Version 14
----------
New raygeo API replaces old rayforge.core.ops.

Version 13
----------
Ported geometry module from Python to Rust (raygeo). All addons that
import from ``raygeo`` must update to the new API.

Version 12
----------
Renamed ``provides.backend`` key to ``provides.worker`` in addon manifests.
The old ``backend`` key is still accepted for backward compatibility.
Corresponding ``backend.py`` files should be renamed to ``worker.py``.
Removed ``backend_only`` parameter in favor of ``worker_only``.

Version 11
----------
(No manifest changes.)

Version 10
----------
Added ``register_model_libraries`` hook to allow addons to register
3D model libraries.  Addons call ``model_manager.add_library`` or
``model_manager.add_library_from_path`` to contribute directories
containing ``.glb`` / ``.gltf`` model files.

Version 9
---------
Added ``main_window_ready`` hook to allow addons to register UI pages,
commands, and other components that require access to the main window.
Added ``register_exporters`` hook to allow addons to register file
exporters.
Added ``register_importers`` hook to allow addons to register file
importers.
Added ``register_renderers`` hook to allow addons to register custom
renderers for their asset types.

Version 8
---------
Added ``register_asset_types`` hook to allow addons to register custom
asset types. Assets are registered via the asset_type_registry and can
be deserialized from document files dynamically.

Version 7
---------
Added ``register_material_libraries`` hook to allow addons to register
material libraries. Addons can return a list of paths to directories
containing material YAML files.

Version 6
---------
Added ``register_transformers`` hook to allow addons to register custom
OpsTransformer classes for post-processing operations. Transformers are
now registered via the transformer_registry instead of introspection.

Version 5
---------
Replaced ``register_step_widgets`` hook with ``step_settings_loaded``
and ``transformer_settings_loaded`` hooks. Addons now add their widgets
directly to the settings dialog when the hook is called, instead of
registering widget classes in advance. This gives addons full control
over widget instantiation and lifecycle.

Version 4
---------
Consolidated menu and action registration. The ``register_menu_items``
hook has been removed. Use ``register_actions`` with the action_registry
to register actions with optional menu and toolbar placement.

The ``register_layout_strategies`` hook now only registers strategy
classes. Layout actions should be registered via ``register_actions``.

Version 3
---------
Added AI provider support to the core API. No changes to hook
specifications - existing addons remain compatible. The core
RayforgeContext now includes AI provider management capabilities.

Version 2
---------
Added ``register_layout_strategies`` hook to allow addons to register
custom layout strategies for the UI. This enables addons to define
how content is arranged and displayed in different contexts.

Version 1
-------
Initial plugin API release. Includes core hooks for addon lifecycle,
resource registration, and UI integration:

- ``rayforge_init``: Called when application context is initialized
- ``on_unload``: Called when addon is disabled or unloaded (removed v26)
- ``register_machines``: Register new machine drivers
- ``register_steps``: Register custom step types
- ``register_producers``: Register custom ops producers (removed v18)
- ``register_step_widgets``: Register step settings widgets (removed v5)
- ``register_menu_items``: Register menu items (removed in v4)
- ``register_commands``: Register editor commands
- ``register_actions``: Register window actions
"""


class RayforgeSpecs:
    """
    Core hook specifications.
    Addons implement these methods to extend functionality.
    """

    @hookspec
    def rayforge_init(self, context):
        """
        Called when the application context is fully initialized.
        Use this for general setup, logging, or UI injection.

        .. versionadded:: 1

        Args:
            context: The global RayforgeContext.
        """

    @hookspec
    def register_unloads(self, unload_registry):
        """
        Called to let an addon register an unload callback.

        Teardown is per-addon: the callback runs when that addon is
        disabled or unloaded, and never for any other addon. Use it to
        close connections, destroy windows, or unsubscribe handlers.

        The callback runs on the main thread. It must be quick; it must
        not assume any other addon is still loaded.

        .. code-block:: python

            @hookimpl
            def register_unloads(unload_registry):
                unload_registry.register("my_addon", _teardown)

        .. versionadded:: 26

        Args:
            unload_registry: The global UnloadRegistry instance.
        """

    @hookspec
    def register_machines(self, machine_manager):
        """
        Called to allow addons to register new machine drivers.

        .. versionadded:: 1

        Args:
            machine_manager: The application's MachineManager instance.
        """

    @hookspec
    def register_steps(self, step_registry):
        """
        Called to allow addons to register custom step types.

        .. versionadded:: 1

        Args:
            step_registry: The global StepRegistry instance.
        """

    @hookspec
    def register_image_edits(self, image_edit_registry):
        """
        Called to allow addons to register image editing operations.

        .. versionadded:: 22

        Args:
            image_edit_registry: The global ImageEditRegistry instance.
        """

    @hookspec
    def register_transformers(self, transformer_registry):
        """
        Called to allow addons to register custom ops transformers.

        .. versionadded:: 6

        Args:
            transformer_registry: The global TransformerRegistry instance.
        """

    @hookspec
    def register_transformer_widgets(self, transformer_widget_registry):
        """
        Called to allow addons to register settings widget classes for
        post-processor transformers.

        .. versionadded:: 20

        Args:
            transformer_widget_registry: The global
                TransformerWidgetRegistry instance.
        """

    @hookspec
    def register_asset_types(self, asset_type_registry):
        """
        Called to allow addons to register custom asset types.

        .. versionadded:: 8

        Args:
            asset_type_registry: The global AssetTypeRegistry instance.
        """

    @hookspec
    def register_step_settings_pages(self, step_settings_page_registry):
        """
        Called to allow addons to register step settings page classes.

        Page classes are keyed by the step's assembler name
        (``step.ASSEMBLER_NAME``). A registered page class may declare
        extra page producers via its ``extra_pages`` class attribute;
        the dialog calls each producer method to build additional
        settings pages.

        .. versionadded:: 20

        Args:
            step_settings_page_registry: The global
                StepSettingsPageRegistry instance.
        """

    @hookspec
    def register_commands(self, command_registry):
        """
        Called to allow addons to register editor commands.

        .. versionadded:: 1

        Args:
            command_registry: The global CommandRegistry instance.
        """

    @hookspec
    def register_actions(self, action_registry):
        """
        Called to allow addons to register window actions.

        .. versionadded:: 1
        .. versionchanged:: 4
            Now receives action_registry instead of window. Use
            action_registry.register() with optional menu and toolbar
            placement parameters.

        Args:
            action_registry: The global ActionRegistry instance.
        """

    @hookspec
    def register_layout_strategies(self, layout_registry):
        """
        Called to allow addons to register custom layout strategies.

        .. versionadded:: 2
        .. versionchanged:: 4
            Only registers strategy classes. Layout actions should be
            registered via the ``register_actions`` hook with menu and
            toolbar placement.

        Args:
            layout_registry: Registry for layout strategy classes.
        """

    @hookspec
    def register_material_libraries(self, library_manager):
        """
        Called to allow addons to register material libraries.

        Addons should call ``library_manager.add_library_from_path(path)`` to
        register directories containing material YAML files. By default,
        registered libraries are read-only.

        .. versionadded:: 7

        Args:
            library_manager: The global LibraryManager instance.
        """

    @hookspec
    def register_model_libraries(self, model_manager):
        """
        Called to allow addons to register 3D model libraries.

        Addons should call ``model_manager.add_library_from_path(path)`` or
        ``model_manager.add_library(library)`` to register directories
        containing ``.glb`` / ``.gltf`` model files.  By default,
        registered libraries are read-only.

        .. versionadded:: 10

        Args:
            model_manager: The global ModelManager instance.
        """

    @hookspec
    def register_exporters(self, exporter_registry):
        """
        Called to allow addons to register file exporters.

        Addons should call ``exporter_registry.register(exporter_cls)`` to
        register exporter classes for their supported file formats.

        .. versionadded:: 9

        Args:
            exporter_registry: The global ExporterRegistry instance.
        """

    @hookspec
    def register_importers(self, importer_registry):
        """
        Called to allow addons to register file importers.

        Addons should call ``importer_registry.register(importer_cls)`` to
        register importer classes for their supported file formats.

        .. versionadded:: 10

        Args:
            importer_registry: The global ImporterRegistry instance.
        """

    @hookspec
    def register_renderers(self, renderer_registry):
        """
        Called to allow addons to register custom renderers.

        Addons should call ``renderer_registry.register(renderer)`` to
        register renderer instances. The renderer's class name is used as
        the registry key.

        .. versionadded:: 9

        Args:
            renderer_registry: The global RendererRegistry instance.
        """

    @hookspec
    def register_settings_pages(self, settings_page_registry):
        """
        Called to allow addons to contribute pages to the Settings dialog.

        Addons call
        ``settings_page_registry.register(PageClass, addon_name=...)`` for
        each page. A page class is a no-arg widget constructor exposing
        ``get_title()`` and ``get_icon_name()`` (e.g. a
        ``TrackedPreferencesPage`` subclass).

        .. versionadded:: 18

        Args:
            settings_page_registry: The global SettingsPageRegistry
              instance.
        """

    @hookspec
    def register_bottom_panel_items(self, bottom_panel_registry):
        """Called to allow addons to contribute bottom-panel items.

        Addons call
        ``bottom_panel_registry.register(BottomPanelItem(...),
        addon_name=...)``. The item carries a no-argument factory that
        returns the widget to place in the dock.

        .. versionadded:: 27
        """

    @hookspec
    def register_services(self, service_registry):
        """
        Called to allow addons to publish services for cross-addon use.

        Addons call
        ``service_registry.register(key, service, addon_name=...)``.
        Consumers resolve them via the global ``service_registry``
        (``service_registry.get(key)``), avoiding a direct cross-package
        import.

        .. versionadded:: 18

        Args:
            service_registry: The global ServiceRegistry instance.
        """

    @hookspec
    def main_window_ready(self, main_window):
        """
        Called when the main window is fully initialized.

        Addons can use this hook to register custom UI pages, commands,
        or other components that require access to the main window.

        Unlike :meth:`register_activations`, this fires once at startup
        and is not repeated when an addon is enabled later.

        .. versionadded:: 9

        Args:
            main_window: The MainWindow instance.
        """

    @hookspec
    def register_activations(self, activation_registry):
        """
        Called to let an addon register an activation callback.

        Activation is the point at which an addon starts being in
        effect. Use it for the setup an addon needs before it is
        useful: asking for an API key, choosing preferences, or showing
        a first-run page. It fires at startup for enabled addons and
        again whenever the user enables the addon, which the plain
        lifecycle hooks cannot express because they run only once.

        The callback receives a
        ``rayforge.core.addon_mgr.activation.ActivationContext`` and runs on
        the main thread. It must be quick; present a dialog rather than
        blocking on input.

        .. code-block:: python

            @hookimpl
            def register_activations(activation_registry):
                activation_registry.register("my_addon", on_activate)

        Registering here rather than implementing a hook method is what
        keeps activation per-addon: pluggy hooks broadcast to every
        plugin, so a hook cannot address a single addon.

        .. versionadded:: 26

        Args:
            activation_registry: The global ActivationRegistry instance.
        """

    @hookspec
    def register_ai_provider_kinds(self, ai_provider_kind_registry):
        """
        Called to let an addon add a kind of AI provider.

        A kind is a named factory plus the configuration fields and
        capabilities that go with it. Registering one makes it appear in
        the AI settings type list and lets providers of that kind be
        configured there, exactly like the built-in OpenAI-compatible
        kind.

        Use this when a service does not fit the chat interface: an
        image-to-image service, for instance, declares
        ``AICapability.IMAGE_TO_IMAGE`` and implements
        ``transform_image`` instead of forcing itself into ``chat``.

        .. code-block:: python

            @hookimpl
            def register_ai_provider_kinds(registry):
                registry.register(
                    AIProviderKind(
                        id="my_service",
                        label=_("My Service"),
                        factory=MyProvider,
                        capabilities=frozenset(
                            {AICapability.IMAGE_TO_IMAGE}
                        ),
                        addon_name="my_addon",
                    )
                )

        A provider configured for a kind that is no longer registered is
        skipped with a warning, so disabling the addon removes its
        provider without breaking the others.

        .. versionadded:: 26

        Args:
            ai_provider_kind_registry: The global
                AIProviderKindRegistry instance.
        """

    @hookspec
    def on_job_started(self, status):
        """
        Called when a job starts executing on a machine.

        Fired for send and frame jobs alike; check ``status.kind`` to
        distinguish them. Handlers run on the main thread and must
        return quickly.

        .. versionadded:: 24

        Args:
            status: A ``rayforge.machine.job_status.JobStatus``
              snapshot of the new job.
        """

    @hookspec
    def on_job_updated(self, status):
        """
        Called with progress updates while a job is running.

        Rate-limited to roughly one call per second. Handlers run on
        the main thread and must return quickly.

        .. versionadded:: 24

        Args:
            status: A ``rayforge.machine.job_status.JobStatus``
              snapshot.
        """

    @hookspec
    def on_job_paused(self, status):
        """
        Called when the running job enters a feed hold.

        .. versionadded:: 24

        Args:
            status: A ``rayforge.machine.job_status.JobStatus``
              snapshot.
        """

    @hookspec
    def on_job_resumed(self, status):
        """
        Called when a paused job resumes execution.

        .. versionadded:: 24

        Args:
            status: A ``rayforge.machine.job_status.JobStatus``
              snapshot.
        """

    @hookspec
    def on_job_finished(self, status, outcome, message=""):
        """
        Called when a job finishes, regardless of how it ended.

        .. versionadded:: 24

        Args:
            status: The final ``rayforge.machine.job_status.JobStatus``
              snapshot. For completed jobs the progress fraction is
              forced to 1.0.
            outcome: A ``rayforge.machine.job_status.JobOutcome``
              member: COMPLETED, CANCELLED, or FAILED.
            message: Error details when outcome is FAILED, else an
              empty string.
        """

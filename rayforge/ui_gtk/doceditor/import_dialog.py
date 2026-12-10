import logging
from enum import Enum
from gettext import gettext as _
from pathlib import Path
from typing import TYPE_CHECKING

import cairo
from blinker import Signal
from gi.repository import Adw, Gdk, GdkPixbuf, GLib, Gtk
from raygeo.geo import Matrix

from ...context import get_context
from ...core.color_preset import get_color_preset_mgr
from ...core.group import Group
from ...core.import_spec import ImportSpec, LayerImportMode, RunOrder
from ...core.item import DocItem
from ...core.source_asset import SourceAsset
from ...core.vectorization_spec import (
    LayerSource,
    PassthroughSpec,
    TraceSpec,
    VectorizationSpec,
)
from ...core.workflow import Workflow
from ...core.workflow_registry import workflow_registry
from ...core.workpiece import WorkPiece
from ...doceditor.file_cmd import PreviewResult
from ...image.base_importer import ImporterFeature
from ...image.geo_renderer import geometry_to_cairo
from ...image.structures import ImportManifest, ImportPayload
from ..shared.patched_dialog_window import PatchedDialogWindow
from ..shared.pref_rows.base import SpinRow
from ..shared.slider import create_slider

if TYPE_CHECKING:
    from ...doceditor.editor import DocEditor

logger = logging.getLogger(__name__)

#: The order the layer sources are offered in, most specific first.
_LAYER_SOURCE_ORDER = (
    LayerSource.LAYERS,
    LayerSource.COLORS,
    LayerSource.FLAT,
)


class _ImportMode(Enum):
    """How the dialog turns the file into geometry."""

    VECTOR = "vector"
    WHOLE_IMAGE = "whole_image"
    TRACE = "trace"


#: How each import mode is named in the dialog.
_IMPORT_MODE_LABELS = {
    _ImportMode.VECTOR: _("Use Original Vectors"),
    _ImportMode.WHOLE_IMAGE: _("Bitmap (Whole Image)"),
    _ImportMode.TRACE: _("Bitmap (Trace)"),
}


#: How each layer source is named in the dialog.
_LAYER_SOURCE_LABELS = {
    LayerSource.LAYERS: _("Layers"),
    LayerSource.COLORS: _("Colors"),
    LayerSource.FLAT: _("Flat import"),
}

# A fixed, reasonable resolution for generating preview bitmaps.
PREVIEW_RENDER_SIZE_PX = 1024

# Bounds of the outline-repair tolerance. The minimum doubles as the
# sentinel for "choose one that suits the drawing's size": a user who
# never touches the row gets the adaptive behaviour.
REPAIR_TOLERANCE_MIN_MM = 0.0
REPAIR_TOLERANCE_MAX_MM = 5.0


class ImportDialog(PatchedDialogWindow):
    """
    A dialog for importing images with live preview of vectorization.
    """

    def __init__(
        self,
        parent: Gtk.Window,
        editor: "DocEditor",
        file_path: Path,
        mime_type: str,
        features: set[ImporterFeature],
        layer_sources: tuple[LayerSource, ...] = (LayerSource.FLAT,),
        source_asset: SourceAsset | None = None,
        initial_spec: ImportSpec | None = None,
    ):
        super().__init__(transient_for=parent, modal=True)
        self.editor = editor
        self.file_path = file_path
        self.mime_type = mime_type
        self.features = features
        self.layer_sources = layer_sources
        self.source_asset = source_asset
        self.response = Signal()

        # Internal state
        self._file_bytes: bytes | None = None
        self._manifest: ImportManifest | None = None
        self._preview_result: PreviewResult | None = None
        self._background_pixbuf: GdkPixbuf.Pixbuf | None = None
        self._in_update = False  # Prevent signal recursion
        self._layer_widgets: dict[Gtk.Switch, str] = {}
        self._layers_expander: Adw.ExpanderRow | None = None
        self._layer_source_row_filled = False

        #: The workflow the import adds to. The first entry is "New
        #: Workflow", which gives each source layer one of its own; the
        #: rest are the document's existing workflows by uid.
        self._workflow_uids: list[str | None] = [None]
        self._workflow_model = Gtk.StringList.new([_("New Workflow")])
        self.workflow_row = Adw.ComboRow(
            title=_("Workflow"),
            subtitle=_(
                "Add the imported parts to one of this document's "
                "workflows, or give each source layer a new one"
            ),
            model=self._workflow_model,
            selected=0,
        )
        self.workflow_row.connect(
            "notify::selected", self._on_workflow_changed
        )

        #: The workflow classes that define a run order, in the order
        #: the chooser lists them.
        self._run_order_workflows: list[type[Workflow]] = [
            workflow_cls
            for workflow_cls in workflow_registry.all()
            if workflow_cls.RUN_ORDER is not None
        ]
        self._run_order_model = Gtk.StringList.new(
            [
                workflow_cls.TYPELABEL
                for workflow_cls in self._run_order_workflows
            ]
        )
        self.run_order_row = Adw.ComboRow(
            title=_("Run order"),
            subtitle=_(
                "Step by Step runs each layer for all its parts; Part "
                "by Part finishes each part before starting the next"
            ),
            model=self._run_order_model,
            selected=0,
        )
        self.run_order_row.connect(
            "notify::selected", self._on_run_order_changed
        )

        config = get_context().config
        self._layer_source_model = Gtk.StringList.new([])
        self.layer_source_row = Adw.ComboRow(
            title=_("Layer Source"),
            subtitle=_("What the import divides the file into"),
            model=self._layer_source_model,
            selected=0,
        )
        self.layer_source_row.connect(
            "notify::selected", self._on_layer_source_changed
        )

        self.set_title(_("Import Image"))
        self.set_default_size(1100, 800)

        main_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.set_content(main_box)

        header_bar = Adw.HeaderBar()
        main_box.append(header_bar)

        # Banner for errors (e.g. SVG parse errors)
        self.error_banner = Adw.Banner(title="")
        self.error_banner.set_revealed(False)
        main_box.append(self.error_banner)

        # Banner for warnings (e.g. SVG empty content)
        self.warning_banner = Adw.Banner(
            title=_(
                "The file produced no output in direct vector mode. "
                "Files containing text or other non-path elements "
                "should be converted to paths before importing "
                "(e.g., in Inkscape: Path > Object to Path)."
            ),
            button_label=_("Switch to Trace Mode"),
        )
        self.warning_banner.connect(
            "button-clicked", self._on_switch_to_trace_clicked
        )
        self.warning_banner.set_revealed(False)
        main_box.append(self.warning_banner)

        # Banner for disabled Z flattening (e.g. 3D DXF exports)
        self.z_flatten_banner = Adw.Banner(
            title=_(
                "Z flattening is disabled: the geometry keeps its "
                "original Z heights. On machines with a Z axis the "
                "toolpath will move in Z and may plunge below the "
                "material surface."
            )
        )
        self.z_flatten_banner.set_revealed(False)
        main_box.append(self.z_flatten_banner)

        content_box = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL, vexpand=True, hexpand=True
        )
        main_box.append(content_box)

        # Header Bar Buttons
        if source_asset:
            self.import_button = Gtk.Button(
                label=_("Re-Import"), css_classes=["suggested-action"]
            )
        else:
            self.import_button = Gtk.Button(
                label=_("Import"), css_classes=["suggested-action"]
            )
        self.import_button.connect("clicked", self._on_import_clicked)
        header_bar.pack_end(self.import_button)

        cancel_button = Gtk.Button(label=_("Cancel"))
        cancel_button.connect("clicked", lambda btn: self.close())
        header_bar.pack_start(cancel_button)

        self.status_spinner = Gtk.Spinner(spinning=True)
        header_bar.pack_start(self.status_spinner)

        # Sidebar for Controls
        sidebar = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            width_request=500,
            hexpand=False,
            margin_top=12,
            margin_bottom=12,
            margin_start=12,
            margin_end=6,
        )
        content_box.append(sidebar)

        preferences_page = Adw.PreferencesPage()
        sidebar.append(preferences_page)

        # Import Settings: how the file is turned into geometry, and the
        # settings of whichever way is chosen. A format with only one way
        # in hides the choice but keeps its settings.
        self.import_group = Adw.PreferencesGroup(title=_("Import Settings"))
        preferences_page.add(self.import_group)

        self._import_mode_model = Gtk.StringList.new(
            [_IMPORT_MODE_LABELS[m] for m in self._import_modes()]
        )
        self.import_mode_row = Adw.ComboRow(
            title=_("Import Mode"),
            subtitle=_("How the file is turned into geometry"),
            model=self._import_mode_model,
            selected=0,
        )
        self.import_mode_row.connect(
            "notify::selected", self._on_import_mode_changed
        )
        self.import_group.add(self.import_mode_row)

        self.dpi_row = SpinRow(
            _("DPI"),
            _(
                "Pixels per inch for unitless SVG dimensions. "
                "Inkscape ≥0.92 uses 96, older Inkscape uses 90, "
                "Illustrator uses 72"
            ),
            lower=1.0,
            upper=10000.0,
            numeric=True,
            value=config.import_dpi,
        )
        self.dpi_row.value_changed.connect(self._on_dpi_changed)
        self.dpi_row.set_visible(False)
        self.import_group.add(self.dpi_row)

        # Flatten Z coordinates (offered only for sources that carry
        # geometry at varying Z heights, e.g. 3D DXF exports). Lives in
        # its own group: the Import Mode group stays hidden for files
        # without a trace mode, DXF among them.
        self.z_flatten_group = Adw.PreferencesGroup(title=_("Geometry"))
        self.z_flatten_group.set_visible(False)
        preferences_page.add(self.z_flatten_group)

        self.flatten_z_switch = Adw.SwitchRow(
            title=_("Flatten Z Coordinates"),
            subtitle=_(
                "Project all geometry onto the Z=0 plane (recommended "
                "for laser cutting)"
            ),
            active=True,
        )
        self.flatten_z_switch.connect(
            "notify::active", self._on_flatten_z_toggled
        )
        self.z_flatten_group.add(self.flatten_z_switch)

        # Outline repair is a setting of how the file is read, so it
        # lives in the import group like the trace settings. Offered only
        # by importers that advertise GEOMETRY_REPAIR, which today means
        # formats whose exporters split one outline into loose segments.
        self.repair_group = self.import_group

        self.repair_switch = Adw.SwitchRow(
            title=_("Repair Open Outlines"),
            subtitle=_(
                "Join loose segments into closed contours so parts can "
                "be offset and split"
            ),
            active=False,
        )
        self.repair_switch.connect("notify::active", self._on_repair_toggled)
        self.repair_group.add(self.repair_switch)

        self.repair_tolerance_row = SpinRow(
            _("Join Gap"),
            _(
                "Largest gap between two segment ends that is bridged, "
                "in millimetres. Set to the minimum to scale it to the "
                "drawing."
            ),
            lower=REPAIR_TOLERANCE_MIN_MM,
            upper=REPAIR_TOLERANCE_MAX_MM,
            step_increment=0.01,
            digits=3,
            numeric=True,
            value=REPAIR_TOLERANCE_MIN_MM,
            debounce_ms=300,
        )
        self.repair_tolerance_row.value_changed.connect(
            self._on_repair_tolerance_changed
        )
        self.repair_tolerance_row.set_sensitive(False)
        self.repair_group.add(self.repair_tolerance_row)

        # The mode is a choice only when the importer can do more than
        # one thing with the file; otherwise its one mode is implied.
        self._mode_visible = len(self._import_modes()) > 1
        self.import_mode_row.set_visible(self._mode_visible)

        # Layers Group (Dynamic): what the import divides the file into,
        # and which of those parts to import.
        self.layers_group = Adw.PreferencesGroup(title=_("Layers"))
        self.layers_group.set_visible(False)
        preferences_page.add(self.layers_group)
        self.layers_group.add(self.layer_source_row)

        # Workflows Group: where the imported parts end up. A separate
        # group because it is a question about the document rather than
        # about the file.
        self.workflows_group = Adw.PreferencesGroup(title=_("Workflows"))
        self.workflows_group.set_visible(False)
        preferences_page.add(self.workflows_group)
        self.workflows_group.add(self.workflow_row)
        self.workflows_group.add(self.run_order_row)

        self._trace_rows: list[Gtk.Widget] = []
        self.trace_group = self.import_group

        # Auto Threshold
        self.auto_threshold_switch = Adw.SwitchRow(
            title=_("Auto Threshold"),
            subtitle=_("Automatically determine the trace threshold"),
            active=True,
        )
        self.auto_threshold_switch.connect(
            "notify::active", self._on_auto_threshold_toggled
        )
        self.trace_group.add(self.auto_threshold_switch)
        self._trace_rows.append(self.auto_threshold_switch)

        # Manual Threshold Slider
        self.threshold_adjustment = Gtk.Adjustment.new(
            0.5, 0.0, 1.0, 0.01, 0.1, 0
        )
        self.threshold_scale = create_slider(
            adjustment=self.threshold_adjustment,
            digits=2,
            on_value_changed=lambda s: self._schedule_preview_update(),
        )
        self.threshold_row = Adw.ActionRow(
            title=_("Threshold"),
            subtitle=_("Trace objects darker than this value"),
        )
        self.threshold_row.add_suffix(self.threshold_scale)
        self.threshold_row.set_sensitive(False)
        self.trace_group.add(self.threshold_row)
        self._trace_rows.append(self.threshold_row)

        # Invert
        self.invert_switch = Adw.SwitchRow(
            title=_("Invert"),
            subtitle=_("Trace light objects on a dark background"),
        )
        self.invert_switch.connect(
            "notify::active", self._schedule_preview_update
        )
        self.trace_group.add(self.invert_switch)
        self._trace_rows.append(self.invert_switch)

        # Preview Area
        preview_frame = Gtk.Frame(
            vexpand=True,
            hexpand=True,
            margin_top=12,
            margin_bottom=12,
            margin_start=6,
            margin_end=12,
        )
        preview_frame.add_css_class("card")
        content_box.append(preview_frame)

        self.preview_area = Gtk.DrawingArea(
            vexpand=True,
            hexpand=True,
            css_classes=["view"],
        )
        self.preview_area.set_draw_func(self._on_draw_preview)
        preview_frame.set_child(self.preview_area)

        # Initial Load & State
        config = get_context().config
        self._in_update = True
        try:
            self.run_order_row.set_selected(
                self._run_order_index(config.import_run_order)
            )
        finally:
            self._in_update = False

        self._load_initial_data()
        if initial_spec:
            self._apply_spec_to_widgets(initial_spec)
        else:
            self._on_import_mode_toggled(None)

    def _import_modes(self) -> list[_ImportMode]:
        """The modes this importer can offer, in display order."""
        modes: list[_ImportMode] = []
        if ImporterFeature.DIRECT_VECTOR in self.features:
            modes.append(_ImportMode.VECTOR)
        if ImporterFeature.BITMAP_TRACING in self.features:
            modes.extend([_ImportMode.WHOLE_IMAGE, _ImportMode.TRACE])
        return modes

    def _get_import_mode(self) -> _ImportMode:
        """The mode the dialog will import with."""
        modes = self._import_modes()
        idx = self.import_mode_row.get_selected()
        if 0 <= idx < len(modes):
            return modes[idx]
        return modes[0] if modes else _ImportMode.VECTOR

    def _set_import_mode(self, mode: _ImportMode) -> None:
        modes = self._import_modes()
        if mode in modes:
            self.import_mode_row.set_selected(modes.index(mode))

    def _on_import_mode_changed(self, row, *args):
        self._on_import_mode_toggled(None)

    def _on_import_mode_toggled(self, switch, *args):
        mode = self._get_import_mode()
        is_direct_import = (
            ImporterFeature.DIRECT_VECTOR in self.features
            and mode is _ImportMode.VECTOR
        )
        # The trace rows live in the same group as the mode, so the mode
        # itself must stay usable while they grey out. Tracing is what
        # they configure, so they are shown only for that mode.
        for row in self._trace_rows:
            row.set_visible(mode is _ImportMode.TRACE)
        # Outline repair is offered by the importers that implement it,
        # and only when the import is going to yield vectors to repair.
        can_repair = (
            ImporterFeature.GEOMETRY_REPAIR in self.features
            and mode is not _ImportMode.WHOLE_IMAGE
        )
        self.repair_switch.set_visible(can_repair)
        self.repair_tolerance_row.set_visible(
            can_repair and self.repair_switch.get_active()
        )
        self._update_import_group_visibility()
        self._update_trace_sensitivity()
        self.layers_group.set_sensitive(is_direct_import)
        self.flatten_z_switch.set_sensitive(is_direct_import)
        self.repair_switch.set_sensitive(is_direct_import)
        self._on_repair_toggled(self.repair_switch, None)
        self._update_z_flatten_banner(is_direct_import)
        self.warning_banner.set_revealed(False)
        self._schedule_preview_update()

    def _update_import_group_visibility(self) -> None:
        """Hide Import Settings when nothing in it applies.

        The group starts with the DPI and Z rows hidden too, so a format
        with one mode and no repair would otherwise show an empty
        heading.
        """
        rows = [
            self.import_mode_row,
            self.dpi_row,
            self.z_flatten_group,
            self.repair_switch,
            self.repair_tolerance_row,
            self.auto_threshold_switch,
            self.threshold_row,
            self.invert_switch,
        ]
        self.import_group.set_visible(any(row.get_visible() for row in rows))

    def _on_flatten_z_toggled(self, switch, _pspec):
        self._update_z_flatten_banner()
        self._schedule_preview_update()

    def _on_repair_toggled(self, switch, _pspec):
        self.repair_tolerance_row.set_sensitive(
            switch.get_active() and switch.get_sensitive()
        )
        self._schedule_preview_update()

    def _on_repair_tolerance_changed(self, _row):
        self._schedule_preview_update()

    def _repair_tolerance_mm(self) -> float | None:
        """The tolerance the user picked, or None for automatic."""
        value = self.repair_tolerance_row.get_value()
        if value <= REPAIR_TOLERANCE_MIN_MM:
            return None
        return value

    def _update_z_flatten_banner(self, is_direct_import: bool | None = None):
        """Shows the Z warning while flattening is disabled for a file
        whose geometry spans multiple Z heights.
        """
        if is_direct_import is None:
            is_direct_import = (
                ImporterFeature.DIRECT_VECTOR in self.features
                and self._get_import_mode() is _ImportMode.VECTOR
            )
        show = (
            self.z_flatten_group.get_visible()
            and is_direct_import
            and not self.flatten_z_switch.get_active()
        )
        self.z_flatten_banner.set_revealed(show)

    def _on_switch_to_trace_clicked(self, banner):
        self._set_import_mode(_ImportMode.TRACE)

    def _on_auto_threshold_toggled(self, switch, _pspec):
        is_auto = switch.get_active()
        self.threshold_row.set_sensitive(not is_auto)
        self._schedule_preview_update()

    def _update_trace_sensitivity(self) -> None:
        """Whole-image mode has no tracing to configure."""
        tracing = self._get_import_mode() is _ImportMode.TRACE
        self.auto_threshold_switch.set_sensitive(tracing)
        self.invert_switch.set_sensitive(tracing)
        self.threshold_row.set_sensitive(
            tracing and not self.auto_threshold_switch.get_active()
        )

    def _on_dpi_changed(self, spin_row):
        if self._in_update:
            return
        get_context().config.set_import_dpi(spin_row.get_value())
        self._schedule_preview_update()

    def _load_initial_data(self):
        try:
            if self.source_asset:
                self._file_bytes = self.source_asset.original_data
            else:
                self._file_bytes = self.file_path.read_bytes()
            # Use the new generic scan method
            self._manifest = self.editor.file.scan_import_file(
                self._file_bytes, self.file_path, self.mime_type
            )
            # Log any warnings from the scan
            if self._manifest and self._manifest.warnings:
                for warning in self._manifest.warnings:
                    logger.warning(
                        f"Scan warning for {self.file_path.name}: {warning}"
                    )
            # Display any errors from the scan
            if self._manifest and self._manifest.errors:
                error_text = "\n".join(self._manifest.errors)
                self.error_banner.set_title(error_text)
                self.error_banner.set_revealed(True)
                for error in self._manifest.errors:
                    logger.error(
                        f"Scan error for {self.file_path.name}: {error}"
                    )
            self._populate_layers_ui()
            if (
                self._manifest
                and self._manifest.has_z_variation
                and ImporterFeature.Z_FLATTENING in self.features
            ):
                self.z_flatten_group.set_visible(True)
            # Default to colors when the user has not picked a layer
            # source yet and the file has distinct colors but no useful
            # layer structure (no layers, or a single generic layer
            # wrapping everything). Also default to it when the user has
            # defined color rules, since those only take effect with a
            # color source. A remembered choice always wins over these
            # heuristics.
            choices = self._layer_source_choices()
            if (
                self._manifest
                and self._manifest.color_layers
                and get_context().config.import_layer_source is None
                and LayerSource.COLORS in choices
                and self._get_layer_source() is LayerSource.LAYERS
                and (
                    len(self._manifest.layers) <= 1
                    or self._color_rules_exist()
                )
            ):
                self._in_update = True
                try:
                    self.layer_source_row.set_selected(
                        choices.index(LayerSource.COLORS)
                    )
                finally:
                    self._in_update = False
                self._populate_layers_ui()
            if self._manifest and self._manifest.is_unitless:
                self.dpi_row.set_visible(True)
            self._update_import_group_visibility()
        except (AttributeError, KeyError, TypeError):
            logger.exception(f"Failed to read import file {self.file_path}")
            self.close()

    def _on_layer_source_changed(self, combo, *args):
        self._populate_layers_ui()
        self._schedule_preview_update()
        if not self._in_update:
            get_context().config.set_import_layer_source(
                self._get_layer_source()
            )

    def _on_workflow_changed(self, row, *args):
        """A run order only means something for a workflow of its own."""
        self._update_run_order_visibility()
        self._schedule_preview_update()

    def _update_run_order_visibility(self) -> None:
        """Show the run order only when the import builds a workflow."""
        self.run_order_row.set_visible(self._get_target_workflow_uid() is None)

    def _on_run_order_changed(self, row, *args):
        """Remember the choice: it is a preference, not a document fact."""
        if not self._in_update:
            get_context().config.set_import_run_order(self._get_run_order())
        self._schedule_preview_update()

    @staticmethod
    def _color_rules_exist() -> bool:
        """Returns True if the user has defined any color rules."""
        try:
            return bool(get_context().color_preset_mgr.all_presets())
        except OSError:
            return False

    def _layer_source_choices(self) -> list[LayerSource]:
        """The layer sources this importer can offer, in display order."""
        available = set(self.layer_sources)
        return [s for s in _LAYER_SOURCE_ORDER if s in available]

    def _get_layer_source(self) -> LayerSource:
        choices = self._layer_source_choices()
        idx = self.layer_source_row.get_selected()
        if 0 <= idx < len(choices):
            return choices[idx]
        return choices[0] if choices else LayerSource.FLAT

    @staticmethod
    def _draw_color_swatch(
        area: Gtk.DrawingArea,
        ctx: cairo.Context,
        width: int,
        height: int,
        rgb: tuple[float, float, float] | None,
    ):
        if rgb is None:
            return
        ctx.set_source_rgb(*rgb)
        ctx.rectangle(0, 0, width, height)
        ctx.fill()

    def _make_color_swatch(
        self, rgb: tuple[float, float, float] | None
    ) -> Gtk.DrawingArea:
        area = Gtk.DrawingArea()
        area.set_size_request(24, 24)
        area.set_valign(Gtk.Align.CENTER)
        area.set_draw_func(self._draw_color_swatch, rgb)
        return area

    def _populate_layers_ui(self):
        if self._manifest:
            self._populate_layer_source_row()

        if self._layers_expander is not None:
            self.layers_group.remove(self._layers_expander)
            self._layers_expander = None

        self._layer_widgets.clear()
        if not self._manifest:
            self.layers_group.set_visible(False)
            return

        # With more than one layer source, the group stays even when the
        # current one is flat: it holds the dropdown the user needs to
        # switch back. A format with no choice at all has nothing to show.
        self.layers_group.set_visible(len(self._layer_source_choices()) > 1)
        self.workflows_group.set_visible(True)
        self._populate_workflow_row()

        source = self._get_layer_source()
        is_color_source = source is LayerSource.COLORS
        layer_infos = (
            []
            if source is LayerSource.FLAT
            else (
                self._manifest.color_layers
                if is_color_source
                else self._manifest.layers
            )
        )
        if not layer_infos:
            return

        expander = Adw.ExpanderRow(title=_("Select Layers"), expanded=True)
        self.layers_group.add(expander)
        self._layers_expander = expander

        for layer_info in layer_infos:
            row = Adw.ActionRow(title=layer_info.name)

            count = layer_info.feature_count
            is_empty = count is not None and count == 0

            # Configure row subtitle based on content
            if is_empty:
                row.set_subtitle(_("Layer is empty"))
                row.set_sensitive(False)
            elif count is not None:
                row.set_subtitle(_("Layer with {n} vectors").format(n=count))

            if is_color_source:
                row.add_prefix(self._make_color_swatch(layer_info.color))

            switch = Gtk.Switch(
                active=not is_empty and layer_info.default_active,
                valign=Gtk.Align.CENTER,
            )
            switch.set_sensitive(not is_empty)
            switch.connect(
                "notify::active", self._on_layer_switch_toggled, switch
            )

            row.add_suffix(switch)
            row.set_activatable_widget(switch)
            expander.add_row(row)

            self._layer_widgets[switch] = layer_info.id

    def _populate_layer_source_row(self):
        """Offer exactly the layer sources this importer supports.

        The row is filled once, when the dialog opens, so the remembered
        choice is applied then. Repopulating the layer list must not
        reselect, or a choice the user just made would be overwritten by
        the one still stored in the config.
        """
        if self._layer_source_row_filled:
            return
        self._layer_source_row_filled = True
        # Seeding must not look like a user choice. Filling the row and
        # selecting emit the row's own signals, and the handler behind
        # them would otherwise write the seeded value back to the config
        # as if the user had picked it.
        was_updating = self._in_update
        self._in_update = True
        try:
            choices = self._layer_source_choices()
            self.layer_source_row.set_visible(len(choices) > 1)
            self._layer_source_model.splice(
                0,
                self._layer_source_model.get_n_items(),
                [_LAYER_SOURCE_LABELS[s] for s in choices],
            )
            remembered = get_context().config.import_layer_source
            selected = (
                choices.index(remembered) if remembered in choices else 0
            )
            self.layer_source_row.set_selected(selected)
        finally:
            self._in_update = was_updating

    def _on_layer_switch_toggled(self, switch, *args):
        """Keep at least one layer on, so an import is never empty.

        Switching the last selected layer off would import nothing at
        all, which is never what the user wants from the Import button.
        """
        if not switch.get_active() and not self._get_active_layer_ids():
            switch.handler_block_by_func(self._on_layer_switch_toggled)
            try:
                switch.set_active(True)
            finally:
                switch.handler_unblock_by_func(self._on_layer_switch_toggled)
            return
        self._schedule_preview_update()

    def _get_active_layer_ids(self) -> list[str] | None:
        if not self._layer_widgets:
            return None
        return [
            lid for w, lid in self._layer_widgets.items() if w.get_active()
        ]

    def _get_layer_import_mode(self) -> LayerImportMode:
        if self._get_target_workflow_uid() is None:
            return LayerImportMode.NEW_WORKFLOWS
        return LayerImportMode.MAP_TO_EXISTING

    def _get_target_workflow_uid(self) -> str | None:
        idx = self.workflow_row.get_selected()
        if 0 <= idx < len(self._workflow_uids):
            return self._workflow_uids[idx]
        return None

    @staticmethod
    def _step_type_of_color(color: str) -> str | None:
        """The step class the user's colour rules give a colour.

        Phase 5 builds the steps and needs this to build the right one;
        the rules are application state, so the dialog supplies the
        lookup rather than the importer reaching for it.
        """
        preset = get_color_preset_mgr().get_preset(color)
        return preset.step_type if preset is not None else None

    def _run_order_index(self, run_order: RunOrder) -> int:
        """The row index of the workflow class that performs *run_order*."""
        for index, workflow_cls in enumerate(self._run_order_workflows):
            if workflow_cls.RUN_ORDER is run_order:
                return index
        return 0

    def _get_run_order(self) -> RunOrder:
        """The order the import's workflow runs its work in.

        The spec always carries one. When the import is merged into an
        existing workflow this is not what governs the run -- that
        workflow runs in its own order -- but the spec still records the
        row's state, so re-opening the dialog shows what the user chose.
        """
        index = self.run_order_row.get_selected()
        if 0 <= index < len(self._run_order_workflows):
            run_order = self._run_order_workflows[index].RUN_ORDER
            if run_order is not None:
                return run_order
        return RunOrder.LAYER_BY_LAYER

    def _populate_workflow_row(self) -> None:
        """Offer "New Workflow" and the document's existing workflows.

        A remembered workflow that a rename or delete has since removed
        is simply absent, and the import then creates its own.
        """
        workflows = self.editor.doc.workflows
        self._workflow_uids = [None] + [wf.uid for wf in workflows]
        self._workflow_model.splice(
            0,
            self._workflow_model.get_n_items(),
            [_("New Workflow")] + [wf.name for wf in workflows],
        )
        self.workflow_row.set_visible(True)
        self._update_run_order_visibility()

    def _get_current_spec(self) -> ImportSpec:
        """
        Constructs an ImportSpec from the current UI control values.
        """
        ppi = self.dpi_row.get_value()
        mode_now = self._get_import_mode()
        vectorization: VectorizationSpec
        if (
            ImporterFeature.DIRECT_VECTOR in self.features
            and mode_now is _ImportMode.VECTOR
        ):
            vectorization = PassthroughSpec(
                layer_source=self._get_layer_source(),
                flatten_z=self.flatten_z_switch.get_active(),
                repair_outlines=self.repair_switch.get_active(),
                repair_tolerance_mm=self._repair_tolerance_mm(),
                ppi=ppi,
            )
        elif mode_now is _ImportMode.WHOLE_IMAGE:
            vectorization = TraceSpec(
                threshold=1.0,
                auto_threshold=False,
                invert=False,
                ppi=ppi,
            )
        else:
            vectorization = TraceSpec(
                threshold=self.threshold_adjustment.get_value(),
                auto_threshold=self.auto_threshold_switch.get_active(),
                invert=self.invert_switch.get_active(),
                ppi=ppi,
            )
        return ImportSpec(
            vectorization=vectorization,
            active_layer_ids=self._get_active_layer_ids(),
            layer_import_mode=self._get_layer_import_mode(),
            target_workflow_uid=self._get_target_workflow_uid(),
            run_order=self._get_run_order(),
            step_type_of_color=self._step_type_of_color,
        )

    def _apply_spec_to_widgets(self, spec: ImportSpec):
        self._in_update = True
        vectorization = spec.vectorization
        try:
            can_vector = ImporterFeature.DIRECT_VECTOR in self.features

            if isinstance(vectorization, PassthroughSpec):
                if can_vector:
                    self._set_import_mode(_ImportMode.VECTOR)
                choices = self._layer_source_choices()
                if vectorization.layer_source in choices:
                    self.layer_source_row.set_selected(
                        choices.index(vectorization.layer_source)
                    )
                if spec.active_layer_ids:
                    for w, lid in self._layer_widgets.items():
                        w.set_active(lid in spec.active_layer_ids)
                uids = self._workflow_uids
                target = spec.target_workflow_uid
                if target in uids:
                    self.workflow_row.set_selected(uids.index(target))
                else:
                    self.workflow_row.set_selected(0)
                self.run_order_row.set_selected(
                    self._run_order_index(
                        get_context().config.import_run_order
                    )
                )
                self._update_run_order_visibility()
                self.flatten_z_switch.set_active(vectorization.flatten_z)
                self.repair_switch.set_active(vectorization.repair_outlines)
                if vectorization.repair_tolerance_mm is not None:
                    self.repair_tolerance_row.set_value(
                        vectorization.repair_tolerance_mm
                    )
                self.repair_tolerance_row.set_sensitive(
                    vectorization.repair_outlines
                )
            elif isinstance(vectorization, TraceSpec):
                whole = (
                    vectorization.threshold >= 1.0
                    and not vectorization.auto_threshold
                )
                self._set_import_mode(
                    _ImportMode.WHOLE_IMAGE if whole else _ImportMode.TRACE
                )
                if not whole:
                    self.auto_threshold_switch.set_active(
                        vectorization.auto_threshold
                    )
                    self.threshold_adjustment.set_value(
                        vectorization.threshold
                    )
                self.invert_switch.set_active(vectorization.invert)

            self.dpi_row.set_value(vectorization.ppi)
        finally:
            self._in_update = False

        self._on_import_mode_toggled(None)
        self._schedule_preview_update()

    def _schedule_preview_update(self, *args):
        if self._in_update:
            return
        logger.debug("Scheduling preview update")
        self.status_spinner.start()
        self.import_button.set_sensitive(False)

        # Dispatch task to TaskManager using FileCmd
        self.editor.task_manager.add_coroutine(
            self._update_preview_task, key="import-preview"
        )

    async def _update_preview_task(self, ctx):
        """
        Async task that calls the backend to generate the preview.
        """
        if not self._file_bytes:
            return

        spec = self._get_current_spec()
        ctx.set_message(_("Generating preview..."))

        result = await self.editor.file.generate_preview(
            self._file_bytes,
            self.file_path.name,
            self.mime_type,
            spec,
            PREVIEW_RENDER_SIZE_PX,
        )

        self.editor.task_manager.schedule_on_main_thread(
            self._update_ui_with_preview, result
        )

    def _update_ui_with_preview(self, result: PreviewResult | None):
        """Updates the UI with the result of the preview task."""
        self._preview_result = result
        self._background_pixbuf = None

        if result and result.image_bytes:
            try:
                loader = GdkPixbuf.PixbufLoader.new()
                loader.write(result.image_bytes)
                loader.close()
                self._background_pixbuf = loader.get_pixbuf()
            except GLib.Error:
                logger.error("Failed to create pixbuf from preview bytes.")

        self.preview_area.queue_draw()
        self.status_spinner.stop()
        self.import_button.set_sensitive(self._preview_result is not None)

        # Handle warnings/errors
        is_direct_vector = (
            ImporterFeature.DIRECT_VECTOR in self.features
            and self._get_import_mode() is _ImportMode.VECTOR
        )
        failed_generation = (
            self._preview_result is None
            or self._preview_result.payload is None
            or not self._preview_result.payload.items
        )
        can_trace = ImporterFeature.BITMAP_TRACING in self.features
        unreadable = bool(self._manifest and self._manifest.errors)
        # Only show warning if switching to trace mode is possible
        self.warning_banner.set_revealed(
            is_direct_vector
            and failed_generation
            and can_trace
            and not unreadable
        )

    def _draw_checkerboard_background(
        self, ctx: cairo.Context, width: int, height: int
    ):
        """Fills the given context with a light gray checkerboard pattern."""
        CHECKER_SIZE = 10
        # Create a small surface to hold one tile of the pattern (2x2 checkers)
        tile_surface = cairo.ImageSurface(
            cairo.FORMAT_RGB24, CHECKER_SIZE * 2, CHECKER_SIZE * 2
        )
        tile_ctx = cairo.Context(tile_surface)

        # Color 1 (e.g., light gray)
        tile_ctx.set_source_rgb(0.85, 0.85, 0.85)
        tile_ctx.rectangle(0, 0, CHECKER_SIZE, CHECKER_SIZE)
        tile_ctx.fill()
        tile_ctx.rectangle(
            CHECKER_SIZE, CHECKER_SIZE, CHECKER_SIZE, CHECKER_SIZE
        )
        tile_ctx.fill()

        # Color 2 (e.g., slightly darker gray)
        tile_ctx.set_source_rgb(0.78, 0.78, 0.78)
        tile_ctx.rectangle(CHECKER_SIZE, 0, CHECKER_SIZE, CHECKER_SIZE)
        tile_ctx.fill()
        tile_ctx.rectangle(0, CHECKER_SIZE, CHECKER_SIZE, CHECKER_SIZE)
        tile_ctx.fill()

        pattern = cairo.SurfacePattern(tile_surface)
        pattern.set_extend(cairo.EXTEND_REPEAT)
        ctx.set_source(pattern)
        ctx.paint()

    def _on_draw_preview(
        self, area: Gtk.DrawingArea, ctx: cairo.Context, w: int, h: int
    ):
        """
        Draws the preview using the authoritative frame of reference and
        pre-calculated transforms provided by the backend. This method
        contains no format-specific logic.
        """
        self._draw_checkerboard_background(ctx, w, h)

        if (
            not self._preview_result
            or not self._background_pixbuf
            or not self._preview_result.parse_result
            or not self._preview_result.payload
        ):
            return

        parse_result = self._preview_result.parse_result
        payload = self._preview_result.payload

        # The backend MUST provide the frame and background transform.
        assert parse_result.world_frame_of_reference is not None
        assert parse_result.background_world_transform is not None

        # --- 1. Establish the World-to-Canvas Transform ---
        frame_x, frame_y, frame_w, frame_h = (
            parse_result.world_frame_of_reference
        )
        if frame_w <= 1e-9 or frame_h <= 1e-9:
            return

        margin = 20
        view_w, view_h = w - 2 * margin, h - 2 * margin
        if view_w <= 0 or view_h <= 0:
            return

        scale = min(view_w / frame_w, view_h / frame_h)

        # This matrix maps the Y-Up world space to the Y-Down canvas space,
        # centering the world frame in the drawing area.
        world_to_canvas = (
            Matrix.translation(w / 2, h / 2)
            @ Matrix.scale(scale, -scale)
            @ Matrix.translation(
                -(frame_x + frame_w / 2), -(frame_y + frame_h / 2)
            )
        )

        # --- 2. Draw the Background Image ---
        ctx.save()

        # The background's transform maps a 1x1 unit square to its place
        # in the Y-Up world. We compose it with the master transform to get
        # its final position on the Y-Down canvas.
        final_bg_transform = (
            world_to_canvas @ parse_result.background_world_transform
        )

        # The transform positions a 1x1 unit square. We need to find the
        # top-left corner and the size on the canvas.
        top_left = final_bg_transform.transform_point((0, 1))
        top_right = final_bg_transform.transform_point((1, 1))
        bottom_left = final_bg_transform.transform_point((0, 0))

        canvas_w = top_right[0] - top_left[0]
        canvas_h = bottom_left[1] - top_left[1]

        # Draw the pixbuf directly into its calculated canvas rectangle.
        ctx.translate(top_left[0], top_left[1])
        ctx.scale(
            canvas_w / self._background_pixbuf.get_width(),
            canvas_h / self._background_pixbuf.get_height(),
        )
        Gdk.cairo_set_source_pixbuf(ctx, self._background_pixbuf, 0, 0)
        ctx.paint()
        ctx.restore()

        # --- 3. Draw Vector Overlays ---
        ctx.save()
        # Set the master transform for all vector drawing.
        ctx.transform(cairo.Matrix(*world_to_canvas.for_cairo()))

        # Compute constant pixel line width using the uniform
        # world_to_canvas transform only, before any per-item
        # transforms that may be non-uniform.
        px, _ = ctx.device_to_user_distance(1.5, 0)
        constant_line_width = abs(px)

        colors = self._layer_colors(payload)

        def draw_item(
            item: DocItem, color: tuple[float, float, float] | None = None
        ):
            if color is None and isinstance(item, WorkPiece):
                color = colors.get(self._layer_of(item))
            if isinstance(item, WorkPiece) and item.boundaries:
                ctx.save()
                # Transform boundaries into world space manually so
                # we avoid putting the item's potentially non-uniform
                # transform on the context, which would distort the
                # stroke width.
                world_geo = item.boundaries.copy()
                world_geo.transform(item.get_world_transform())
                ctx.set_line_width(constant_line_width)
                if color is not None:
                    ctx.set_source_rgb(*color)
                else:
                    # Blue for layers without a color (or merged items)
                    ctx.set_source_rgb(0.1, 0.5, 1.0)
                ctx.new_path()
                geometry_to_cairo(world_geo, ctx)
                ctx.stroke()
                ctx.restore()
            elif isinstance(item, Group):
                for child in item.children:
                    draw_item(child, color)

        for item in payload.items:
            draw_item(item)
        ctx.restore()

    @staticmethod
    def _layer_colors(
        payload: ImportPayload,
    ) -> dict[str | None, tuple[float, float, float]]:
        """The colour of each source layer, for drawing its parts.

        The colour is the one the layer contributes to the document, so a
        part in the preview looks like the step it will become.
        """
        colors: dict[str | None, tuple[float, float, float]] = {}
        for info in payload.source_layers:
            rgb = ImportDialog._hex_to_rgb(info.color)
            if rgb is not None:
                colors[info.layer_id] = rgb
        return colors

    @staticmethod
    def _layer_of(workpiece: WorkPiece) -> str | None:
        """The source layer a part came from."""
        segment = workpiece.source_segment
        return segment.layer_id if segment is not None else None

    @staticmethod
    def _hex_to_rgb(
        color: str | None,
    ) -> tuple[float, float, float] | None:
        """Converts a '#rrggbb' hex string to an RGB 0-1 tuple."""
        if not color:
            return None
        try:
            value = color.lstrip("#")
            r = int(value[0:2], 16) / 255.0
            g = int(value[2:4], 16) / 255.0
            b = int(value[4:6], 16) / 255.0
            return r, g, b
        except (ValueError, IndexError):
            return None

    def _on_import_clicked(self, button):
        final_spec = self._get_current_spec()
        logger.debug(f"_on_import_clicked: {final_spec}")
        self.response.send(
            self,
            response_id="import",
            spec=final_spec,
        )
        self.close()

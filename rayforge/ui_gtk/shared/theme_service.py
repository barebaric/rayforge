"""
Shared theme colour service.

Owns the single source of truth for the domain colours that both the 2D
and 3D canvases need: the base ``ColorSet`` (``OPS_COLOR_SPEC``), the
per-laser colour sets, and the per-workflow colour sets.  It binds to one
GTK widget (the main window), resolves the theme colours through that
widget's style context, and re-resolves lazily when the theme, machine,
or document changes.

The service is exposed as a lazy ``RayforgeContext.theme`` property so
GTK is never imported eagerly in headless/worker processes.
"""

import logging
from typing import TYPE_CHECKING, Optional

from ...core.color import OPS_COLOR_SPEC, ColorSet, hex_to_rgba
from ...core.step import Step
from ...core.workflow import Workflow
from ...image.util.srgb import create_lut_from_color
from ...machine.models.colors import OpsColorSet
from ...machine.models.laser import LaserHead
from .color_lut_provider import ColorLutProvider
from .gtk_color import GtkColorResolver

if TYPE_CHECKING:
    from gi.repository import Gtk

    from ...core.doc import Doc
    from ...machine.models.machine import Machine

logger = logging.getLogger(__name__)


class ThemeColorService:
    """
    Resolves and caches the shared domain colours for all canvases.

    Base ``ColorSet``, per-laser colour sets, and per-workflow colour
    sets are each resolved exactly once per theme change, keyed by a single
    dirty flag.  Both canvases read through this service so laser paths
    and textures stay identical.
    """

    def __init__(self):
        self._widget: Gtk.Widget | None = None
        self._machine: Machine | None = None
        self._doc: Doc | None = None

        self._dirty = True
        self._color_set: ColorSet | None = None
        self._laser_color_sets: dict[str, ColorSet] = {}
        self._workflow_color_sets: dict[str, ColorSet] = {}
        self._step_color_sets: dict[str, ColorSet] = {}
        self._lut_provider: ColorLutProvider | None = None

    def bind(self, widget: "Gtk.Widget"):
        """
        Bind the service to a widget and start reacting to theme changes.

        The widget's style context is representative of the whole window;
        both canvases are descendants of the bound widget.
        """
        if self._widget is widget:
            return
        self._widget = widget
        widget.connect("notify::style", self._on_style_changed)
        self.mark_dirty()

    def set_machine(self, machine: Optional["Machine"]):
        """Set the machine whose lasers colour the laser paths."""
        if machine is self._machine:
            return
        if self._machine is not None:
            self._machine.changed.disconnect(self._on_machine_changed)
        self._machine = machine
        if machine is not None:
            machine.changed.connect(self._on_machine_changed)
        self.mark_dirty()

    def set_doc(self, doc: Optional["Doc"]):
        """Set the document whose workflows colour the workflow paths."""
        if doc is self._doc:
            return
        if self._doc is not None:
            self._doc.descendant_added.disconnect(
                self._on_doc_structure_changed
            )
            self._doc.descendant_removed.disconnect(
                self._on_doc_structure_changed
            )
            self._doc.descendant_updated.disconnect(self._on_doc_updated)
        self._doc = doc
        if doc is not None:
            doc.descendant_added.connect(self._on_doc_structure_changed)
            doc.descendant_removed.connect(self._on_doc_structure_changed)
            doc.descendant_updated.connect(self._on_doc_updated)
        self.mark_dirty()

    def _on_style_changed(self, widget, gparam):
        self.mark_dirty()

    def _on_machine_changed(self, machine):
        self.mark_dirty()

    def _on_doc_updated(self, *args, **kwargs):
        self.mark_dirty()

    def _on_doc_structure_changed(self, sender, *, origin=None, **kwargs):
        """Invalidate when a workflow or a step is added or removed.

        A workflow contributes its own colour set and a step may add one
        of its own, so both change the sets this service caches. Parts
        and stock do not, and are ignored.
        """
        if isinstance(origin, (Workflow, Step)):
            self.mark_dirty()

    def mark_dirty(self):
        """Mark all cached colours as stale."""
        self._dirty = True
        self._lut_provider = None

    @property
    def dirty(self) -> bool:
        """True if cached colours need re-resolving."""
        return self._dirty

    @property
    def color_set(self) -> ColorSet | None:
        """The resolved base theme ColorSet."""
        self._refresh_if_dirty()
        return self._color_set

    @property
    def laser_color_sets(self) -> dict[str, ColorSet]:
        """Per-laser colour sets keyed by laser UID."""
        self._refresh_if_dirty()
        return self._laser_color_sets

    @property
    def workflow_color_sets(self) -> dict[str, ColorSet]:
        """Per-workflow colour sets keyed by workflow UID.

        Kept under the historical name: the render contexts and the
        Rust consumers index colour sets by the span marker uid, which
        is the workflow's.
        """
        self._refresh_if_dirty()
        return self._workflow_color_sets

    @property
    def step_color_sets(self) -> dict[str, ColorSet]:
        """Per-step colour sets keyed by step UID.

        Only steps that name a color of their own appear here; a step
        without one is drawn with its workflow's color, which the
        renderer falls back to.
        """
        self._refresh_if_dirty()
        return self._step_color_sets

    def color_lut_provider(self) -> ColorLutProvider | None:
        """A provider over the current base + laser colour sets."""
        color_set = self.color_set
        if color_set is None:
            return None
        if self._lut_provider is None:
            self._lut_provider = ColorLutProvider(
                color_set, self.laser_color_sets
            )
        return self._lut_provider

    def _refresh_if_dirty(self):
        if not self._dirty:
            return
        if self._widget is None:
            return
        resolver = GtkColorResolver(self._widget)
        self._color_set = resolver.resolve(OPS_COLOR_SPEC)
        self._laser_color_sets = self._resolve_laser_color_sets()
        self._workflow_color_sets = self._resolve_workflow_color_sets()
        self._step_color_sets = self._resolve_step_color_sets()
        self._dirty = False

    def _resolve_laser_color_sets(self) -> dict[str, ColorSet]:
        if self._color_set is None or self._machine is None:
            return {}
        laser_color_sets: dict[str, ColorSet] = {}
        for laser in self._machine.heads:
            if not isinstance(laser, LaserHead):
                continue
            laser_color_set = OpsColorSet.from_laser(laser, self._color_set)
            laser_color_sets[laser.uid] = laser_color_set.to_color_set()
        return laser_color_sets

    def _resolve_workflow_color_sets(self) -> dict[str, ColorSet]:
        if self._color_set is None or self._doc is None:
            return {}
        workflow_color_sets: dict[str, ColorSet] = {}
        for workflow in self._doc.workflows:
            if not workflow.color:
                # An uncolored workflow has no set of its own; its steps
                # carry the colors, and the renderer only reaches this
                # fallback when a step has none either.
                continue
            cut_rgba = hex_to_rgba(workflow.color)
            cut_lut = create_lut_from_color(cut_rgba)
            data = {
                "cut": cut_lut,
                "engrave": cut_lut,
                "travel": self._color_set.get_rgba("travel"),
                "zero_power": self._color_set.get_rgba("zero_power"),
            }
            workflow_color_sets[workflow.uid] = ColorSet(_data=data)
        return workflow_color_sets

    def _resolve_step_color_sets(self) -> dict[str, ColorSet]:
        """Color sets for the steps that name a color of their own.

        A step's color replaces the workflow's for the cut and engrave
        strokes; travel and zero power keep the theme's colors, because
        those describe the machine's motion rather than the operation.
        """
        if self._color_set is None or self._doc is None:
            return {}
        step_color_sets: dict[str, ColorSet] = {}
        for step in self._doc.steps:
            if not step.color:
                continue
            cut_rgba = hex_to_rgba(step.color)
            cut_lut = create_lut_from_color(cut_rgba)
            data = {
                "cut": cut_lut,
                "engrave": cut_lut,
                "travel": self._color_set.get_rgba("travel"),
                "zero_power": self._color_set.get_rgba("zero_power"),
            }
            step_color_sets[step.uid] = ColorSet(_data=data)
        return step_color_sets

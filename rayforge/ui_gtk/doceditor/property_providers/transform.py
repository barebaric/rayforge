import logging
from gettext import gettext as _
from typing import TYPE_CHECKING

from gi.repository import Adw, Gtk

from ....context import get_context
from ....core.group import Group
from ....core.item import DocItem
from ....core.stock import StockItem
from ....core.undo import ChangePropertyCommand
from ....core.workpiece import AnchorMode, WorkPiece
from ....doceditor.transform_cmd import TransformCmd
from ....shared.units.formatter import format_value
from ...icons import get_icon
from ...shared.pref_rows.angle_spin_row import AngleSpinRow
from ...shared.pref_rows.base import SpinRow
from ...shared.pref_rows.length_spin_row import LengthSpinRow
from .base import PropertyProvider

if TYPE_CHECKING:
    from ....doceditor.editor import DocEditor

default_dim = 100, 100
logger = logging.getLogger(__name__)


class TransformPropertyProvider(PropertyProvider):
    """Provides UI for common transformation properties (pos, size, angle)."""

    priority = 10

    def can_handle(self, items: list[DocItem]) -> bool:
        if not items:
            return False
        return all(
            isinstance(item, (WorkPiece, StockItem, Group)) for item in items
        )

    def create_widgets(self) -> list[Gtk.Widget]:
        """Creates the widgets for transform properties once."""
        logger.debug("Creating transform property widgets.")
        self._rows = []
        self._create_position_rows()
        self._create_anchor_row()
        self._create_size_rows()
        self._create_angle_shear_rows()
        return self._rows

    def update_widgets(self, editor: "DocEditor", items: list[DocItem]):
        """Updates the transform widgets with data from the selected items."""
        logger.debug(f"Updating transform widgets for {len(items)} items.")
        self.editor = editor
        self.items = items

        is_multi = len(items) > 1
        machine = get_context().machine

        # Calculate X/Y position in REFERENCE coordinates. For a
        # multi-selection, this is the position of the combined bounding
        # box (the same corner the machine origin refers to), so the spin
        # rows show where the group as a whole sits.
        if machine:
            panel = machine.panel

            if is_multi:
                pos_machine = TransformCmd.get_position_group(items)
            else:
                anchored = self._anchored_workpiece(items[0])
                if anchored is not None:
                    pos_machine = panel.world_point_to_machine(
                        *anchored.get_anchor_world()
                    )
                else:
                    pos_machine = panel.world_item_to_machine(
                        items[0].pos, items[0].size
                    )

            if pos_machine is not None:
                pos_machine_x, pos_machine_y = pos_machine

                # Get reference offset
                # - WCS mode: offset is in MACHINE space, use directly
                # - Workarea mode: offset is in WORLD space, transform to
                #   MACHINE
                if machine.wcs_origin_is_workarea_origin:
                    offset_world = machine.get_reference_offset()
                    offset_machine = panel.world_point_to_machine(
                        offset_world[0], offset_world[1]
                    )
                else:
                    offset_machine = machine.get_reference_offset()[:2]

                pos_ref_x = pos_machine_x - offset_machine[0]
                pos_ref_y = pos_machine_y - offset_machine[1]

                # Update subtitles to indicate the coordinate system. The
                # unit is shown in its own label, not in the subtitle.
                wcs_name = machine.active_wcs
                fmt = _("Relative to {wcs} origin").format(wcs=wcs_name)
                self.x_row.set_subtitle(fmt)
                self.y_row.set_subtitle(fmt)
            else:
                pos_ref_x, pos_ref_y = 0.0, 0.0
        else:
            # Fallback if no machine
            if is_multi:
                ref = TransformCmd.get_position_group(items)
                pos_ref_x, pos_ref_y = ref if ref is not None else (0.0, 0.0)
            else:
                anchored = self._anchored_workpiece(items[0])
                if anchored is not None:
                    pos_ref_x, pos_ref_y = anchored.get_anchor_world()
                else:
                    pos_ref_x, pos_ref_y = items[0].pos
            self.x_row.set_subtitle("")
            self.y_row.set_subtitle("")

        # ── Size (group bbox for multi, per-item for single) ──
        if is_multi:
            size_world = TransformCmd.get_size_group(items) or (0.0, 0.0)
        else:
            size_world = items[0].size

        # ── Angle / Shear (anchor represents group) ──
        if is_multi:
            angle_local = TransformCmd.get_angle_group(items) or 0.0
            shear_local = TransformCmd.get_shear_group(items) or 0.0
        else:
            angle_local = items[0].angle
            shear_local = items[0].shear

        # Use a safe re-entrant pattern for updating widgets
        was_in_update = getattr(self, "_in_update", False)
        self._in_update = True
        try:
            self._update_anchor_row()

            # Use a fixed rounding precision in base units (mm) to
            # prevent float noise. The helpers handle display-side
            # rounding via the unit's precision.
            rnd = 4

            width_rounded = round(size_world[0], rnd)
            height_rounded = round(size_world[1], rnd)
            x_rounded = round(pos_ref_x, rnd)
            y_rounded = round(pos_ref_y, rnd)
            angle_rounded = round(-angle_local, self.angle_row.get_digits())
            shear_rounded = round(shear_local, self.shear_row.get_digits())

            # Check before setting to avoid signal emission loop
            if (
                abs(self.width_row.get_value_in_base_units() - width_rounded)
                > 1e-9
            ):
                logger.debug(f"Setting width UI to {width_rounded}")
                self.width_row.set_value_in_base_units(width_rounded)
            if (
                abs(self.height_row.get_value_in_base_units() - height_rounded)
                > 1e-9
            ):
                logger.debug(f"Setting height UI to {height_rounded}")
                self.height_row.set_value_in_base_units(height_rounded)

            if abs(self.x_row.get_value_in_base_units() - x_rounded) > 1e-9:
                logger.debug(f"Setting X UI to {x_rounded}")
                self.x_row.set_value_in_base_units(x_rounded)

            if abs(self.y_row.get_value_in_base_units() - y_rounded) > 1e-9:
                logger.debug(f"Setting Y UI to {y_rounded}")
                self.y_row.set_value_in_base_units(y_rounded)

            if abs(self.angle_row.get_value() - angle_rounded) > 1e-9:
                logger.debug(f"Setting angle UI to {angle_rounded}")
                self.angle_row.set_value(angle_rounded)
            if abs(self.shear_row.get_value() - shear_rounded) > 1e-9:
                logger.debug(f"Setting shear UI to {shear_rounded}")
                self.shear_row.set_value(shear_rounded)
        finally:
            self._in_update = was_in_update

        self._update_row_visibility_and_details()

    def _create_position_rows(self):
        # X Position Entry
        self.x_row = LengthSpinRow(
            _("X Position"),
            _("Zero is on the left side"),
            lower=-10000,
            upper=10000,
        )
        self.x_row.value_changed.connect(self._on_x_changed)

        # X Reset Button
        self.reset_x_button = self._create_reset_button(
            _("Reset X position to 0"), self._on_reset_x_clicked
        )
        self.x_row.add_suffix(self.reset_x_button)

        # Y Position Entry
        self.y_row = LengthSpinRow(
            _("Y Position"),
            lower=-10000,
            upper=10000,
        )
        self.y_row.value_changed.connect(self._on_y_changed)

        self.reset_y_button = self._create_reset_button(
            _("Reset Y position to 0"), self._on_reset_y_clicked
        )
        self.y_row.add_suffix(self.reset_y_button)

        self._rows.extend([self.x_row, self.y_row])

    def _create_anchor_row(self):
        self._anchor_choices: list[AnchorMode] = []
        self.anchor_row = Adw.ComboRow(title=_("Position relative to"))
        self._anchor_handler_id = self.anchor_row.connect(
            "notify::selected", self._on_anchor_mode_changed
        )
        self._anchor_store = Gtk.StringList()
        self.anchor_row.set_model(self._anchor_store)
        self.anchor_row.set_visible(False)
        self._rows.append(self.anchor_row)

    def _create_size_rows(self):
        # Fixed Ratio Switch
        self.fixed_ratio_switch = Adw.SwitchRow(
            title=_("Fixed Ratio"), active=True
        )
        self.fixed_ratio_switch.connect(
            "notify::active", self._on_fixed_ratio_toggled
        )

        # Width Entry
        self.width_row = LengthSpinRow(
            _("Width"),
            lower=1,
            upper=10000,
        )
        self.width_row.value_changed.connect(self._on_width_changed)

        # Height Entry
        self.height_row = LengthSpinRow(
            _("Height"),
            lower=1,
            upper=10000,
        )
        self.height_row.value_changed.connect(self._on_height_changed)

        # Reset Buttons
        self.reset_width_button = self._create_reset_button(
            _("Reset to natural width"),
            lambda btn: self._on_reset_dimension_clicked(btn, "width"),
        )
        self.width_row.add_suffix(self.reset_width_button)

        self.reset_height_button = self._create_reset_button(
            _("Reset to natural height"),
            lambda btn: self._on_reset_dimension_clicked(btn, "height"),
        )
        self.height_row.add_suffix(self.reset_height_button)

        self.reset_aspect_button = self._create_reset_button(
            _("Reset to natural aspect ratio"), self._on_reset_aspect_clicked
        )
        self.fixed_ratio_switch.add_suffix(self.reset_aspect_button)

        self._rows.extend(
            [self.fixed_ratio_switch, self.width_row, self.height_row]
        )

    def _create_angle_shear_rows(self):
        # Angle Entry
        self.angle_row = AngleSpinRow(
            _("Angle"),
            _("Clockwise is positive"),
            digits=2,
        )
        self.angle_row.value_changed.connect(self._on_angle_changed)

        # Shear Entry
        self.shear_row = SpinRow(
            _("Shear"),
            _("Horizontal shear angle"),
            lower=-85,
            upper=85,
            digits=2,
        )
        self.shear_row.value_changed.connect(self._on_shear_changed)

        # Reset Buttons
        self.reset_angle_button = self._create_reset_button(
            _("Reset angle to 0°"), self._on_reset_angle_clicked
        )
        self.angle_row.add_suffix(self.reset_angle_button)

        self.reset_shear_button = self._create_reset_button(
            _("Reset shear to 0°"), self._on_reset_shear_clicked
        )
        self.shear_row.add_suffix(self.reset_shear_button)

        self._rows.extend([self.angle_row, self.shear_row])

    def _update_row_visibility_and_details(self):
        item = self.items[0]
        size_capable = (WorkPiece, StockItem, Group)
        all_have_size = bool(self.items) and all(
            isinstance(i, size_capable) for i in self.items
        )
        is_single_item_with_size = len(self.items) == 1 and all_have_size

        self.fixed_ratio_switch.set_sensitive(all_have_size)
        self.reset_width_button.set_sensitive(is_single_item_with_size)
        self.reset_height_button.set_sensitive(is_single_item_with_size)
        self.reset_aspect_button.set_sensitive(is_single_item_with_size)
        self.shear_row.set_visible(not isinstance(item, Group))

        if is_single_item_with_size:
            natural_width, natural_height = None, None

            if isinstance(item, (WorkPiece, StockItem)):
                machine = get_context().machine
                if machine:
                    __, __, wa_w, wa_h = machine.work_area
                    bounds = (wa_w, wa_h)
                else:
                    bounds = default_dim
                natural_width, natural_height = item.get_default_size(*bounds)
            elif item.natural_size:
                natural_width, natural_height = item.natural_size

            if natural_width is not None and natural_height is not None:
                self.width_row.set_subtitle(
                    _("Natural: {val}").format(
                        val=format_value(natural_width, "length")
                    )
                )
                self.height_row.set_subtitle(
                    _("Natural: {val}").format(
                        val=format_value(natural_height, "length")
                    )
                )
            else:
                self.width_row.set_subtitle("")
                self.height_row.set_subtitle("")
        else:
            self.width_row.set_subtitle("")
            self.height_row.set_subtitle("")

    def _create_reset_button(self, tooltip_text, on_clicked):
        icon = get_icon("undo-symbolic")
        button = Gtk.Button()
        button.set_child(icon)
        button.set_valign(Gtk.Align.CENTER)
        button.set_tooltip_text(tooltip_text)
        button.connect("clicked", on_clicked)
        return button

    @staticmethod
    def _anchored_workpiece(item: DocItem) -> WorkPiece | None:
        """
        The item as a workpiece whose X/Y position refers to its anchor
        point rather than the bounding box corner, or None.
        """
        if (
            isinstance(item, WorkPiece)
            and item.anchor_mode is not AnchorMode.CORNER
        ):
            return item
        return None

    def _update_anchor_row(self):
        """
        Rebuilds the anchor mode choices for the selected workpiece. The
        reference point choice is only offered when the geometry provider
        declares one.
        """
        item = self.items[0] if len(self.items) == 1 else None
        if not isinstance(item, WorkPiece):
            self.anchor_row.set_visible(False)
            self._anchor_choices = []
            return

        choices = [AnchorMode.CORNER, AnchorMode.CENTER]
        if item.has_reference_point():
            choices.append(AnchorMode.REFERENCE)
        self._anchor_choices = choices

        store = self._anchor_store
        mode = item.anchor_mode
        index = choices.index(mode) if mode in choices else 0
        # The selection notification must not run while the choices are
        # being replaced; GTK segfaults on re-entrant model updates.
        with self.anchor_row.handler_block(self._anchor_handler_id):
            store.splice(0, store.get_n_items(), [m.label() for m in choices])
            self.anchor_row.set_selected(index)
        self.anchor_row.set_visible(True)

    def _on_anchor_mode_changed(self, row, pspec):
        logger.debug("_on_anchor_mode_changed called.")
        if self._in_update or not self.items:
            return
        item = self.items[0]
        if not isinstance(item, WorkPiece):
            return
        index = row.get_selected()
        if index < 0 or index >= len(self._anchor_choices):
            return
        new_mode = self._anchor_choices[index]
        if new_mode is item.anchor_mode:
            return

        history = self.editor.history_manager
        with history.transaction(_("Change position origin")) as t:
            cmd = ChangePropertyCommand(
                target=item,
                property_name="anchor_mode",
                new_value=new_mode,
                old_value=item.anchor_mode,
            )
            t.execute(cmd)

        self.update_widgets(self.editor, self.items)

    def _set_single_position(self, x_machine: float, y_machine: float):
        """
        Positions the single selected item, honoring its anchor mode:
        non-corner anchor modes move the anchor point to the target
        instead of the bounding box corner.
        """
        item = self.items[0]
        anchored = self._anchored_workpiece(item)
        if anchored is not None:
            self.editor.transform.set_position_at_anchor(
                anchored, x_machine, y_machine
            )
        else:
            self.editor.transform.set_position(
                self.items, x_machine, y_machine
            )

    def _on_width_changed(self, _row):
        logger.debug(f"_on_width_changed called. _in_update={self._in_update}")
        if self._in_update or not self.items:
            return
        self._in_update = True
        try:
            new_width_from_ui = self.width_row.get_value_in_base_units()
            if new_width_from_ui is None:
                logger.debug("Width change ignored, no value from UI.")
                return

            logger.debug(f"Handling width change to {new_width_from_ui}")

            if len(self.items) > 1:
                self.editor.transform.set_size_group(
                    self.items,
                    width=new_width_from_ui,
                    height=None,
                    fixed_ratio=self.fixed_ratio_switch.get_active(),
                )
            else:
                self.editor.transform.set_size(
                    items=self.items,
                    width=new_width_from_ui,
                    height=None,
                    fixed_ratio=self.fixed_ratio_switch.get_active(),
                )
        finally:
            self._in_update = False
            logger.debug("_on_width_changed finished.")

    def _on_height_changed(self, _row):
        logger.debug(
            f"_on_height_changed called. _in_update={self._in_update}"
        )
        if self._in_update or not self.items:
            return
        self._in_update = True
        try:
            new_height_from_ui = self.height_row.get_value_in_base_units()
            if new_height_from_ui is None:
                logger.debug("Height change ignored, no value from UI.")
                return

            logger.debug(f"Handling height change to {new_height_from_ui}")

            if len(self.items) > 1:
                self.editor.transform.set_size_group(
                    self.items,
                    height=new_height_from_ui,
                    fixed_ratio=self.fixed_ratio_switch.get_active(),
                )
            else:
                self.editor.transform.set_size(
                    items=self.items,
                    height=new_height_from_ui,
                    fixed_ratio=self.fixed_ratio_switch.get_active(),
                )
        finally:
            self._in_update = False
            logger.debug("_on_height_changed finished.")

    def _on_x_changed(self, _row):
        logger.debug(f"_on_x_changed called. _in_update={self._in_update}")
        if self._in_update or not self.items:
            return
        self._in_update = True
        try:
            new_x_wcs = self.x_row.get_value_in_base_units()
            if new_x_wcs is None:
                logger.debug("X change ignored, no value from UI.")
                return

            # Convert reference coordinates to machine coordinates
            machine = get_context().machine
            if machine:
                if machine.wcs_origin_is_workarea_origin:
                    # Workarea mode: offset is in WORLD space, transform it
                    offset_world = machine.get_reference_offset()
                    offset_machine = machine.panel.world_point_to_machine(
                        offset_world[0], offset_world[1]
                    )
                else:
                    # WCS mode: offset is already in MACHINE space
                    offset_machine = machine.get_reference_offset()[:2]
            else:
                offset_machine = (0.0, 0.0)
            new_x_machine = new_x_wcs + offset_machine[0]
            current_y_wcs = self.y_row.get_value_in_base_units()
            current_y_machine = current_y_wcs + offset_machine[1]

            logger.debug(f"Handling X change to {new_x_machine} (machine)")
            if len(self.items) > 1:
                self.editor.transform.set_position_group(
                    self.items, new_x_machine, current_y_machine
                )
            else:
                self._set_single_position(new_x_machine, current_y_machine)
        finally:
            self._in_update = False
            logger.debug("_on_x_changed finished.")

    def _on_y_changed(self, _row):
        logger.debug(f"_on_y_changed called. _in_update={self._in_update}")
        if self._in_update or not self.items:
            return
        self._in_update = True
        try:
            new_y_wcs = self.y_row.get_value_in_base_units()
            if new_y_wcs is None:
                logger.debug("Y change ignored, no value from UI.")
                return

            # Convert reference coordinates to machine coordinates
            machine = get_context().machine
            if machine:
                if machine.wcs_origin_is_workarea_origin:
                    # Workarea mode: offset is in WORLD space, transform it
                    offset_world = machine.get_reference_offset()
                    offset_machine = machine.panel.world_point_to_machine(
                        offset_world[0], offset_world[1]
                    )
                else:
                    # WCS mode: offset is already in MACHINE space
                    offset_machine = machine.get_reference_offset()[:2]
            else:
                offset_machine = (0.0, 0.0)
            new_y_machine = new_y_wcs + offset_machine[1]
            current_x_wcs = self.x_row.get_value_in_base_units()
            current_x_machine = current_x_wcs + offset_machine[0]

            logger.debug(f"Handling Y change to {new_y_machine} (machine)")
            if len(self.items) > 1:
                self.editor.transform.set_position_group(
                    self.items, current_x_machine, new_y_machine
                )
            else:
                self._set_single_position(current_x_machine, new_y_machine)
        finally:
            self._in_update = False
            logger.debug("_on_y_changed finished.")

    def _on_angle_changed(self, spin_row):
        logger.debug(f"_on_angle_changed called. _in_update={self._in_update}")
        if self._in_update or not self.items:
            return
        self._in_update = True
        try:
            new_angle_from_ui = spin_row.get_value()
            new_angle = -new_angle_from_ui
            logger.debug(f"Handling angle change to {new_angle}")

            if len(self.items) > 1:
                self.editor.transform.set_angle_group(self.items, new_angle)
            else:
                self.editor.transform.set_angle(self.items, new_angle)
        finally:
            self._in_update = False
            logger.debug("_on_angle_changed finished.")

    def _on_shear_changed(self, spin_row):
        logger.debug(f"_on_shear_changed called. _in_update={self._in_update}")
        if self._in_update or not self.items:
            return
        self._in_update = True
        try:
            new_shear_from_ui = spin_row.get_value()
            logger.debug(f"Handling shear change to {new_shear_from_ui}")

            if len(self.items) > 1:
                self.editor.transform.set_shear_group(
                    self.items, new_shear_from_ui
                )
            else:
                self.editor.transform.set_shear(self.items, new_shear_from_ui)
        finally:
            self._in_update = False
            logger.debug("_on_shear_changed finished.")

    def _on_fixed_ratio_toggled(self, switch_row, GParamSpec):
        is_ratio_lockable = self.items and isinstance(
            self.items[0], (WorkPiece, StockItem, Group)
        )
        if not is_ratio_lockable:
            switch_row.set_sensitive(False)
        else:
            switch_row.set_sensitive(True)

    def _on_reset_aspect_clicked(self, button):
        if not self.items:
            return

        # Simple logic: reset height based on current width and natural aspect
        items_to_resize = []
        sizes_to_set = []

        for item in self.items:
            if not isinstance(item, (WorkPiece, StockItem, Group)):
                continue

            current_width = item.size[0]

            default_aspect = None
            if isinstance(item, (WorkPiece, StockItem)):
                default_aspect = item.get_natural_aspect_ratio()
            elif item.natural_size:
                nw, nh = item.natural_size
                default_aspect = nw / nh if nh > 0 else None

            if default_aspect and default_aspect > 0:
                new_height = current_width / default_aspect
                items_to_resize.append(item)
                sizes_to_set.append((current_width, new_height))

        if items_to_resize:
            self.editor.transform.set_size(
                items=items_to_resize,
                sizes=sizes_to_set,
            )

    def _on_reset_dimension_clicked(self, button, dimension_to_reset: str):
        if not self.items:
            return

        items_to_resize = []
        sizes_to_set = []

        for item in self.items:
            if not isinstance(item, (WorkPiece, StockItem, Group)):
                continue

            natural_width, natural_height = item.natural_size
            current_width, current_height = item.size

            new_width = current_width
            new_height = current_height

            if dimension_to_reset == "width":
                new_width = natural_width
                if self.fixed_ratio_switch.get_active():
                    # Recalculate height to match new width + current aspect
                    current_aspect = item.get_current_aspect_ratio()
                    if current_aspect:
                        new_height = new_width / current_aspect
            else:
                new_height = natural_height
                if self.fixed_ratio_switch.get_active():
                    current_aspect = item.get_current_aspect_ratio()
                    if current_aspect:
                        new_width = new_height * current_aspect

            if (new_width, new_height) != item.size:
                items_to_resize.append(item)
                sizes_to_set.append((new_width, new_height))

        if items_to_resize:
            self.editor.transform.set_size(
                items=items_to_resize,
                sizes=sizes_to_set,
            )

    def _on_reset_angle_clicked(self, button):
        if not self.items:
            return
        if len(self.items) > 1:
            self.editor.transform.reset_angle_group(self.items)
        else:
            items_to_reset = [item for item in self.items if item.angle != 0.0]
            if items_to_reset:
                self.editor.transform.set_angle(items_to_reset, 0.0)

    def _on_reset_shear_clicked(self, button):
        if not self.items:
            return
        if len(self.items) > 1:
            self.editor.transform.reset_shear_group(self.items)
        else:
            items_to_reset = [item for item in self.items if item.shear != 0.0]
            if items_to_reset:
                self.editor.transform.set_shear(items_to_reset, 0.0)

    def _on_reset_x_clicked(self, button):
        if not self.items:
            return

        # Reset to coordinate origin (X=0 in reference coordinates)
        machine = get_context().machine
        if machine:
            if machine.wcs_origin_is_workarea_origin:
                # Workarea mode: offset is in WORLD space, transform it
                offset_world = machine.get_reference_offset()
                offset_machine = machine.panel.world_point_to_machine(
                    offset_world[0], offset_world[1]
                )
            else:
                # WCS mode: offset is already in MACHINE space
                offset_machine = machine.get_reference_offset()[:2]
        else:
            offset_machine = (0.0, 0.0)

        if len(self.items) > 1:
            # Keep current Y, reset X to the reference origin
            cur_y_wcs = self.y_row.get_value_in_base_units()
            cur_y_machine = cur_y_wcs + offset_machine[1]
            self.editor.transform.set_position_group(
                self.items, offset_machine[0], cur_y_machine
            )
        else:
            target_x_machine = offset_machine[0]

            # Get current Y in reference coordinates and convert to machine
            current_y_wcs = self.y_row.get_value_in_base_units()
            current_y_machine = current_y_wcs + offset_machine[1]

            self._set_single_position(target_x_machine, current_y_machine)

    def _on_reset_y_clicked(self, button):
        if not self.items:
            return

        # Reset to coordinate origin (Y=0 in reference coordinates)
        machine = get_context().machine
        if machine:
            if machine.wcs_origin_is_workarea_origin:
                # Workarea mode: offset is in WORLD space, transform it
                offset_world = machine.get_reference_offset()
                offset_machine = machine.panel.world_point_to_machine(
                    offset_world[0], offset_world[1]
                )
            else:
                # WCS mode: offset is already in MACHINE space
                offset_machine = machine.get_reference_offset()[:2]
        else:
            offset_machine = (0.0, 0.0)

        if len(self.items) > 1:
            # Keep current X, reset Y to the reference origin
            cur_x_wcs = self.x_row.get_value_in_base_units()
            cur_x_machine = cur_x_wcs + offset_machine[0]
            self.editor.transform.set_position_group(
                self.items, cur_x_machine, offset_machine[1]
            )
        else:
            target_y_machine = offset_machine[1]

            # Get current X in reference coordinates and convert to machine
            current_x_wcs = self.x_row.get_value_in_base_units()
            current_x_machine = current_x_wcs + offset_machine[0]

            self._set_single_position(current_x_machine, target_y_machine)

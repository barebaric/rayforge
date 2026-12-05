"""Read-only view of the workpieces a step processes."""

from gettext import gettext as _
from typing import TYPE_CHECKING, Any

from gi.repository import Adw, Gtk

from ....icons import get_icon
from .base import StepSettingsPage

if TYPE_CHECKING:
    from .....doceditor.editor import DocEditor


class WorkpiecesPage(StepSettingsPage):
    """Lists the workpieces a step processes.

    A step's workpiece selection is data set by generators (e.g. the
    Material Test Grid links its step to the workpiece it created);
    this page makes that selection visible, it does not edit it. It
    refreshes on step and document changes so it stays current while
    the dialog is open.
    """

    show_identity = False

    def __init__(self, editor: "DocEditor", step: Any):
        super().__init__(editor, step)
        self._group = Adw.PreferencesGroup(
            title=_("Workpieces"),
            description=_("The workpieces this step processes."),
        )
        self.add(self._group)
        self._rows: list[Gtk.Widget] = []
        self._doc = None
        self._connect_doc()
        self._refresh()

    def _connect_doc(self):
        doc = self.step.doc
        if doc is None:
            return
        self._doc = doc
        doc.descendant_added.connect(self._on_doc_changed)
        doc.descendant_removed.connect(self._on_doc_changed)
        doc.descendant_updated.connect(self._on_doc_changed)

    def _disconnect_doc(self):
        doc = self._doc
        if doc is None:
            return
        self._doc = None
        for signal in (
            "descendant_added",
            "descendant_removed",
            "descendant_updated",
        ):
            try:
                getattr(doc, signal).disconnect(self._on_doc_changed)
            except KeyError:
                pass

    def _on_doc_changed(self, *args, **kwargs):
        self._refresh()

    def _sync_widgets_to_model(self, *args):
        super()._sync_widgets_to_model()
        if self.step.doc is not self._doc:
            self._disconnect_doc()
            self._connect_doc()
        self._refresh()

    def _refresh(self):
        """Rebuild the rows from the step's current targets and document."""
        self._clear_rows()
        if self._doc is None:
            return
        workpieces = self._doc.all_workpieces
        # A step may target a group, so coverage is what the step's
        # targets expand to rather than the raw uid list.
        covered = {wp.uid for wp in self.step.target_workpieces()}
        if not self.step.target_uids:
            summary = _("No workpieces")
        else:
            included = sum(1 for wp in workpieces if wp.uid in covered)
            summary = _("Processes {count} of {total} workpieces").format(
                count=included, total=len(workpieces)
            )
        self._add_row(Adw.ActionRow(title=summary))
        for wp in workpieces:
            self._add_row(self._workpiece_row(wp, covered))

    def _add_row(self, row: Adw.ActionRow):
        self._rows.append(row)
        self._group.add(row)

    @staticmethod
    def _workpiece_row(wp, uids: set[str]) -> Adw.ActionRow:
        """One non-interactive row per workpiece of the document."""
        row = Adw.ActionRow(title=wp.name)
        if wp.uid not in uids:
            row.set_sensitive(False)
            icon = get_icon("action-unavailable-symbolic")
        else:
            icon = get_icon("object-select-symbolic")
        icon.set_valign(Gtk.Align.CENTER)
        row.add_suffix(icon)
        return row

    def _clear_rows(self):
        for row in self._rows:
            self._group.remove(row)
        self._rows = []

    def _cleanup(self):
        self._disconnect_doc()
        super()._cleanup()

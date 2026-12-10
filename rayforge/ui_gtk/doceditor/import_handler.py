from __future__ import annotations

import logging
from gettext import gettext as _
from pathlib import Path
from typing import TYPE_CHECKING

from gi.repository import Adw, Gio, GLib

from ...core.source_asset import SourceAsset
from ...core.vectorization_spec import (
    LayerSource,
    RunOrder,
    TraceSpec,
    VectorizationSpec,
)
from ...doceditor.file_cmd import ImportAction
from ...image.registry import importer_registry
from .. import recent_files
from ..shared.gtk import report_dialog_error
from . import file_dialogs
from .import_dialog import ImportDialog

if TYPE_CHECKING:
    from ...doceditor.editor import DocEditor
    from ..mainwindow import MainWindow


def _layer_sources_of(importer_cls) -> tuple[LayerSource, ...]:
    """The layer sources an importer offers, or flat if it is unknown."""
    if importer_cls is None:
        return (LayerSource.FLAT,)
    return importer_cls.layer_sources


logger = logging.getLogger(__name__)


def _start_interactive_import(
    win: MainWindow,
    editor: DocEditor,
    file_path: Path,
    mime_type: str,
    position_mm: tuple[float, float] | None = None,
):
    """Creates and presents the main interactive import dialog."""
    logger.info("Starting interactive import...")

    importer_cls, features = editor.file.get_importer_info(
        file_path, mime_type
    )
    import_dialog = ImportDialog(
        parent=win,
        editor=editor,
        file_path=file_path,
        mime_type=mime_type,
        features=features,
        layer_sources=_layer_sources_of(importer_cls),
    )

    # Define the handler locally to capture context from its closure.
    def on_dialog_response(
        sender, *, response_id: str, spec: VectorizationSpec, run_order=None
    ):
        _on_import_dialog_response(
            sender,
            response_id,
            spec,
            run_order,
            win,
            editor,
            file_path,
            mime_type,
            position_mm,
        )

    # Use weak=False to prevent the handler from being garbage collected.
    import_dialog.response.connect(on_dialog_response, weak=False)
    import_dialog.present()


def _on_import_dialog_response(
    dialog,
    response_id: str,
    spec: VectorizationSpec,
    run_order: RunOrder | None,
    win: MainWindow,
    editor: DocEditor,
    file_path: Path,
    mime_type: str,
    position_mm: tuple[float, float] | None = None,
):
    """Callback for when the interactive import dialog is closed."""
    logger.info(f"Received response '{response_id}' from ImportDialog.")
    if response_id == "import":
        logger.info(
            f"Executing final import for {file_path} with spec: {spec}"
        )
        editor.file.load_file_from_path(
            file_path, mime_type, spec, position_mm, run_order
        )
        win.item_revealer.set_reveal_child(False)


def _on_file_selected(dialog, result, user_data):
    """Callback for when the user selects a file from the dialog."""
    win, editor = user_data
    try:
        file = dialog.open_finish(result)
        if not file:
            return
    except GLib.Error as e:
        if report_dialog_error("Opening file", e):
            win._on_editor_notification(
                win, _("Error opening file: {msg}").format(msg=e.message)
            )
        return

    try:
        file_path = Path(file.get_path())

        # Get MIME type from Gio for accuracy
        file_info = file.query_info(
            Gio.FILE_ATTRIBUTE_STANDARD_CONTENT_TYPE,
            Gio.FileQueryInfoFlags.NONE,
            None,
        )
        mime_type = (
            Gio.content_type_get_mime_type(file_info.get_content_type())
            or file_info.get_content_type()
        )

        # Ask the backend what to do with this file
        action = editor.file.analyze_import_target(file_path, mime_type)
        if action != ImportAction.UNSUPPORTED:
            recent_files.add_recent_file(win, file_path, mime_type)

        if action == ImportAction.INTERACTIVE_CONFIG:
            _start_interactive_import(win, editor, file_path, mime_type)
        elif action == ImportAction.DIRECT_LOAD:
            editor.file.load_file_from_path(file_path, mime_type, None)
            win.item_revealer.set_reveal_child(False)
        else:  # UNSUPPORTED
            logger.warning(
                f"Unsupported file type: {mime_type} for {file_path}"
            )

    except (OSError, ValueError, KeyError):
        logger.exception("Error opening file")


def start_interactive_import(win: MainWindow, editor: DocEditor):
    """
    Initiates the full interactive file import process, starting with a
    file chooser dialog.
    """
    # Now passing editor to get supported file types
    file_dialogs.show_import_dialog(
        win, editor, _on_file_selected, (win, editor)
    )


def import_file_at_position(
    win: MainWindow,
    editor: DocEditor,
    file_path: Path,
    mime_type: str,
    position_mm: tuple[float, float] | None = None,
):
    """
    Import a file and optionally position it at specified coordinates.

    Args:
        win: MainWindow instance
        editor: DocEditor instance
        file_path: Path to file to import
        mime_type: MIME type of the file
        position_mm: Optional (x, y) tuple in world coordinates (mm)
            to center the imported item
    """
    # Ask backend for routing decision
    action = editor.file.analyze_import_target(file_path, mime_type)

    if action == ImportAction.INTERACTIVE_CONFIG:
        _start_interactive_import(
            win, editor, file_path, mime_type, position_mm
        )
    elif action == ImportAction.DIRECT_LOAD:
        editor.file.load_file_from_path(
            file_path, mime_type, None, position_mm
        )
        win.item_revealer.set_reveal_child(False)
    else:
        logger.warning(f"Unsupported file type: {mime_type} for {file_path}")


def _on_batch_trace_response(
    dialog,
    response_id: str,
    editor: DocEditor,
    file_list: list[tuple[Path, str]],
    position_mm: tuple[float, float],
    win: MainWindow,
):
    """
    Handles the user's choice from the batch tracing configuration dialog.
    """
    if response_id == "import":
        # User confirmed - execute batch import via backend
        # We extract just the paths for the backend method
        paths = [f[0] for f in file_list]
        vectorization_spec = TraceSpec()

        editor.file.execute_batch_import(
            paths, vectorization_spec, position_mm
        )
        logger.info(f"Batch import started for {len(file_list)} files")
    # else: user cancelled, do nothing


def import_multiple_files_at_position(
    win: MainWindow,
    editor: DocEditor,
    file_list: list[tuple[Path, str]],
    position_mm: tuple[float, float],
):
    """
    Import multiple files with a single batch configuration dialog.

    Args:
        win: MainWindow instance
        editor: DocEditor instance
        file_list: List of (file_path, mime_type) tuples
        position_mm: (x, y) tuple in world coordinates (mm)
            to center the imported items
    """
    if not file_list:
        return

    # Check if any file in the list actually requires interactive config
    needs_config = False
    for path, mime in file_list:
        if (
            editor.file.analyze_import_target(path, mime)
            == ImportAction.INTERACTIVE_CONFIG
        ):
            needs_config = True
            break

    if not needs_config:
        # If no files need config, just load them all directly
        paths = [f[0] for f in file_list]
        vectorization_spec = TraceSpec()
        editor.file.execute_batch_import(
            paths, vectorization_spec, position_mm
        )
        return

    # If configuration is needed, show the batch dialog
    file_count = len(file_list)
    file_names = ", ".join(f.name for f, _ in file_list[:3])
    if file_count > 3:
        file_names += f" and {file_count - 3} more"

    # Show batch tracing configuration dialog
    dialog = Adw.MessageDialog(
        transient_for=win,
        modal=True,
        heading=_("Batch Import {file_count} Images").format(
            file_count=file_count
        ),
        body=_(
            "Import {file_count} images:\n{file_names}\n\n"
            "All images will be traced using the default tracing settings "
            "and positioned at the drop location."
        ).format(file_count=file_count, file_names=file_names),
    )
    dialog.add_response("cancel", _("Cancel"))
    dialog.add_response("import", _("Import All"))
    dialog.set_default_response("import")
    dialog.set_close_response("cancel")

    dialog.connect(
        "response",
        _on_batch_trace_response,
        editor,
        file_list,
        position_mm,
        win,
    )
    dialog.present()

    # Hide properties widget
    win.item_revealer.set_reveal_child(False)


def start_reimport(
    win: MainWindow,
    editor: DocEditor,
    source_asset: SourceAsset,
    position_mm: tuple[float, float] | None = None,
):
    """
    Re-open the import dialog for an existing SourceAsset so the user
    can edit settings and produce a fresh set of workpieces.
    """
    meta = source_asset.metadata
    importer_cls_name = meta.get("_importer_class")
    if not importer_cls_name:
        logger.warning("Cannot reimport: missing _importer_class metadata")
        return
    importer_cls = importer_registry.get_by_name(importer_cls_name)
    if not importer_cls:
        logger.warning(
            f"Cannot reimport: importer '{importer_cls_name}' not registered"
        )
        return

    mime_type = meta.get("_importer_mime", "")
    file_path = source_asset.source_file or Path(
        source_asset.name or "Untitled"
    )
    if not mime_type:
        # Projects written before the importer's own MIME type was
        # recorded store whatever the system guessed for the file,
        # which may be a foreign type the importer cannot read.
        mime_type = importer_cls.own_mime_type() or ""
    features = importer_cls.features

    initial_spec = None
    for wp in editor.doc.all_workpieces:
        if (
            wp.source_segment
            and wp.source_segment.source_asset_uid == source_asset.uid
        ):
            initial_spec = wp.source_segment.vectorization_spec
            break

    dialog = ImportDialog(
        parent=win,
        editor=editor,
        file_path=file_path,
        mime_type=mime_type,
        features=features,
        layer_sources=_layer_sources_of(importer_cls),
        source_asset=source_asset,
        initial_spec=initial_spec,
    )

    def on_response(sender, *, response_id: str, spec: VectorizationSpec):
        if response_id == "import":
            editor.file.reimport_from_source_asset(
                source_asset, spec, position_mm
            )

    dialog.response.connect(on_response, weak=False)
    dialog.present()

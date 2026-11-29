from gettext import gettext as _
from typing import TYPE_CHECKING, ClassVar

from gi.repository import Adw, Gtk

from rayforge.context import get_context
from rayforge.core.step import Step
from rayforge.ui_gtk.doceditor.step_settings.page_registry import (
    step_settings_page_registry,
)
from rayforge.ui_gtk.doceditor.step_settings.pages import (
    GeneralStepSettingsPage,
    PostProcessingPage,
    StepSettingsPage,
    WorkpiecesPage,
)
from rayforge.ui_gtk.shared.patched_dialog_window import PatchedDialogWindow
from rayforge.ui_gtk.shared.tab_switcher import DialogTabSwitcher

if TYPE_CHECKING:
    from rayforge.doceditor.editor import DocEditor


class StepSettingsDialog(PatchedDialogWindow):
    _open_dialogs: ClassVar[dict[int, "StepSettingsDialog"]] = {}

    def __init__(
        self,
        editor: "DocEditor",
        step: Step,
        **kwargs,
    ):
        super().__init__(skip_usage_tracking=True, **kwargs)
        self.editor = editor
        self.step = step
        self.set_title(_("{name} Settings").format(name=step.name))

        # Adw.ToolbarView provides areas for a header, content, and bottom bar.
        main_view = Adw.ToolbarView()
        self.set_content(main_view)

        # A HeaderBar provides the window decorations (close button, etc.)
        header = Adw.HeaderBar()
        main_view.add_top_bar(header)

        # Gtk.Stack holds the pages.
        self.stack = Gtk.Stack()
        main_view.set_content(self.stack)

        # Set a reasonable default size to avoid being too narrow
        self.set_default_size(600, 750)

        # Destroy window on close to prevent leaks
        self.set_hide_on_close(False)
        self.connect("close-request", self._on_close_request)

        # --- Main Step Settings + addon-provided extra pages ---
        context = get_context()
        self.general_view: StepSettingsPage | None = None
        self._extra_pages: list[tuple[str, StepSettingsPage, str | None]] = []
        if context:
            page_cls = step_settings_page_registry.get(
                self.step.ASSEMBLER_NAME
            )
            if page_cls:
                page = page_cls(self.editor, self.step)
                self.general_view = page
                for method_name, title, icon_name in page.extra_pages:
                    self.add_settings_page(
                        title,
                        getattr(page, method_name)(),
                        icon_name,
                    )
        if self.general_view is None:
            self.general_view = GeneralStepSettingsPage(self.editor, self.step)
        scrolled_page1 = Gtk.ScrolledWindow(
            child=self.general_view,
            hscrollbar_policy=Gtk.PolicyType.NEVER,
            vscrollbar_policy=Gtk.PolicyType.AUTOMATIC,
        )
        self.stack.add_named(scrolled_page1, "step-settings")

        self._extra_page_names = []
        for index, (title, page, icon_name) in enumerate(
            self._extra_pages, start=1
        ):
            scrolled = Gtk.ScrolledWindow(
                child=page,
                hscrollbar_policy=Gtk.PolicyType.NEVER,
                vscrollbar_policy=Gtk.PolicyType.AUTOMATIC,
            )
            page_name = f"settings-{index}"
            self.stack.add_named(scrolled, page_name)
            self._extra_page_names.append(page_name)

        # --- Post Processing Settings ---
        self.post_processing_view = PostProcessingPage(self.editor, self.step)
        scrolled_page2 = Gtk.ScrolledWindow(
            child=self.post_processing_view,
            hscrollbar_policy=Gtk.PolicyType.NEVER,
            vscrollbar_policy=Gtk.PolicyType.AUTOMATIC,
        )
        self.stack.add_named(scrolled_page2, "post-processing")

        # --- Workpieces (read-only) ---
        self.workpieces_view: WorkpiecesPage | None = None
        if step.needs_workpieces and step.doc is not None:
            self.workpieces_view = WorkpiecesPage(self.editor, self.step)
            scrolled_page3 = Gtk.ScrolledWindow(
                child=self.workpieces_view,
                hscrollbar_policy=Gtk.PolicyType.NEVER,
                vscrollbar_policy=Gtk.PolicyType.AUTOMATIC,
            )
            self.stack.add_named(scrolled_page3, "workpieces")

        # --- Build the custom switcher ---
        has_post_processors = bool(
            step.per_step_transformers_dicts
            or step.per_workpiece_transformers_dicts
        )
        self.tab_switcher = DialogTabSwitcher(self.stack)
        header.set_title_widget(self.tab_switcher)

        self.btn_step_settings = self.tab_switcher.add_tab(
            "step-settings", _("Step Settings"), "laser-path-symbolic"
        )
        self._extra_buttons = []
        for index, (title, page, icon_name) in enumerate(
            self._extra_pages, start=1
        ):
            button = self.tab_switcher.add_tab(
                f"settings-{index}",
                title,
                icon_name or "settings-symbolic",
            )
            self._extra_buttons.append(button)

        self.btn_post_processing = self.tab_switcher.add_tab(
            "post-processing",
            _("Post Processing"),
            "post-processor-symbolic",
            visible=has_post_processors,
        )

        self.btn_workpieces: Gtk.ToggleButton | None = None
        if self.workpieces_view is not None:
            self.btn_workpieces = self.tab_switcher.add_tab(
                "workpieces", _("Workpieces"), "model-symbolic"
            )

        # Default to step-settings page
        self.tab_switcher.set_active("step-settings")
        if self.general_view is not None:
            self.general_view._sync_widgets_to_model()

    def set_step_settings_page(self, page: StepSettingsPage):
        """Set the step's main settings page."""
        self.general_view = page

    def add_settings_page(
        self,
        title: str,
        page: StepSettingsPage,
        icon_name: str | None = None,
    ):
        """Add an additional settings page tab."""
        self._extra_pages.append((title, page, icon_name))

    @classmethod
    def present_for_step(
        cls,
        editor: "DocEditor",
        step: Step,
        parent_window: Gtk.Root | None,
    ) -> "StepSettingsDialog":
        existing = cls._open_dialogs.get(id(step))
        if existing:
            existing.present()
            return existing
        dialog = cls(editor, step, transient_for=parent_window)
        cls._open_dialogs[id(step)] = dialog
        dialog.connect("close-request", cls._on_dialog_closed)
        dialog.present()
        return dialog

    @classmethod
    def _on_dialog_closed(cls, dialog: "StepSettingsDialog", *args) -> bool:
        cls._open_dialogs.pop(id(dialog.step), None)
        return False

    def set_initial_page(self, page: str):
        """Set the initial visible page after dialog construction."""
        if page == "post-processing":
            self.btn_post_processing.set_active(True)
            return
        if page == "workpieces" and self.btn_workpieces is not None:
            self.btn_workpieces.set_active(True)
            return
        for index, (page_title, extra_page, icon_name) in enumerate(
            self._extra_pages
        ):
            if (
                page.lower() == page_title.lower()
                or page == f"settings-{index + 1}"
            ):
                self._extra_buttons[index].set_active(True)
                return
        self.btn_step_settings.set_active(True)

    def _on_close_request(self, window):
        # Clean up debounce timers in all settings pages to prevent GLib
        # warnings when the window is closed.
        pages = (
            [self.general_view]
            + [page for _, page, _ in self._extra_pages]
            + [self.post_processing_view]
        )
        if self.workpieces_view is not None:
            pages.append(self.workpieces_view)
        for page in pages:
            cleanup = getattr(page, "_cleanup", None)
            if callable(cleanup):
                cleanup()
        return False  # Allow the window to close

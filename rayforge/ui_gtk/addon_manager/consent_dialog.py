"""Dialog for accepting an addon's privacy notice."""

from collections.abc import Callable
from gettext import gettext as _
from html import escape

from gi.repository import Adw, Gtk


class AddonConsentDialog(Adw.AlertDialog):
    """Requires agreement to an addon's privacy notice before enabling."""

    def __init__(
        self,
        addon_name: str,
        text: str,
        url: str = "",
        on_enable: Callable[[], None] | None = None,
        on_cancel: Callable[[], None] | None = None,
    ):
        super().__init__()

        self._on_enable = on_enable
        self._on_cancel = on_cancel

        self.set_heading(_("Enable %s?") % addon_name)
        self.set_body(text)
        if url.startswith(("https://", "http://")):
            label = _("Rayforge privacy policy")
            link = Gtk.Label(
                label=f'<a href="{escape(url, quote=True)}">{label}</a>',
                use_markup=True,
                wrap=True,
                xalign=0,
                halign=Gtk.Align.START,
                margin_top=12,
            )
            self.set_extra_child(link)

        self.add_response("cancel", _("Cancel"))
        self.add_response("agree", _("Agree and Enable"))
        self.set_response_appearance("agree", Adw.ResponseAppearance.SUGGESTED)
        self.set_default_response("cancel")
        self.set_close_response("cancel")

        self.connect("response", self._on_response)

    def _on_response(self, dialog, response_id: str):
        if response_id == "agree":
            if self._on_enable:
                self._on_enable()
        elif self._on_cancel:
            self._on_cancel()
        if self.get_root() is not None:
            self.close()

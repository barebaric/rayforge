"""Imports every registry module, so each can register itself.

Each registry module calls ``register_registry`` when it is imported, so
somebody has to import them all before the hook table is used. This
module is that somebody.

It exists so the import list lives outside ``core``. A table in
``core.registration`` that named ``rayforge.addon_mgr.activation`` would
point a lower layer at a higher one, and following that name would close
an import cycle: ``addon_mgr.activation`` imports ``addon_manager``,
which imports ``core.registration``.

The imports look unused, and that is the point: importing the module is
what has the effect. Each is re-exported through ``__all__`` so the
linter agrees it is deliberate.
"""

from __future__ import annotations

from .addon_mgr import activation
from .core import asset_registry, image_edit, service_registry, step_registry
from .core.ai import kinds as ai_provider_kinds
from .doceditor import command_registry
from .doceditor.layout import registry as layout_registry
from .image import registry as image_registry
from .pipeline.transformer import registry as transformer_registry
from .ui_gtk import action_registry, actions
from .ui_gtk.canvas2d import context_menu
from .ui_gtk.doceditor import property_providers
from .ui_gtk.doceditor.post_processor import registry as transformer_widgets
from .ui_gtk.doceditor.step_settings import page_registry
from .ui_gtk.settings import registry as settings_pages

__all__ = [
    "action_registry",
    "actions",
    "activation",
    "ai_provider_kinds",
    "asset_registry",
    "command_registry",
    "context_menu",
    "image_edit",
    "image_registry",
    "layout_registry",
    "load_registries",
    "page_registry",
    "property_providers",
    "service_registry",
    "settings_pages",
    "step_registry",
    "transformer_registry",
    "transformer_widgets",
]


def load_registries() -> None:
    """Imports every registry module, filling the hook table.

    The modules above register themselves as a side effect of being
    imported, so this function has nothing left to do. It exists so
    callers can state the intent rather than importing a module purely
    for its side effect.
    """

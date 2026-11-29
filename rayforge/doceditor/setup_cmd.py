from __future__ import annotations

import logging
from gettext import gettext as _
from typing import TYPE_CHECKING

from ..core.setup import Setup
from ..core.undo import ChangePropertyCommand, Command
from ..core.undo.list_cmd import ReorderListCommand

if TYPE_CHECKING:
    from ..core.doc import Doc
    from .editor import DocEditor

logger = logging.getLogger(__name__)


class AddSetupCommand(Command):
    """Adds a setup to the document."""

    def __init__(
        self,
        doc: Doc,
        setup: Setup,
        name: str = "Add setup",
    ):
        super().__init__(name=name)
        self.doc = doc
        self.setup = setup

    def execute(self) -> None:
        self.doc.add_setup(self.setup)

    def undo(self) -> None:
        self.doc.remove_child(self.setup)


class RemoveSetupCommand(Command):
    """Removes a setup and points its workflows at another setup."""

    def __init__(self, doc: Doc, setup: Setup):
        super().__init__(
            name=_("Remove setup '{name}'").format(name=setup.name)
        )
        self.doc = doc
        self.setup = setup
        self.index = doc.children.index(setup) if setup in doc.children else -1
        remaining = [item for item in doc.setups if item is not setup]
        self.created_replacement = not remaining
        self.replacement = (
            remaining[0]
            if remaining
            else Setup(_("Setup {number}").format(number=1))
        )
        self.affected = [
            (workflow, workflow.setup_uid)
            for workflow in doc.workflows
            if workflow.setup_uid == setup.uid
        ]

    def execute(self) -> None:
        if self.created_replacement:
            self.doc.add_setup(self.replacement)
        for workflow, _old_uid in self.affected:
            workflow.setup_uid = self.replacement.uid
        self.doc.remove_child(self.setup)

    def undo(self) -> None:
        self.doc.add_child(self.setup, self.index)
        for workflow, old_uid in self.affected:
            workflow.setup_uid = old_uid
        if self.created_replacement:
            self.doc.remove_child(self.replacement)


class SetupCmd:
    """Handles commands related to setup configuration."""

    def __init__(self, editor: DocEditor):
        self._editor = editor

    def add_setup(self, setup: Setup | None = None):
        """Adds a setup to the document with an undoable command."""
        if setup is None:
            existing_names = {item.name for item in self._editor.doc.setups}
            number = 1
            while True:
                setup_name = _("Setup {number}").format(number=number)
                if setup_name not in existing_names:
                    break
                number += 1
            setup = Setup(name=setup_name)
        name = _("Add setup '{name}'").format(name=setup.name)
        command = AddSetupCommand(self._editor.doc, setup, name=name)
        self._editor.history_manager.execute(command)

    def delete_setup(self, setup: Setup):
        """Deletes a setup with an undoable command."""
        if setup not in self._editor.doc.setups:
            return
        command = RemoveSetupCommand(self._editor.doc, setup)
        self._editor.history_manager.execute(command)

    def rename_setup(self, setup: Setup, new_name: str):
        """Renames a setup with an undoable command."""
        if new_name == setup.name:
            return
        command = ChangePropertyCommand(
            target=setup,
            property_name="name",
            new_value=new_name,
            name=_("Rename setup"),
        )
        self._editor.history_manager.execute(command)

    def set_setup_stock_material(self, setup: Setup, material_uid: str | None):
        """Sets a setup's rotary stock material."""
        if material_uid == setup.stock_material_uid:
            return
        command = ChangePropertyCommand(
            target=setup,
            property_name="stock_material_uid",
            new_value=material_uid,
            setter_method_name="set_stock_material_uid",
            name=_("Change setup stock material"),
        )
        self._editor.history_manager.execute(command)

    def set_setup_rotary_enabled(self, setup: Setup, enabled: bool):
        """Enables or disables a setup's rotary mode."""
        if enabled == setup.rotary_enabled:
            return
        command = ChangePropertyCommand(
            target=setup,
            property_name="rotary_enabled",
            new_value=enabled,
            setter_method_name="set_rotary_enabled",
            name=_("Toggle setup rotary"),
        )
        self._editor.history_manager.execute(command)

    def set_setup_rotary_diameter(self, setup: Setup, diameter: float):
        """Sets a setup's rotary diameter."""
        if diameter == setup.rotary_diameter:
            return
        command = ChangePropertyCommand(
            target=setup,
            property_name="rotary_diameter",
            new_value=diameter,
            setter_method_name="set_rotary_diameter",
            name=_("Change setup rotary diameter"),
        )
        self._editor.history_manager.execute(command)

    def set_setup_rotary_module_uid(
        self, setup: Setup, module_uid: str | None
    ):
        """Sets a setup's rotary module."""
        if module_uid == setup.rotary_module_uid:
            return
        command = ChangePropertyCommand(
            target=setup,
            property_name="rotary_module_uid",
            new_value=module_uid,
            setter_method_name="set_rotary_module_uid",
            name=_("Change setup rotary module"),
        )
        self._editor.history_manager.execute(command)

    def set_setup_wcs(self, setup: Setup, wcs: str | None):
        """Sets a setup's work coordinate system."""
        if wcs == setup.wcs:
            return
        command = ChangePropertyCommand(
            target=setup,
            property_name="wcs",
            new_value=wcs,
            setter_method_name="set_wcs",
            name=_("Change setup WCS"),
        )
        self._editor.history_manager.execute(command)

    def set_setup_stock_uids(self, setup: Setup, stock_uids: list[str]):
        """Sets the stock items a setup processes."""
        uids = list(dict.fromkeys(stock_uids))
        if uids == setup.stock_uids:
            return
        command = ChangePropertyCommand(
            target=setup,
            property_name="stock_uids",
            new_value=uids,
            setter_method_name="set_stock_uids",
            name=_("Change setup stock"),
        )
        self._editor.history_manager.execute(command)

    def reorder_setups(self, new_order: list[Setup]):
        """Reorders the document's setups with an undoable command."""
        command = ReorderListCommand(
            target_obj=self._editor.doc,
            list_property_name="setups",
            new_list=new_order,
            setter_method_name="set_setups",
            name=_("Reorder setups"),
        )
        self._editor.history_manager.execute(command)

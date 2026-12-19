import logging
import uuid
from collections.abc import Sequence
from gettext import gettext as _
from typing import (
    TYPE_CHECKING,
    Optional,
    cast,
)

from raygeo.geo import Geometry, Matrix, Move

from ..core.item import (
    DocItem,
    KeepOnTopMixin,
    LockableMixin,
    VisibleMixin,
)
from ..core.undo import (
    ChangePropertyCommand,
    Command,
    ListItemCommand,
    ReorderListCommand,
)
from ..core.workpiece import WorkPiece
from .boundaries import edited_boundaries_command

if TYPE_CHECKING:
    from ..core.asset import IAsset
    from ..core.geometry_provider import IGeometryProvider
    from ..core.source_asset import SourceAsset
    from .editor import DocEditor

logger = logging.getLogger(__name__)


def _insert_index(owner, before) -> int | None:
    """Where an item lands among *owner*'s children."""
    if before is None:
        return None
    for index, child in enumerate(owner.children):
        if child is before:
            return index
    return None


def _child_index(parent, item) -> int | None:
    """Where *item* sits among *parent*'s children, if it is there."""
    if parent is None:
        return None
    for index, child in enumerate(parent.children):
        if child is item:
            return index
    return None


class EditCmd:
    """Handles clipboard, duplication, and removal of document items."""

    def __init__(self, editor: "DocEditor"):
        self._editor = editor
        # Module-level state for the clipboard is now instance state
        self._clipboard_snapshot: list[dict] = []
        self._paste_counter = 0
        self._paste_increment_mm: tuple[float, float] = (10.0, -10.0)

    def can_paste(self) -> bool:
        """Checks if there is anything on the clipboard to paste."""
        return len(self._clipboard_snapshot) > 0

    def _get_top_level_items(
        self, all_items: Sequence[DocItem]
    ) -> list[DocItem]:
        """From a list of items, returns only the top-level ones."""
        if not all_items:
            return []

        item_set = set(all_items)
        top_level = []
        for item in all_items:
            has_selected_ancestor = False
            parent = item.parent
            while parent:
                if parent in item_set:
                    has_selected_ancestor = True
                    break
                parent = parent.parent
            if not has_selected_ancestor:
                top_level.append(item)
        return top_level

    def copy_items(self, items: list[DocItem]):
        """
        Snapshots the current state of the selected items for the clipboard
        and resets the paste sequence. It only copies the top-level items
        from the selection to avoid redundancy.
        """
        if not items:
            return

        top_level_items = self._get_top_level_items(items)

        self._clipboard_snapshot = [item.to_dict() for item in top_level_items]
        self._paste_counter = 1  # For a copy, the next paste should be offset.
        logger.debug(
            f"Copied {len(self._clipboard_snapshot)} top-level items. "
            "Paste counter set to 1."
        )

    def cut_items(self, items: list[DocItem]):
        """
        Copies the selected items to the clipboard and then removes them
        from the document in a single undoable transaction.
        """
        if not items:
            return

        self.copy_items(items)
        # For a cut, the next paste should be at the original location.
        self._paste_counter = 0

        self.remove_items(items, "Cut item(s)")

    def paste_items(self) -> list[DocItem]:
        """
        Pastes a new set of items from the clipboard snapshot. It creates new
        unique IDs for all pasted items and their children, and applies a
        cumulative offset for each subsequent paste.

        Returns:
            A list of the newly created top-level items.
        """
        if not self.can_paste():
            return []

        history = self._editor.history_manager
        newly_pasted_items = []

        doc = self._editor.doc

        with history.transaction(_("Paste item(s)")) as t:
            offset_x = self._paste_increment_mm[0] * self._paste_counter
            offset_y = self._paste_increment_mm[1] * self._paste_counter

            for item_dict in self._clipboard_snapshot:
                # Recreate item from dictionary using factory method
                new_item = DocItem.create_from_dict(item_dict)

                # Assign new UIDs to the pasted item and all its children
                # recursively
                def assign_new_uids(item: DocItem):
                    item.uid = str(uuid.uuid4())
                    for child in item.children:
                        assign_new_uids(child)

                assign_new_uids(new_item)
                newly_pasted_items.append(new_item)

                # Apply offset to the top-level pasted item's position
                original_pos = new_item.pos
                new_item.pos = (
                    original_pos[0] + offset_x,
                    original_pos[1] + offset_y,
                )

                command = ListItemCommand(
                    owner_obj=doc,
                    item=new_item,
                    undo_command="remove_child",
                    redo_command="add_child",
                    name=_("Paste item"),
                )
                t.execute(command)

        # Increment counter for the *next* paste
        self._paste_counter += 1

        return newly_pasted_items

    def duplicate_items(self, items: list[DocItem]) -> list[DocItem]:
        """
        Creates an exact copy of the selected items in the same location.
        This operation is a single undoable transaction.

        Returns:
            A list of the newly created top-level items.
        """
        if not items:
            return []

        history = self._editor.history_manager
        newly_duplicated_items = []

        doc = self._editor.doc

        top_level_items = self._get_top_level_items(items)

        with history.transaction(_("Duplicate item(s)")) as t:
            for item in top_level_items:
                new_item = item.duplicate()
                newly_duplicated_items.append(new_item)

                command = ListItemCommand(
                    owner_obj=doc,
                    item=new_item,
                    undo_command="remove_child",
                    redo_command="add_child",
                    name=_("Duplicate item"),
                )
                t.execute(command)

        return newly_duplicated_items

    def add_items(
        self,
        items: list[DocItem],
        source_assets: list["SourceAsset"] | None = None,
        assets: list["IAsset"] | None = None,
        name: str = "Add item(s)",
    ) -> list[DocItem]:
        """
        Adds a list of items and their associated source assets to the
        document.
        """
        if not items:
            return []

        history = self._editor.history_manager
        doc = self._editor.doc

        with history.transaction(_(name)) as t:
            # Add source assets. This is not currently undoable in this simple
            # command, but matches the import logic.
            if source_assets:
                for asset in source_assets:
                    self._editor.doc.add_asset(asset)

            # Register assets.
            if assets:
                for asset in assets:
                    self._editor.doc.add_asset(asset)

            for item in items:
                command = ListItemCommand(
                    owner_obj=doc,
                    item=item,
                    undo_command="remove_child",
                    redo_command="add_child",
                    name=_("Add item"),
                )
                t.execute(command)
        return items

    def remove_items(
        self,
        items: list[DocItem],
        transaction_name: str = "Remove item(s)",
    ):
        """Removes a list of items from the document."""
        if not items:
            return

        history = self._editor.history_manager
        top_level_items = self._get_top_level_items(items)

        # Every item about to disappear, including those inside a
        # removed group. Steps reference targets by uid, so a stale
        # reference would otherwise outlive the item in the saved file.
        # A group is itself a target once it is assigned to a step, so
        # its own uid counts as well as the uids of its parts.
        removed_target_uids = {
            descendant.uid
            for item in top_level_items
            for descendant in (item, *item.get_descendants())
        }

        with history.transaction(_(transaction_name)) as t:
            for item in top_level_items:
                if not item.parent:
                    logger.warning(
                        f"Attempted to remove item '{item.name}' which "
                        "has no parent."
                    )
                    continue

                command = ListItemCommand(
                    owner_obj=item.parent,
                    item=item,
                    undo_command="add_child",
                    redo_command="remove_child",
                    name=_("Remove item"),
                )
                t.execute(command)

            if removed_target_uids:
                self._drop_step_references(removed_target_uids)

    def _drop_step_references(self, removed_uids: set[str]) -> None:
        """Removes deleted items from every step's target list.

        Runs inside the removal transaction so undo restores the step
        assignments together with the parts.
        """
        for step in self._editor.doc.steps:
            remaining = [
                uid for uid in step.target_uids if uid not in removed_uids
            ]
            if remaining != step.target_uids:
                step.set_target_uids(remaining)

    def rename_item(self, item: DocItem, new_name: str):
        """Renames a document item with an undoable command."""
        new_name = new_name.strip()
        if not new_name or new_name == item.name:
            return
        command = ChangePropertyCommand(
            target=item,
            property_name="name",
            new_value=new_name,
            name=_("Rename item"),
        )
        self._editor.history_manager.execute(command)

    def reorder_content_items(
        self,
        source: DocItem,
        before: DocItem | None,
        parent: DocItem | None = None,
        *,
        to_root: bool = False,
    ) -> bool:
        """Moves *source* in front of *before*, into *parent* if given.

        Within one parent this is a reorder. A different parent is a
        reparent, which is what dropping a part on a group means; both
        are one undoable step. ``before`` of ``None`` appends.
        ``to_root`` moves the item to the document's own list, which is
        how a part leaves the group it is in; without it a ``parent``
        of None means "wherever the item already lives".

        Returns whether the document changed. A caller that reports a
        drop as handled has to know that it was not declined here.
        """
        owner = parent if parent is not None else source.parent
        if to_root:
            owner = self._editor.doc
        if owner is None:
            return False
        if before is not None and before.parent is not owner:
            # A position only names a place in the list the anchor sits
            # in; an anchor from another list says nothing about this
            # one, so the drop is refused rather than silently appended.
            return False
        if source is owner or not owner.can_contain(source):
            return False
        if source not in owner.children:
            index = _insert_index(owner, before)
            command = ReparentCommand(
                item=source,
                new_parent=owner,
                index=index,
                name=_("Move part"),
            )
            self._editor.history_manager.execute(command)
            return True
        if to_root:
            self._place_at_root(source, before)
            return True
        order = [item for item in owner.children if item is not source]
        if before is None:
            order.append(source)
        else:
            order.insert(order.index(before), source)
        if order == list(owner.children):
            return False
        command = ReorderListCommand(
            target_obj=owner,
            list_property_name="children",
            new_list=order,
            setter_method_name="set_children",
            name=_("Reorder parts"),
        )
        self._editor.history_manager.execute(command)
        return True

    def _place_at_root(self, source: DocItem, before: DocItem | None):
        """Puts *source* in the document's own content list.

        The document mixes parts, groups, setups, and workflows in one
        child list, so the new order is built from the current content
        items and handed to the document, which keeps everything else
        where it is.
        """
        doc = self._editor.doc
        order = [item for item in doc.content_items if item is not source]
        if before is None:
            order.append(source)
        elif before in order:
            order.insert(order.index(before), source)
        else:
            order.append(source)
        if source.parent is not doc:
            command = ReparentCommand(
                item=source, new_parent=doc, name=_("Move part")
            )
            self._editor.history_manager.execute(command)
            return
        command = ReorderListCommand(
            target_obj=doc,
            list_property_name="content_items",
            new_list=order,
            setter_method_name="reorder_content_items",
            name=_("Reorder parts"),
        )
        self._editor.history_manager.execute(command)

    def set_item_visibility(self, item: DocItem, visible: bool):
        """Sets an item's visibility with an undoable command."""
        if not isinstance(item, VisibleMixin):
            return
        if item.visible == visible:
            return
        command = ChangePropertyCommand(
            target=item,
            property_name="visible",
            new_value=visible,
            setter_method_name="set_visible",
            name=_("Toggle visibility"),
        )
        self._editor.history_manager.execute(command)

    def set_item_locked(self, item: DocItem, locked: bool):
        """Sets an item's lock flag with an undoable command."""
        if not isinstance(item, LockableMixin):
            return
        if item.locked == locked:
            return
        command = ChangePropertyCommand(
            target=item,
            property_name="locked",
            new_value=locked,
            setter_method_name="set_locked",
            name=_("Lock item") if locked else _("Unlock item"),
        )
        self._editor.history_manager.execute(command)

    def set_item_keep_on_top(self, item: DocItem, keep_on_top: bool):
        """Sets whether an item is always drawn on top, undoably."""
        if not isinstance(item, KeepOnTopMixin):
            return
        if item.keep_on_top == keep_on_top:
            return
        command = ChangePropertyCommand(
            target=item,
            property_name="keep_on_top",
            new_value=keep_on_top,
            setter_method_name="set_keep_on_top",
            name=_("Keep on Top") if keep_on_top else _("Stop Keeping on Top"),
        )
        self._editor.history_manager.execute(command)

    def clear_all_items(self):
        """
        Removes all workpieces and groups from the document in a single
        undoable transaction.
        """
        doc = self._editor.doc
        if not doc.has_workpiece():
            return

        with doc.history_manager.transaction(_("Remove all workpieces")) as t:
            for item in doc.content_items:
                t.execute(
                    ListItemCommand(
                        owner_obj=doc,
                        item=item,
                        undo_command="add_child",
                        redo_command="remove_child",
                        name=_("Remove item"),
                    )
                )

    def reset_paste_counter(self):
        """
        Resets the paste counter. This is typically called when the context
        changes, such as selecting a new layer, to ensure the next paste
        operation does not continue an offset chain from a previous context.
        The next paste will be "in place".
        """
        if self._paste_counter != 0:
            logger.debug("Paste counter reset to 0 due to context change.")
            self._paste_counter = 0

    def delete_contours(
        self,
        workpiece: WorkPiece,
        indices_to_remove: set[int],
    ):
        """Removes selected contours from a workpiece's boundaries.

        This sets the ``_edited_boundaries`` on the workpiece to a geometry
        that excludes the contours at the given indices, in an undoable
        transaction.

        Args:
            workpiece: The workpiece to modify.
            indices_to_remove: Set of contour indices to remove.
        """
        if not indices_to_remove:
            return

        boundaries = workpiece.boundaries
        if boundaries is None or boundaries.is_empty():
            return

        contours = boundaries.split_into_contours()
        if not contours:
            return

        remaining = [
            c for i, c in enumerate(contours) if i not in indices_to_remove
        ]

        new_geo = Geometry()
        for contour in remaining:
            new_geo.extend(contour)

        command = edited_boundaries_command(
            workpiece, new_geo, _("Delete contour(s)")
        )
        self._editor.history_manager.execute(command)

    def delete_segments(
        self,
        workpiece: WorkPiece,
        segment_indices: set[int],
    ):
        """Removes selected segments from a workpiece's boundaries.

        Each segment index refers to a command in the geometry. The MOVE
        commands that precede removed segments are also removed to keep
        the path well-formed.

        Args:
            workpiece: The workpiece to modify.
            segment_indices: Set of command indices to remove.
        """
        if not segment_indices:
            return

        boundaries = workpiece.boundaries
        if boundaries is None or boundaries.is_empty():
            return

        to_remove = set(segment_indices)
        data = boundaries.data
        for idx in segment_indices:
            if idx > 0 and isinstance(data[idx - 1], Move):
                to_remove.add(idx - 1)

        keep = set(range(len(data))) - to_remove
        new_geo = boundaries.filter(keep)

        command = edited_boundaries_command(
            workpiece, new_geo, _("Delete segment(s)")
        )
        self._editor.history_manager.execute(command)

    def add_geometry_provider_instance(
        self,
        provider_uid: str,
        position_mm: tuple[float, float],
    ) -> WorkPiece:
        """
        Creates a new WorkPiece instance from a geometry provider.

        Args:
            provider_uid: The UID of the geometry provider to instantiate
            position_mm: The (x, y) position in mm where to place the instance

        Returns:
            The newly created WorkPiece instance
        """
        history = self._editor.history_manager

        provider = cast(
            Optional["IGeometryProvider"],
            self._editor.doc.get_asset_by_uid(provider_uid),
        )
        if not provider:
            raise ValueError(
                f"Geometry provider with UID {provider_uid} not found."
            )

        # Create new WorkPiece using the factory method which handles
        # correct sizing and initialization.
        new_workpiece = WorkPiece.from_geometry_provider(provider)

        width, height = new_workpiece.natural_size
        new_workpiece.pos = (
            position_mm[0] - width / 2,
            position_mm[1] - height / 2,
        )

        with history.transaction(
            _("Add {} Instance").format(provider.name)
        ) as t:
            command = ListItemCommand(
                owner_obj=self._editor.doc,
                item=new_workpiece,
                undo_command="remove_child",
                redo_command="add_child",
                name=_("Add {} Instance").format(provider.name),
            )
            t.execute(command)

        return new_workpiece


class ReparentCommand(Command):
    """Moves an item into a new parent, at a position among its children.

    The item keeps its place on the canvas. A group's own transform is
    usually not the identity, so the item's local matrix is rebased onto
    the new parent instead of being left as it was; both the old parent
    and the old matrix are restored on undo.
    """

    def __init__(
        self,
        item: DocItem,
        new_parent: DocItem,
        index: int | None = None,
        name: str | None = None,
    ):
        super().__init__(name)
        self.item = item
        self.new_parent = new_parent
        self.old_parent = item.parent
        self.old_index = _child_index(self.old_parent, item)
        self.new_index = index
        self.old_matrix = item.matrix.copy()
        self.new_matrix = self._rebased_matrix()

    def _rebased_matrix(self) -> Matrix:
        """The local matrix that keeps the item where it is on the canvas.

        Both transforms are read before the move, while the item still
        hangs off its old parent. A parent that cannot be inverted
        leaves the matrix alone rather than dropping the item at an
        arbitrary spot.
        """
        try:
            parent_inv = self.new_parent.get_world_transform().invert()
        except ValueError:
            logger.warning(
                "Cannot rebase a reparented item: the new parent's "
                "transform is not invertible."
            )
            return self.old_matrix
        return parent_inv @ self.item.get_world_transform()

    def execute(self) -> None:
        """Moves the item to its new parent, keeping its world position."""
        self.new_parent.add_child(self.item, self.new_index)
        self.item.matrix = self.new_matrix

    def undo(self) -> None:
        """Puts the item back where it was."""
        if self.old_parent is None:
            return
        self.old_parent.add_child(self.item, self.old_index)
        self.item.matrix = self.old_matrix

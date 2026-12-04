"""Moving an item from one parent to another as one undoable step."""

from typing import Any

from .command import Command


class ReparentCommand(Command):
    """Moves an item into a new parent, at a position among its children.

    The move is one command rather than a remove and an add, because a
    remove on its own would leave the item detached for a moment, and a
    half-applied move is not something a user should be able to undo
    into.
    """

    def __init__(
        self,
        item: Any,
        new_parent: Any,
        index: int | None = None,
        name: str | None = None,
    ):
        super().__init__(name)
        self.item = item
        self.new_parent = new_parent
        self.old_parent = item.parent
        self.old_index = self._index_in(self.old_parent)
        self.new_index = index

    def _index_in(self, parent) -> int | None:
        """Where the item sits among *parent*'s children."""
        if parent is None:
            return None
        for index, child in enumerate(parent.children):
            if child is self.item:
                return index
        return None

    def execute(self) -> None:
        """Moves the item to its new parent."""
        self.new_parent.add_child(self.item, self.new_index)

    def undo(self) -> None:
        """Puts the item back where it was."""
        if self.old_parent is None:
            return
        self.old_parent.add_child(self.item, self.old_index)

"""Which tree rows are folded or unfolded.

The tree shows four kinds of foldable row and they do not share a
default: sections and parts start expanded, while a workflow's steps and
a step's parts start expanded too. Only an explicit user toggle is
remembered, so a row that has never been touched keeps following its
kind's default when the model changes around it.

Storing one mapping of overrides rather than a set per kind keeps the
state in one place: a row is expanded iff its recorded state says so,
or, when it has none, iff its kind expands by default.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ExpansionState:
    """The explicit expand/collapse decisions for one document."""

    _overrides: dict[str, bool] = field(default_factory=dict)

    def is_expanded(self, row_class, uid: str) -> bool:
        """Whether the row *row_class* draws for *uid* is unfolded.

        The default is the row class's own ``default_expanded``; this
        only holds the decisions the user made, so a row nobody has
        touched keeps following whatever its class says.
        """
        explicit = self._overrides.get(uid)
        if explicit is not None:
            return explicit
        return getattr(row_class, "default_expanded", False)

    def toggle(self, row_class, uid: str) -> None:
        """Flips a row and remembers the result."""
        self._overrides[uid] = not self.is_expanded(row_class, uid)

    def expand(self, uid: str) -> bool:
        """Unfolds a row, returning whether anything changed."""
        if self._overrides.get(uid) is True:
            return False
        self._overrides[uid] = True
        return True

    def forget(self, uid: str) -> None:
        """Drops a row's explicit state, so it follows its default."""
        self._overrides.pop(uid, None)

    def clear(self) -> None:
        self._overrides.clear()

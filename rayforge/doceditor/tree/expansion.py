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

from collections.abc import Iterable
from dataclasses import dataclass, field

# Kinds that a user can fold, and whether they start expanded.
_DEFAULT_EXPANDED = {
    "section": True,
    "group": True,
    "workpiece": False,
    "workflow": True,
    "step": True,
}


@dataclass
class ExpansionState:
    """The explicit expand/collapse decisions for one document."""

    _overrides: dict[str, bool] = field(default_factory=dict)

    def is_expanded(self, kind: str, uid: str) -> bool:
        """Whether a row of *kind* with *uid* is unfolded."""
        explicit = self._overrides.get(uid)
        if explicit is not None:
            return explicit
        return _DEFAULT_EXPANDED.get(kind, False)

    def toggle(self, kind: str, uid: str) -> None:
        """Flips a row and remembers the result."""
        self._overrides[uid] = not self.is_expanded(kind, uid)

    def expand(self, uid: str) -> bool:
        """Unfolds a row, returning whether anything changed."""
        if self._overrides.get(uid) is True:
            return False
        self._overrides[uid] = True
        return True

    def expanded_uids(
        self, kinds: Iterable[tuple[str, str]]
    ) -> frozenset[str]:
        """The uids among *kinds* that are currently unfolded.

        The caller supplies the (kind, uid) pairs it is about to draw,
        because the default for an untouched row depends on its kind and
        only the caller knows which rows exist.
        """
        return frozenset(
            uid for kind, uid in kinds if self.is_expanded(kind, uid)
        )

    def forget(self, uid: str) -> None:
        """Drops a row's explicit state, so it follows its default."""
        self._overrides.pop(uid, None)

    def clear(self) -> None:
        self._overrides.clear()

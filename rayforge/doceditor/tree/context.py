"""The state one tree build needs, and the factory that uses it.

A row class builds its own spec and its own children; this context
carries the three things it cannot know: which rows are folded, which
uids are selected, and which rows already exist and can be reused.

Keeping the factory here means every row class constructs its siblings
the same way, so no central builder has to know the class of anything.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .expansion import ExpansionState
from .specs import NodeSpec

if TYPE_CHECKING:
    from .node import NodeRow


@dataclass
class RowContext:
    """Everything a row class needs to build itself and its children."""

    expansion: ExpansionState
    doc: Any = None
    selected: frozenset[str] = frozenset()
    callbacks: Any = None
    reuse: Callable[[tuple[str, str, str | None]], NodeRow | None] | None = (
        None
    )
    #: Rows this build has produced, so a caller can inspect them.
    rows: list[NodeRow] = field(default_factory=list)

    @classmethod
    def for_doc(
        cls,
        doc,
        expansion: ExpansionState,
        selected: Sequence[str],
        callbacks,
        reuse=None,
    ) -> RowContext:
        """A context for a whole-document build."""
        return cls(
            expansion=expansion,
            doc=doc,
            selected=frozenset(selected),
            callbacks=callbacks,
            reuse=reuse,
        )

    def is_expanded(self, row_class: type[NodeRow], uid: str) -> bool:
        """Whether a row of *row_class* is unfolded.

        The row class owns the default, so a new row kind only has to
        state ``default_expanded`` to get sensible behaviour.
        """
        return self.expansion.is_expanded(row_class, uid)

    def make(
        self, row_class: type[NodeRow], item: object, depth: int
    ) -> NodeRow:
        """One row for *item*, reusing the row already on screen.

        The spec is built first because it carries the identity the
        previous row is looked up by; only a row that is genuinely new
        costs a widget tree.
        """
        spec: NodeSpec = row_class.build_spec(item, depth, self)
        existing = self.reuse(spec.key) if self.reuse is not None else None
        if existing is not None and type(existing) is row_class:
            existing.apply_spec(spec)
            row = existing
        else:
            row = row_class(item, context=self, depth=depth)
        self.rows.append(row)
        return row

    def extend(
        self, row_class: type[NodeRow], items: Sequence[object], depth: int
    ) -> list[NodeRow]:
        """Rows for every item, in order, with their own children."""
        rows: list[NodeRow] = []
        for item in items:
            rows.append(self.make(row_class, item, depth))
            rows.extend(row_class.child_rows(item, depth + 1, self))
        return rows

"""Which tree rows are selected, and the anchor a range extends from.

Selection is a set of item uids because that is what the canvas, the
properties panel and the commands speak. The anchor — the row a
Shift-click measures from — has to be a row identity instead: the same
workpiece appears under Parts and under every step that targets it, and
only one of those rows is the one the user clicked. Rows are rebuilt on
every model change, so the anchor is stored as a
:attr:`NodeSpec.key` rather than as a row object and resolved against the
live rows when a range is needed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

from .specs import NodeSpec


class SelectionState:
    """The selected item uids plus the row a range extends from."""

    def __init__(self) -> None:
        self.uids: set[str] = set()
        self.anchor: tuple[str, str, str | None] | None = None

    def clear(self) -> None:
        self.uids.clear()
        self.anchor = None

    def replace(self, uids: Iterable[str]) -> None:
        """Replaces the selection without touching the anchor."""
        self.uids = set(uids)

    def set_uids(self, uids: Iterable[str]) -> bool:
        """Replaces the selected uids; returns whether they changed."""
        new = set(uids)
        if new == self.uids:
            return False
        self.uids = new
        return True

    def select(
        self,
        spec: NodeSpec,
        *,
        extend: bool,
        toggle: bool,
        rows: Sequence[NodeSpec],
        multi_selectable: Callable[[NodeSpec], bool],
    ) -> None:
        """Applies a plain, Shift or Ctrl click on *spec*.

        ``rows`` is the visible spec list in display order, which is what
        a range is measured against. Shift replaces the selection with
        the range unless Ctrl is also held, in which case the range is
        added.
        """
        multi = multi_selectable(spec)
        if extend and multi and self.anchor is not None:
            range_uids = self._uids_in_range(spec, rows, multi_selectable)
            if range_uids is not None:
                if toggle:
                    self.uids |= range_uids
                else:
                    self.uids = range_uids
                return
        if toggle and multi:
            if spec.uid in self.uids:
                self.uids.discard(spec.uid)
            else:
                self.uids.add(spec.uid)
        else:
            self.uids = {spec.uid}
        self.anchor = spec.key if multi else None

    def _uids_in_range(
        self,
        target: NodeSpec,
        rows: Sequence[NodeSpec],
        multi_selectable: Callable[[NodeSpec], bool],
    ) -> set[str] | None:
        """The selectable item uids between the anchor and *target*."""
        anchor = self.anchor
        if anchor is None:
            return None
        keys = [spec.key for spec in rows]
        try:
            start = keys.index(anchor)
            end = keys.index(target.key)
        except ValueError:
            return None
        if start > end:
            start, end = end, start
        return {
            spec.uid
            for spec in rows[start : end + 1]
            if multi_selectable(spec)
        }

    def is_selected(self, uid: str) -> bool:
        return uid in self.uids

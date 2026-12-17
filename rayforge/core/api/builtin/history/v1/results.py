"""Result values for the ``history`` v1 API."""

from dataclasses import dataclass


@dataclass(frozen=True)
class HistoryResult:
    """Whether an undo or redo step was available."""

    done: bool

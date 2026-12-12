"""The target a step operates on, with an optional source-layer scope."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class StepTarget:
    """A document item a step runs for, and the geometry it selects.

    ``uid`` names a part or a group. An empty ``source_layer_ids`` selects
    every part inside the target. A non-empty tuple selects only the parts
    whose source coverage includes one of those layer ids, which is what
    lets several operations share one physical part while each runs its
    own source layer.

    A step keeps at most one target per uid, so a target's scope is the
    scope of that step's work for the item rather than a second assignment.
    """

    uid: str
    source_layer_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serializes the target to a dictionary."""
        result: dict[str, Any] = {"uid": self.uid}
        if self.source_layer_ids:
            result["source_layer_ids"] = list(self.source_layer_ids)
        return result

    @classmethod
    def from_dict(cls, data: Any) -> StepTarget:
        """Deserializes a target from a dictionary or a plain uid."""
        if isinstance(data, str):
            return cls(uid=data)
        return cls(
            uid=data["uid"],
            source_layer_ids=tuple(data.get("source_layer_ids") or ()),
        )

    def covers(self, layer_ids: Iterable[str]) -> bool:
        """Whether this target selects geometry from *layer_ids*."""
        if not self.source_layer_ids:
            return True
        return bool(set(self.source_layer_ids) & set(layer_ids))

    def merge(self, other: StepTarget) -> StepTarget:
        """A target with the union of both scopes.

        An empty scope means every part, so merging it with a narrower
        scope keeps the wider meaning rather than silently dropping work.
        """
        if not self.source_layer_ids or not other.source_layer_ids:
            return StepTarget(self.uid)
        return StepTarget(
            self.uid,
            tuple(
                dict.fromkeys(
                    (*self.source_layer_ids, *other.source_layer_ids)
                )
            ),
        )


def merge_targets(targets: Iterable[StepTarget]) -> list[StepTarget]:
    """The targets in first-seen order, with duplicate uids merged."""
    merged: dict[str, StepTarget] = {}
    order: list[str] = []
    for target in targets:
        if target.uid in merged:
            merged[target.uid] = merged[target.uid].merge(target)
        else:
            merged[target.uid] = target
            order.append(target.uid)
    return [merged[uid] for uid in order]

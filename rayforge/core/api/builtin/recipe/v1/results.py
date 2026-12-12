"""Result values for the ``recipe`` v1 API."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RecipeInfo:
    """One saved material recipe."""

    uid: str
    name: str
    description: str
    step_types: tuple[str, ...]
    material_uid: str | None
    min_thickness_mm: float | None
    max_thickness_mm: float | None
    settings: dict[str, Any]

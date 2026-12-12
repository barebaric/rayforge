"""Parameters for the ``recipe`` v1 API."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ApplyRecipeParams:
    """Apply a recipe to a step."""

    step_uid: str
    recipe_uid: str

    def __post_init__(self) -> None:
        if not self.step_uid:
            raise ValueError("step_uid is required")
        if not self.recipe_uid:
            raise ValueError("recipe_uid is required")

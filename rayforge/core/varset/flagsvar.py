from collections.abc import Callable
from gettext import gettext as _
from typing import Any

from .var import Var


class FlagsVar(Var[int]):
    """A variable that represents any combination of named bit flags.

    ``choices`` is a list of ``(label, mask)`` pairs. The UI shows one
    toggle per choice and stores the bitwise OR of the active masks.
    """

    display_name = _("Flags")

    def __init__(
        self,
        key: str,
        label: str,
        choices: list[tuple[str, int]],
        description: str | None = None,
        default: int = 0,
        value: int | None = None,
        *,
        visible_when: "Callable[[dict[str, Any]], bool] | None" = None,
        sensitive_when: "Callable[[dict[str, Any]], bool] | None" = None,
    ):
        self.choices = list(choices)
        self._all_mask = 0
        for _choice_label, mask in self.choices:
            self._all_mask |= int(mask)

        def _flags_validator(val: int | None):
            if val is not None and int(val) & ~self._all_mask:
                raise ValueError(
                    f"Value '{val}' has bits outside '{self.key}'"
                )

        super().__init__(
            key=key,
            label=label,
            var_type=int,
            description=description,
            default=default,
            value=value,
            validator=_flags_validator,
            visible_when=visible_when,
            sensitive_when=sensitive_when,
        )

    def to_dict(self, include_value: bool = False) -> dict[str, Any]:
        data = super().to_dict(include_value=include_value)
        data.update({"choices": self.choices})
        return data

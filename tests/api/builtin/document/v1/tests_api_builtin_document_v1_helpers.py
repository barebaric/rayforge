"""Tests for the internal document API helpers."""

from typing import cast

from blinker import Signal

from rayforge.core.api.builtin.document.v1.helpers import DictValueCommand
from rayforge.core.step import Step


class FakeStep:
    """The step surface DictValueCommand uses."""

    def __init__(self):
        self.per_step_transformers_dicts = [{"name": "X", "passes": 1}]
        self.per_workpiece_transformers_dicts = [{"name": "X", "passes": 1}]
        self.per_step_transformer_changed = Signal()
        self.updated = Signal()


def test_dict_value_command_chooses_the_signal_by_identity():
    step = FakeStep()
    target = step.per_workpiece_transformers_dicts[0]
    seen: list[str] = []
    step.per_step_transformer_changed.connect(
        lambda sender: seen.append("step"), weak=False
    )
    step.updated.connect(lambda sender: seen.append("updated"), weak=False)
    command = DictValueCommand(
        cast(Step, step), target, "passes", 2, "Set passes"
    )

    command.execute()

    assert target["passes"] == 2
    assert seen == ["updated"]

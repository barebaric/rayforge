"""Cache-invalidation contracts that step types must honour.

The pipeline folds a step's assembler parameters into the workpiece
compute token. A step type that wires a real assembler but leaves the
hook at its base implementation produces a token that cannot change
when the assembler inputs do, so an edit returns the cached toolpath.
That failure is silent, which is why it is checked here instead of
being left to each implementer's memory.
"""

from rayforge.core.step import Step
from rayforge.core.step_registry import step_registry


def _wires_its_own_assembler(step_cls: type[Step]) -> bool:
    """Whether the class builds a compute payload beyond the base.

    A step that inherits ``build_compute_payload`` unchanged uses the
    base contour assembler, whose inputs the generic step parameters
    already cover.
    """
    return step_cls.build_compute_payload is not Step.build_compute_payload


def _overrides_token_params(step_cls: type[Step]) -> bool:
    return step_cls.assembler_token_params is not Step.assembler_token_params


def test_every_assembler_step_reports_token_params():
    """A step with its own assembler must describe its assembler inputs.

    ``assembler_token_params`` defaults to ``None`` so that steps
    without an assembler keep their token stable. A step that does
    build an assembler spec has to override it; otherwise changing a
    spec input — cut side, tool diameter, scan angle — never
    invalidates the cached toolpath.
    """
    offenders = [
        name
        for name, step_cls in step_registry.all_steps().items()
        if _wires_its_own_assembler(step_cls)
        and not _overrides_token_params(step_cls)
    ]
    assert offenders == [], (
        "These steps build their own assembler spec but do not override "
        f"assembler_token_params: {offenders}"
    )

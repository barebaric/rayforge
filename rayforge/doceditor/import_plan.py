"""How one import's work becomes a workflow.

A source file gives an import its layers, and every layer is an
operation: one step. This module decides the order those steps run in
and which parts each one covers, without touching a document or GTK, so
the import dialog can show the plan before it is applied.

The plan is structural. It says *what* runs in which order; creating the
steps (and their settings) is the caller's business, because that needs
the step registry and the editor's context.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from gettext import gettext as _

from ..core.group import Group
from ..core.item import DocItem
from ..core.vectorization_spec import RunOrder
from ..core.workpiece import WorkPiece
from ..image.structures import SourceLayerInfo


@dataclass
class LayerStep:
    """One step of the plan: a layer's work, and the parts it covers.

    Attributes:
        layer_id: The source layer this step comes from.
        name: The layer's name, which becomes the step's name.
        targets: The parts the step runs for, in import order.
        engraving: True when the layer is engraving work, which makes it
                   run before the cutting layers.
    """

    layer_id: str
    name: str
    targets: list[WorkPiece] = field(default_factory=list)
    engraving: bool = False
    settings: dict | None = None


@dataclass
class ImportPlan:
    """What an import creates, in the order the work runs.

    Attributes:
        structure: The workflow structure the steps belong in.
        steps: One step per source layer, in run order.
        run_order: The order that was chosen, after AUTO is resolved.
        one_workflow: False for an import that keeps one workflow per
                      layer, which is what an import without a run order
                      asks for.
    """

    structure: str
    steps: list[LayerStep] = field(default_factory=list)
    run_order: RunOrder = RunOrder.LAYER_BY_LAYER
    one_workflow: bool = True


def plan_import(
    items: list[DocItem],
    source_layers: list[SourceLayerInfo],
    run_order: RunOrder | None,
) -> ImportPlan:
    """Derives the workflow an import creates from what it imported.

    A spec without a run order keeps the old behaviour: one workflow per
    layer. Otherwise the import builds one workflow whose steps are the
    layers, and the order they run in follows ``run_order``: ``AUTO``
    runs part by part when a group spans more than one layer, and layer
    by layer otherwise.

    Args:
        items: The imported items, groups included.
        source_layers: The layers the import found, each listing its
                       parts.
        run_order: The chosen order, or None for one workflow per layer.
    """
    if run_order is None:
        return ImportPlan(structure="", steps=[], one_workflow=False)

    steps = [
        LayerStep(
            layer_id=layer.layer_id or "",
            name=layer.name,
            targets=list(layer.workpieces),
            engraving=_is_engraving(layer),
            settings=layer.settings,
        )
        for layer in source_layers
        if layer.workpieces
    ]
    order = _resolve(run_order, items, steps)
    steps = _ordered(steps, order)
    return ImportPlan(
        structure=_structure_for(order),
        steps=steps,
        run_order=order,
        one_workflow=True,
    )


def _resolve(
    run_order: RunOrder,
    items: list[DocItem],
    steps: list[LayerStep],
) -> RunOrder:
    """Turns AUTO into the order that suits the imported content."""
    if run_order is not RunOrder.AUTO:
        return run_order
    return (
        RunOrder.PART_BY_PART
        if _a_group_spans_layers(items)
        else RunOrder.LAYER_BY_LAYER
    )


def _a_group_spans_layers(items: list[DocItem]) -> bool:
    """Whether one group holds parts from more than one source layer."""
    for item in _walk(items):
        if not isinstance(item, Group):
            continue
        layers = {
            part.source_segment.layer_id
            for part in item.all_workpieces
            if part.source_segment is not None
        }
        if len(layers) > 1:
            return True
    return False


def _walk(items: list[DocItem]):
    for item in items:
        yield item
        if isinstance(item, Group):
            yield from _walk(item.children)


def _ordered(steps: list[LayerStep], order: RunOrder) -> list[LayerStep]:
    """Engraving first, then the cutting layers, in import order."""
    engraving = [step for step in steps if step.engraving]
    cutting = [step for step in steps if not step.engraving]
    if order is RunOrder.PART_BY_PART:
        return steps
    return engraving + cutting


def _structure_for(order: RunOrder) -> str:
    """The structure whose execution matches the derived order."""
    if order is RunOrder.PART_BY_PART:
        return "WorkflowByPartAdvanced"
    return "WorkflowByStepAdvanced"


def _is_engraving(layer: SourceLayerInfo) -> bool:
    """Whether a layer is engraving work rather than cutting.

    What the work is comes from the source, not from the geometry: an
    image layer engraves, and a color rule says which step a color's
    work belongs to. Anything else cuts. Guessing from the geometry
    would need the part's outline, which an import does not have before
    the document provides its context.
    """
    return bool(layer.settings and layer.settings.get("_is_image_layer"))


def describe_plan(plan: ImportPlan) -> str:
    """One line saying what the plan will create, for the dialog."""
    if not plan.one_workflow:
        return _("One workflow per layer")
    if plan.run_order is RunOrder.PART_BY_PART:
        return _("One workflow; each part runs the steps of its layers")
    return _("One workflow; the layers run in order")

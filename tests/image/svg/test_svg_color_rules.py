"""
Integration tests for SVG color rules (color -> step type).

These exercise the full import flow: importing an SVG by color source
produces layers whose color is matched against color rules when default
steps are added, yielding the configured step type.
"""

from pathlib import Path

import pytest

from rayforge import config
from rayforge.core.color_preset import (
    ColorPreset,
    get_color_preset_mgr,
    reset_color_preset_mgr,
)
from rayforge.core.import_spec import ImportSpec, LayerImportMode, RunOrder
from rayforge.core.vectorization_spec import (
    LayerSource,
    PassthroughSpec,
)
from rayforge.core.workpiece import WorkPiece
from rayforge.doceditor.file_cmd import FileCmd
from rayforge.doceditor.step_cmd import StepCmd
from rayforge.image.svg.importer import SvgImporter
from rayforge.image.svg.svg_vector import SvgVectorImporter

SVG_COLORS = b"""
<svg width="100mm" height="100mm" viewBox="0 0 100 100"
     xmlns="http://www.w3.org/2000/svg">
    <rect x="0" y="0" width="10" height="10" fill="#ff0000"/>
    <rect x="50" y="50" width="10" height="10" fill="#00ff00"/>
</svg>
"""


@pytest.fixture
def color_rules(tmp_path, monkeypatch):
    """
    Points the color preset manager at a temporary directory so tests
    can add rules without touching the real user configuration.
    """
    reset_color_preset_mgr()
    monkeypatch.setattr(
        config, "USER_COLOR_PRESETS_DIR", tmp_path / "color_presets"
    )
    yield get_color_preset_mgr()
    reset_color_preset_mgr()


def _step_type_of_color(color: str) -> str | None:
    """The step class the colour rules give a colour."""
    preset = get_color_preset_mgr().get_preset(color)
    return preset.step_type if preset is not None else None


def _step_type_names(workflow) -> list:
    return [type(s).__name__ for s in workflow.steps]


def _import_color_workflows(editor) -> list:
    """Builds one attached workflow per imported source color."""
    importer = SvgVectorImporter(SVG_COLORS, Path("colors.svg"))
    spec = ImportSpec(
        PassthroughSpec(layer_source=LayerSource.COLORS),
        layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
        run_order=RunOrder.LAYER_BY_LAYER,
    )
    import_result = importer.get_doc_items(spec)
    assert import_result is not None
    payload = import_result.payload
    assert payload is not None

    doc = editor.doc
    workflows = []
    for info in payload.source_layers:
        workpieces = [
            item
            for item in payload.items
            if isinstance(item, WorkPiece)
            and item.source_segment is not None
            and item.source_segment.layer_id == info.layer_id
        ]
        workflow = editor.workflow.create_for_source_layer(
            doc.setups[0], info, workpieces
        )
        assert workflow is not None
        doc.add_child(workflow)
        for wp in workpieces:
            doc.add_child(wp)
        workflows.append(workflow)
    return workflows


@pytest.mark.asyncio
async def test_color_rule_creates_configured_step(doc_editor, color_rules):
    """Red maps to EngraveStep; green is unmatched (default Contour)."""
    color_rules.add_preset(
        ColorPreset(color="#ff0000", step_type="EngraveStep")
    )

    workflows = _import_color_workflows(doc_editor)
    StepCmd(doc_editor).add_default_steps_for_workflows(workflows)

    # The source layer's color now colors the step rather than the
    # workflow, so the layer is found by the color its step carries.
    by_name = {workflow.name: workflow for workflow in workflows}
    assert _step_type_names(by_name["Color #ff0000"]) == ["EngraveStep"]
    assert _step_type_names(by_name["Color #00ff00"]) == ["ContourStep"]


@pytest.mark.asyncio
async def test_no_rules_uses_default_behavior(doc_editor, color_rules):
    """Without any color rules, the default Contour step is added."""
    workflows = _import_color_workflows(doc_editor)
    StepCmd(doc_editor).add_default_steps_for_workflows(workflows)

    for workflow in workflows:
        assert _step_type_names(workflow) == ["ContourStep"]


@pytest.mark.asyncio
async def test_unavailable_step_type_falls_back(
    doc_editor, color_rules, caplog
):
    """A rule pointing at an unregistered step type falls back gracefully."""
    color_rules.add_preset(
        ColorPreset(color="#ff0000", step_type="DoesNotExistStep")
    )

    workflows = _import_color_workflows(doc_editor)
    with caplog.at_level("WARNING"):
        StepCmd(doc_editor).add_default_steps_for_workflows(workflows)

    red = next(
        workflow for workflow in workflows if workflow.name == "Color #ff0000"
    )
    assert _step_type_names(red) == ["ContourStep"]
    assert any("DoesNotExistStep" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_rule_not_applied_to_layer_source_import(
    doc_editor, color_rules
):
    """
    Color rules must not match layers imported by SVG layer name, even
    if the layer happens to carry the default palette color.
    """
    color_rules.add_preset(
        ColorPreset(color="#00ccff", step_type="EngraveStep")
    )

    svg = b"""
    <svg width="100mm" height="100mm" viewBox="0 0 100 100"
         xmlns="http://www.w3.org/2000/svg">
        <g id="g1"><rect x="0" y="0" width="10" height="10"/></g>
    </svg>
    """
    importer = SvgVectorImporter(svg, Path("layer.svg"))
    spec = ImportSpec(
        PassthroughSpec(layer_source=LayerSource.LAYERS),
        layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
        run_order=RunOrder.LAYER_BY_LAYER,
    )
    import_result = importer.get_doc_items(spec)
    assert import_result is not None
    payload = import_result.payload
    assert payload is not None

    doc = doc_editor.doc
    workflows = []
    for info in payload.source_layers:
        workpieces = [
            item
            for item in payload.items
            if isinstance(item, WorkPiece)
            and item.source_segment is not None
            and item.source_segment.layer_id == info.layer_id
        ]
        workflow = doc_editor.workflow.create_for_source_layer(
            doc.setups[0], info, workpieces
        )
        assert workflow is not None
        doc.add_child(workflow)
        for wp in workpieces:
            doc.add_child(wp)
        workflows.append(workflow)

    StepCmd(doc_editor).add_default_steps_for_workflows(workflows)

    for workflow in workflows:
        # Default behavior, never the color rule's EngraveStep.
        assert "EngraveStep" not in _step_type_names(workflow)


@pytest.mark.asyncio
async def test_color_rule_via_full_commit_flow(
    doc_editor, color_rules, task_mgr
):
    """
    Reproduces the real import path: commit items to the document via
    FileCmd._finalize_import_on_main_thread, then verify the color rule
    was applied to the resulting layers.
    """

    color_rules.add_preset(
        ColorPreset(color="#ff0000", step_type="EngraveStep")
    )

    # The dialog supplies the colour-rule lookup; a spec built by hand
    # must do the same, or the rule never reaches phase 5.
    spec = ImportSpec(
        PassthroughSpec(layer_source=LayerSource.COLORS),
        layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
        step_type_of_color=_step_type_of_color,
        run_order=RunOrder.LAYER_BY_LAYER,
    )
    importer = SvgImporter(SVG_COLORS, Path("colors.svg"))
    import_result = importer.get_doc_items(spec)
    assert import_result is not None
    payload = import_result.payload
    assert payload is not None

    file_cmd = FileCmd(doc_editor, task_mgr)
    file_cmd._finalize_import_on_main_thread(
        payload, Path("colors.svg"), None, spec
    )

    (workflow,) = doc_editor.doc.workflows
    by_name = {step.name: step for step in workflow.steps}
    # One workflow holds a step per colour; the rule decides that
    # colour's step type, and the unmatched colour keeps the default.
    assert type(by_name["Engrave #ff0000"]).__name__ == "EngraveStep"
    assert type(by_name["Contour #00ff00"]).__name__ == "ContourStep"

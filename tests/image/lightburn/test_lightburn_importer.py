"""Tests for the LightBurn (.lbrn / .lbrn2) importer."""

import math
from pathlib import Path
from typing import Any, cast

import pytest
from raygeo.geo import Matrix

from rayforge.core.group import Group
from rayforge.core.import_spec import ImportSpec, LayerImportMode
from rayforge.core.step_registry import step_registry
from rayforge.core.vectorization_spec import (
    PassthroughSpec,
)
from rayforge.core.workflow import WorkflowByStep
from rayforge.core.workpiece import WorkPiece
from rayforge.image.assembler import ItemAssembler
from rayforge.image.dither import DitherAlgorithm
from rayforge.image.lightburn.importer import (
    LightBurnImporter,
    _apply_xform_to_geo,
    _build_ellipse,
    _build_path_from_verts_and_prims,
    _build_rect,
    _build_step_config,
    _parse_prims,
    _parse_verts,
    _parse_xform,
)
from rayforge.image.registry import importer_registry
from rayforge.image.structures import (
    ImportManifest,
    ParsingResult,
    VectorizationResult,
)

ASSETS = Path(__file__).parent / "assets"


def _load(name: str) -> bytes:
    return (ASSETS / name).read_bytes()


# --- Unit tests for parser helpers ---


class TestParseXForm:
    def test_identity(self):
        m = _parse_xform("1 0 0 1 0 0")
        assert m.is_identity()

    def test_translation(self):
        m = _parse_xform("1 0 0 1 100 50")
        assert not m.is_identity()
        tx, ty = m.get_translation()
        assert abs(tx - 100.0) < 1e-6
        assert abs(ty - 50.0) < 1e-6

    def test_scale(self):
        m = _parse_xform("2 0 0 3 0 0")
        sx, sy = m.get_scale()
        assert abs(abs(sx) - 2.0) < 1e-6
        assert abs(abs(sy) - 3.0) < 1e-6

    def test_rotation(self):
        angle = 45.0
        rad = math.radians(angle)
        c, s = math.cos(rad), math.sin(rad)
        m = _parse_xform(f"{c} {s} {-s} {c} 0 0")
        rot = m.get_rotation()
        assert abs(rot - angle) < 1.0

    def test_invalid_returns_identity(self):
        m = _parse_xform("1 2 3")
        assert m.is_identity()

    def test_empty_returns_identity(self):
        m = _parse_xform("")
        assert m.is_identity()


class TestParseVerts:
    def test_single_vertex(self):
        verts = _parse_verts("V 10 20")
        assert len(verts) == 1
        assert abs(verts[0]["x"] - 10.0) < 1e-6
        assert abs(verts[0]["y"] - 20.0) < 1e-6

    def test_multiple_vertices(self):
        verts = _parse_verts("V 0 0 V 10 10 V 20 0")
        assert len(verts) == 3
        assert abs(verts[2]["x"] - 20.0) < 1e-6

    def test_negative_coordinates(self):
        verts = _parse_verts("V -10 -20 V 0 0")
        assert len(verts) == 2
        assert abs(verts[0]["x"] - (-10.0)) < 1e-6

    def test_with_control_points(self):
        verts = _parse_verts("V 0 0 c0x10c0y20c1x30c1y40 V 50 60")
        assert len(verts) == 2
        v0 = verts[0]
        assert v0.get("c0x") == 10.0
        assert v0.get("c0y") == 20.0
        assert v0.get("c1x") == 30.0
        assert v0.get("c1y") == 40.0

    def test_empty(self):
        verts = _parse_verts("")
        assert len(verts) == 0

    def test_scientific_notation(self):
        verts = _parse_verts("V 1e-5 2e+3")
        assert len(verts) == 1
        assert abs(verts[0]["x"] - 1e-5) < 1e-9
        assert abs(verts[0]["y"] - 2000.0) < 1e-9


class TestParsePrims:
    def test_line_prims(self):
        prims = _parse_prims("L 0 1 L 1 2")
        assert len(prims) == 2
        assert prims[0] == ("L", 0, 1)
        assert prims[1] == ("L", 1, 2)

    def test_bezier_prims(self):
        prims = _parse_prims("B 0 1 B 2 3")
        assert len(prims) == 2
        assert prims[0] == ("B", 0, 1)
        assert prims[1] == ("B", 2, 3)

    def test_mixed_prims(self):
        prims = _parse_prims("L 0 1 B 1 2 L 2 3")
        assert len(prims) == 3
        assert prims[0] == ("L", 0, 1)
        assert prims[1] == ("B", 1, 2)
        assert prims[2] == ("L", 2, 3)

    def test_empty(self):
        prims = _parse_prims("")
        assert len(prims) == 0


# --- Unit tests for geometry builders ---


class TestBuildRect:
    def test_simple_rect(self):
        geo = _build_rect(100, 50, 0)
        assert not geo.is_empty()
        min_x, min_y, max_x, max_y = geo.rect()
        assert abs(min_x - (-50.0)) < 1e-6
        assert abs(min_y - (-25.0)) < 1e-6
        assert abs(max_x - 50.0) < 1e-6
        assert abs(max_y - 25.0) < 1e-6

    def test_rounded_rect(self):
        geo = _build_rect(100, 50, 5)
        assert not geo.is_empty()

    def test_zero_size(self):
        geo = _build_rect(0, 0, 0)
        assert geo.is_empty()


class TestBuildEllipse:
    def test_circle(self):
        geo = _build_ellipse(50, 50)
        assert not geo.is_empty()
        min_x, min_y, _max_x, _max_y = geo.rect()
        assert abs(min_x - (-50.0)) < 1.0
        assert abs(min_y - (-50.0)) < 1.0

    def test_ellipse(self):
        geo = _build_ellipse(100, 50)
        assert not geo.is_empty()
        min_x, min_y, _max_x, _max_y = geo.rect()
        assert abs(min_x - (-100.0)) < 1.0
        assert abs(min_y - (-50.0)) < 1.0

    def test_zero_radius(self):
        assert _build_ellipse(0, 0).is_empty()
        assert _build_ellipse(-1, 5).is_empty()


class TestBuildStepConfig:
    def test_empty_cs_returns_none(self):
        assert _build_step_config({}) is None

    def test_power_mapping(self):
        cs = {"maxPower": 80}
        config = _build_step_config(cs)
        assert config is not None
        assert config == {"power": 0.8}

    def test_speed_mapping(self):
        cs = {"speed": 100}
        config = _build_step_config(cs)
        assert config is not None
        assert config == {"cut_speed": 6000}

    def test_kerf_mapping(self):
        cs = {"kerf": 0.06}
        config = _build_step_config(cs)
        assert config is not None
        assert config == {"offset_mm": 0.03}

    def test_dot_width_mapping_halves_value(self):
        # LightBurn's dotWidth is the total shortening per run; raygeo's
        # dot_width_correction_mm is applied at each end, so the importer
        # halves the value on the way through.
        cs = {"dotWidth": 0.08}
        config = _build_step_config(cs)
        assert config is not None
        assert config == {"dot_width_correction_mm": 0.04}

    def test_min_power_mapping(self):
        cs = {"minPower": 10}
        config = _build_step_config(cs)
        assert config is not None
        assert config == {"min_power_level": 0.1}

    def test_interval_mapping(self):
        cs = {"interval": 0.04}
        config = _build_step_config(cs)
        assert config is not None
        assert config == {"line_interval_mm": 0.04}

    def test_angle_mapping(self):
        cs = {"angle": 45}
        config = _build_step_config(cs)
        assert config is not None
        assert config == {"scan_angle": 45.0}

    def test_num_passes_mapping(self):
        cs = {"numPasses": 3}
        config = _build_step_config(cs)
        assert config is not None
        assert config == {"passes": 3}

    @pytest.mark.parametrize(
        "mode, algorithm",
        [
            ("dithered", "FLOYD_STEINBERG"),
            ("atkinson", "ATKINSON"),
            ("stucki", "STUCKI"),
            ("jarvis", "JARVIS_JUDICE_NINKE"),
            ("ordered", "BAYER8"),
            ("newsprint", "NEWSPRINT"),
        ],
    )
    def test_dither_mode_mapping(self, mode, algorithm):
        config = _build_step_config({"ditherMode": mode})
        assert config == {
            "depth_mode": "DITHER",
            "dither_algorithm": algorithm,
        }

    def test_halftone_mapping_converts_cells_per_inch(self):
        cs = {
            "ditherMode": "halftone",
            "cellsPerInch": 50,
            "halftoneAngle": 22.5,
        }
        config = _build_step_config(cs)
        assert config is not None
        assert config["depth_mode"] == "DITHER"
        assert config["dither_algorithm"] == "HALFTONE"
        assert config["halftone_cell_mm"] == pytest.approx(25.4 / 50)
        assert config["halftone_angle"] == 22.5

    def test_halftone_settings_ignored_for_other_modes(self):
        cs = {"ditherMode": "stucki", "cellsPerInch": 50, "halftoneAngle": 9}
        config = _build_step_config(cs)
        assert config is not None
        assert "halftone_cell_mm" not in config
        assert "halftone_angle" not in config

    def test_threshold_mode_maps_to_constant_power(self):
        config = _build_step_config({"ditherMode": "threshold"})
        assert config == {"depth_mode": "CONSTANT_POWER", "threshold": 128}

    def test_grayscale_mode_maps_to_variable_power(self):
        config = _build_step_config({"ditherMode": "grayscale"})
        assert config == {"depth_mode": "POWER_MODULATION"}

    def test_unknown_dither_mode_is_ignored(self):
        assert _build_step_config({"ditherMode": "sketch"}) is None

    def test_all_keys(self):
        cs = {"maxPower": 70, "speed": 6.66667, "kerf": 0.06, "numPasses": 2}
        config = _build_step_config(cs)
        assert config is not None
        assert config["power"] == 0.7
        assert config["cut_speed"] == 400
        assert config["offset_mm"] == 0.03
        assert config["passes"] == 2


class TestBuildPath:
    def test_line_closed(self):
        verts: list[dict[str, float]] = [
            {"x": 0.0, "y": 0.0},
            {"x": 10.0, "y": 0.0},
            {"x": 10.0, "y": 10.0},
        ]
        prims = [("L", 0, 1), ("L", 1, 2), ("L", 2, 0)]
        geo = _build_path_from_verts_and_prims(
            verts, prims, "L 0 1 L 1 2 L 2 0"
        )
        assert not geo.is_empty()

    def test_lineclosed_string(self):
        verts: list[dict[str, float]] = [
            {"x": 0.0, "y": 0.0},
            {"x": 10.0, "y": 0.0},
            {"x": 10.0, "y": 10.0},
            {"x": 0.0, "y": 10.0},
        ]
        geo = _build_path_from_verts_and_prims(verts, [], "LineClosed")
        assert not geo.is_empty()

    def test_empty_verts(self):
        geo = _build_path_from_verts_and_prims([], [], "")
        assert geo.is_empty()

    def test_single_vert_lineclosed(self):
        verts: list[dict[str, float]] = [{"x": 5.0, "y": 5.0}]
        geo = _build_path_from_verts_and_prims(verts, [], "LineClosed")
        assert not geo.is_empty()

    def test_bezier(self):
        verts: list[dict[str, float]] = [
            {
                "x": 0.0,
                "y": 0.0,
                "c0x": 10.0,
                "c0y": 0.0,
                "c1x": 10.0,
                "c1y": 0.0,
            },
            {
                "x": 20.0,
                "y": 0.0,
                "c1x": 20.0,
                "c1y": 10.0,
                "c0x": 20.0,
                "c0y": 10.0,
            },
        ]
        prims = [("B", 0, 1)]
        geo = _build_path_from_verts_and_prims(verts, prims, "B 0 1")
        assert not geo.is_empty()

    def test_bezier_missing_controls_falls_back_to_line(self):
        verts: list[dict[str, float]] = [
            {"x": 0.0, "y": 0.0},
            {"x": 10.0, "y": 10.0},
        ]
        prims = [("B", 0, 1)]
        geo = _build_path_from_verts_and_prims(verts, prims, "B 0 1")
        assert not geo.is_empty()


class TestApplyXFormToGeo:
    def test_translation(self):
        geo = _build_rect(10, 10, 0)
        xform = _parse_xform("1 0 0 1 100 50")
        geo = _apply_xform_to_geo(geo, xform)
        min_x, min_y, _max_x, _max_y = geo.rect()
        assert abs(min_x - 95.0) < 1e-6
        assert abs(min_y - 45.0) < 1e-6

    def test_identity(self):
        geo = _build_rect(10, 10, 0)
        orig = geo.copy()
        xform = Matrix()
        geo = _apply_xform_to_geo(geo, xform)
        rects_match = geo.rect() == orig.rect()
        assert rects_match


# --- Integration tests for the importer ---


class TestLightBurnImporter:
    def _import(self, filename: str) -> LightBurnImporter:
        data = _load(filename)
        return LightBurnImporter(data, source_file=ASSETS / filename)

    @staticmethod
    def _workflows_from_payload(payload) -> list:
        """Builds detached workflows exactly like FileCmd does on import."""
        workflows = []
        for info in payload.source_layers:
            workflow = WorkflowByStep(name=info.name)
            if info.color:
                workflow.set_color(info.color)
            if info.settings:
                ItemAssembler.apply_settings_to_workflow(
                    workflow, info.name, info.settings
                )
            workflows.append(workflow)
        return workflows

    def test_new_layers_get_distinct_colors(self):
        importer = self._import("multi_layer.lbrn2")
        spec = ImportSpec(
            PassthroughSpec(), layer_import_mode=LayerImportMode.NEW_WORKFLOWS
        )
        result = importer.get_doc_items(spec)
        assert result is not None and result.payload is not None
        colors = [info.color for info in result.payload.source_layers]
        assert len(colors) == 2
        assert len(set(colors)) == 2

    def test_group_children_keep_their_own_layers(self):
        data = b"""<Project>
            <CutSetting type="Cut">
                <index Value="0"/><name Value="C00"/>
            </CutSetting>
            <CutSetting type="Cut">
                <index Value="2"/><name Value="C02"/>
            </CutSetting>
            <Shape Type="Group">
                <XForm>1 0 0 1 100 0</XForm>
                <Children>
                    <Shape Type="Ellipse" CutIndex="0" Rx="1" Ry="1">
                        <XForm>1 0 0 1 0 0</XForm>
                    </Shape>
                    <Shape Type="Group" CutIndex="0">
                        <XForm>1 0 0 1 0 50</XForm>
                        <Children>
                            <Shape Type="Rect" CutIndex="2" W="10" H="10">
                                <XForm>1 0 0 1 0 0</XForm>
                            </Shape>
                        </Children>
                    </Shape>
                </Children>
            </Shape>
        </Project>"""
        importer = LightBurnImporter(data, source_file=Path("group.lbrn2"))
        assert importer.parse() is not None
        layers = importer._geometries_by_layer
        assert set(layers) == {"0", "2"}
        assert layers["0"].rect() == pytest.approx((99, -1, 101, 1))
        assert layers["2"].rect() == pytest.approx((95, 45, 105, 55))

    def test_layers_follow_cut_priority(self):
        data = b"""<Project>
            <CutSetting type="Cut">
                <index Value="0"/><name Value="C00"/><priority Value="1"/>
            </CutSetting>
            <CutSetting type="Cut">
                <index Value="2"/><name Value="C02"/><priority Value="0"/>
            </CutSetting>
            <Shape Type="Rect" CutIndex="0" W="10" H="10">
                <XForm>1 0 0 1 0 0</XForm>
            </Shape>
            <Shape Type="Rect" CutIndex="2" W="10" H="10">
                <XForm>1 0 0 1 50 0</XForm>
            </Shape>
        </Project>"""
        importer = LightBurnImporter(data, source_file=Path("order.lbrn2"))
        parse_result = importer.parse()
        assert parse_result is not None
        assert [la.layer_id for la in parse_result.layers] == ["2", "0"]

    def test_path_reuses_shared_vertices_and_primitives(self):
        data = b"""<Project>
            <Shape Type="Path" CutIndex="0" VertID="0" PrimID="0">
                <XForm>1 0 0 1 0 0</XForm>
                <VertList>V0 0V10 0V10 10</VertList>
                <PrimList>L0 1L1 2L2 0</PrimList>
            </Shape>
            <Shape Type="Path" CutIndex="0" VertID="0" PrimID="0">
                <XForm>1 0 0 1 100 0</XForm>
            </Shape>
            <Shape Type="Path" CutIndex="0" VertID="7" PrimID="7">
                <XForm>1 0 0 1 200 0</XForm>
            </Shape>
            <Shape Type="Path" CutIndex="0">
                <XForm>1 0 0 1 300 0</XForm>
            </Shape>
        </Project>"""
        importer = LightBurnImporter(data, source_file=Path("shared.lbrn2"))
        assert importer.parse() is not None
        contours = importer._geometries_by_layer["0"].split_into_contours()
        assert sorted(c.rect()[0] for c in contours) == [0.0, 100.0]
        assert all(c.rect()[2] - c.rect()[0] == 10.0 for c in contours)

    @pytest.mark.parametrize(
        "end_y, expected_closed",
        [("0.00075", True), ("0.5", False)],
    )
    def test_path_closes_rounding_gap_only(self, end_y, expected_closed):
        data = (
            b'<Project><Shape Type="Path" CutIndex="0">'
            b"<XForm>1 0 0 1 0 0</XForm>"
            b"<VertList>V0 0V10 0V10 10V0 " + end_y.encode() + b"</VertList>"
            b"<PrimList>L0 1L1 2L2 3</PrimList>"
            b"</Shape></Project>"
        )
        importer = LightBurnImporter(data, source_file=Path("gap.lbrn2"))
        assert importer.parse() is not None
        geo = importer._geometries_by_layer["0"]
        assert geo.is_closed() is expected_closed

    def test_import_lbrn2_with_rect(self):
        importer = self._import("rect.lbrn2")
        result = importer.get_doc_items()
        assert result is not None
        assert result.payload is not None
        assert len(result.payload.items) > 0

    def test_import_lbrn_with_rect(self):
        importer = self._import("rect_legacy.lbrn")
        result = importer.get_doc_items()
        assert result is not None
        assert result.payload is not None
        assert len(result.payload.items) > 0

    def test_import_with_ellipse(self):
        importer = self._import("ellipse.lbrn2")
        result = importer.get_doc_items()
        assert result is not None
        assert result.payload is not None
        assert len(result.payload.items) > 0

    def test_import_with_path(self):
        importer = self._import("path.lbrn2")
        result = importer.get_doc_items()
        assert result is not None
        assert result.payload is not None
        assert len(result.payload.items) > 0

    def test_scan_returns_manifest(self):
        importer = self._import("rect.lbrn2")
        manifest = importer.scan()
        assert isinstance(manifest, ImportManifest)
        assert manifest.title is not None

    def test_parse_returns_parsing_result(self):
        importer = self._import("rect.lbrn2")
        result = importer.parse()
        assert result is not None
        assert isinstance(result, ParsingResult)
        assert result.native_unit_to_mm == 1.0
        assert result.is_y_down is False

    def test_vectorize_returns_vectorization_result(self):
        importer = self._import("rect.lbrn2")
        parse_result = importer.parse()
        assert parse_result is not None

        vec_result = importer.vectorize(parse_result, PassthroughSpec())
        assert isinstance(vec_result, VectorizationResult)
        assert len(vec_result.geometries_by_layer) > 0

    def test_create_source_asset(self):
        importer = self._import("rect.lbrn2")
        parse_result = importer.parse()
        assert parse_result is not None
        asset = importer.create_source_asset(parse_result)
        assert asset is not None
        assert asset.width_mm > 0
        assert asset.height_mm > 0

    def test_invalid_xml_returns_errors(self):
        importer = LightBurnImporter(
            b"not xml", source_file=ASSETS / "bad.lbrn2"
        )
        manifest = importer.scan()
        assert len(manifest.errors) > 0

    def test_empty_file_handled_gracefully(self):
        importer = self._import("empty.lbrn2")
        result = importer.get_doc_items()
        assert result is not None
        assert result.payload is not None
        assert len(result.payload.items) == 0

    def test_multiple_layers_detected(self):
        importer = self._import("multi_layer.lbrn2")
        manifest = importer.scan()
        assert len(manifest.layers) == 2
        parse_result = importer.parse()
        assert parse_result is not None
        assert len(parse_result.layers) == 2

    def test_group_shape(self):
        importer = self._import("group.lbrn2")
        result = importer.get_doc_items()
        assert result is not None
        assert result.payload is not None
        assert len(result.payload.items) > 0

    def test_extension_registration(self):
        importer_cls = importer_registry.get_by_extension(".lbrn2")
        assert importer_cls is not None
        assert importer_cls is LightBurnImporter
        importer_cls = importer_registry.get_by_extension(".lbrn")
        assert importer_cls is not None
        assert importer_cls is LightBurnImporter

    def test_real_grid(self):
        self._run("grid.lbrn2")

    def test_real_printable_area_jig(self):
        self._run("printable_area_jig.lbrn2")

    def test_real_switch_plate(self):
        self._run("switch_plate.lbrn2")

    def test_real_fence(self):
        self._run("fence.lbrn2")

    def test_real_board_with_soldermask(self):
        self._run("board-with-soldermask-only.lbrn2")

    def test_real_images(self):
        importer = self._import("images.lbrn2")
        result = importer.get_doc_items()
        assert result is not None
        assert result.payload is not None

    def _run(self, filename: str):
        importer = self._import(filename)
        result = importer.get_doc_items()
        assert result is not None
        assert result.payload is not None
        assert len(result.payload.items) > 0

    def test_roundtrip_bounds(self):
        importer = self._import("rect_legacy.lbrn")
        result = importer.get_doc_items()
        assert result is not None
        assert result.payload is not None
        assert len(result.payload.items) > 0

    def test_source_asset_contains_lightburn_cut_settings(self):
        importer = self._import("rect.lbrn2")
        parse_result = importer.parse()
        assert parse_result is not None
        asset = importer.create_source_asset(parse_result)
        lb_settings = asset.metadata.get("lightburn_cut_settings")
        assert lb_settings is not None
        assert "C02" in lb_settings
        assert lb_settings["C02"]["maxPower"] == 20
        assert lb_settings["C02"]["speed"] == 8.33333

    def test_source_asset_settings_with_multiple_layers(self):
        importer = self._import("multi_layer.lbrn2")
        parse_result = importer.parse()
        assert parse_result is not None
        asset = importer.create_source_asset(parse_result)
        lb_settings = asset.metadata.get("lightburn_cut_settings")
        assert lb_settings is not None
        assert len(lb_settings) == 2
        assert lb_settings["C01"]["index"] == 0
        assert lb_settings["C02"]["index"] == 1

    def test_vectorization_passes_layer_settings_for_rect(self):
        importer = self._import("rect.lbrn2")
        parse_result = importer.parse()
        assert parse_result is not None
        vec = importer.vectorize(parse_result, PassthroughSpec())
        assert "2" in vec.layer_settings
        s = vec.layer_settings["2"]
        assert s["power"] == 0.2
        assert s["cut_speed"] == 500

    def test_vectorization_layer_settings_for_fence(self):
        importer = self._import("fence.lbrn2")
        parse_result = importer.parse()
        assert parse_result is not None
        vec = importer.vectorize(parse_result, PassthroughSpec())
        assert "1" in vec.layer_settings
        s = vec.layer_settings["1"]
        assert s["power"] == 0.7
        assert s["cut_speed"] == 400
        assert s["offset_mm"] == 0.03

    def test_vectorization_layer_settings_dot_width_halved(self):
        importer = self._import("dot_width.lbrn2")
        parse_result = importer.parse()
        assert parse_result is not None
        vec = importer.vectorize(parse_result, PassthroughSpec())
        assert "0" in vec.layer_settings
        s = vec.layer_settings["0"]
        # The fixture uses CutSetting_Img, so the layer names its step
        # class for the assembler.
        assert s["step_type"] == "EngraveStep"
        # Fixture has dotWidth=0.08; importer halves to 0.04 (LightBurn
        # stores the total shortening, raygeo applies at each end).
        assert s["dot_width_correction_mm"] == 0.04
        # minPower=10 -> 0.1 (LightBurn uses 0-100, raygeo uses 0-1).
        assert s["min_power_level"] == 0.1
        # maxPower=50 -> 0.5, surfaced as `power` for the base Step.
        assert s["power"] == 0.5
        # Image layers mirror `power` into the raster ceiling.
        assert s["max_power_level"] == 0.5
        # interval=0.04 -> line_interval_mm=0.04 (already in mm).
        assert s["line_interval_mm"] == 0.04
        # angle=45 -> scan_angle=45.0 (already in degrees).
        assert s["scan_angle"] == 45.0

    def test_assembler_creates_step_from_settings(self):
        importer = self._import("rect.lbrn2")
        result = importer.get_doc_items()
        assert result is not None
        assert result.payload is not None
        workflows = self._workflows_from_payload(result.payload)
        assert workflows, "No source layers in imported payload"
        wf = workflows[0]
        # If ContourStep is registered (addons loaded), the step should
        # already exist on the workflow with the right settings.
        # Otherwise the workflow stays empty and
        # add_default_steps_for_workflows creates a default step later.
        if wf.has_steps():
            step: Any = wf.steps[0]
            assert abs(step.power - 0.2) < 1e-6
            assert step.cut_speed == 500

    def test_assembler_creates_step_with_passes(self):
        importer = self._import("fence.lbrn2")
        result = importer.get_doc_items()
        assert result is not None
        assert result.payload is not None
        workflows = self._workflows_from_payload(result.payload)
        assert workflows, "No source layers in imported payload"
        wf = workflows[0]
        if wf.has_steps():
            step: Any = wf.steps[0]
            assert abs(step.power - 0.7) < 1e-6
            assert step.cut_speed == 400
            assert abs(step.offset_mm - 0.03) < 1e-6

    def test_assembler_omits_step_when_no_settings(self):
        importer = self._import("multi_layer.lbrn2")
        result = importer.get_doc_items()
        assert result is not None
        assert result.payload is not None
        for wf in self._workflows_from_payload(result.payload):
            # No settings available → no step pre-created
            assert not wf.has_steps()

    def test_image_layer_import_produces_engrave_step(self):
        """End-to-end: dot_width.lbrn2 (CutSetting_Img) must produce a
        Layer whose workflow has an EngraveStep (not a ContourStep),
        with dot_width_correction_mm and the other raster settings
        applied. This is the test that catches the silent-fallback-to-
        contour regression.
        """
        engrave_cls = step_registry.get("EngraveStep")
        if engrave_cls is None:
            pytest.skip("EngraveStep not registered")
        contour_cls = step_registry.get("ContourStep")
        assert contour_cls is not None, "ContourStep not registered"

        importer = self._import("dot_width.lbrn2")
        result = importer.get_doc_items()
        assert result is not None
        assert result.payload is not None

        workflows = self._workflows_from_payload(result.payload)
        assert workflows, "No source layers in imported items"

        wf = workflows[0]
        assert wf.has_steps(), (
            "Image layer ended up with no step — _apply_settings "
            "likely swallowed an EngraveStep construction error."
        )
        step: Any = wf.steps[0]
        assert isinstance(step, engrave_cls), (
            f"Expected EngraveStep for CutSetting_Img, got "
            f"{type(step).__name__} — dispatch fell back to contour."
        )
        step = cast(Any, step)
        # All raster settings from the fixture should be applied.
        assert step.dot_width_correction_mm == 0.04
        assert step.line_interval_mm == 0.04
        assert step.scan_angle == 45.0
        assert step.min_power_level == 0.1
        assert step.max_power_level == 0.5

    def test_image_layer_import_keeps_dither_mode(self):
        """images.lbrn2 engraves its bitmaps with LightBurn's
        ``dithered`` (Floyd-Steinberg) mode; the step must follow."""
        if step_registry.get("EngraveStep") is None:
            pytest.skip("EngraveStep not registered")
        importer = self._import("images.lbrn2")
        result = importer.get_doc_items()
        assert result is not None and result.payload is not None
        steps = [
            step
            for wf in self._workflows_from_payload(result.payload)
            for step in wf.steps
        ]
        assert steps
        step = cast(Any, steps[0])
        assert step.depth_mode == "DITHER"
        assert step.dither_algorithm is DitherAlgorithm.FLOYD_STEINBERG


class TestApplySettingsDispatch:
    """ItemAssembler._apply_settings must pick its step type from
    the importer's layer-settings marker: image layers get an
    EngraveStep (so dot_width_correction_mm lands somewhere useful),
    everything else gets a ContourStep as before.
    """

    @staticmethod
    def _step_classes():
        contour_cls = step_registry.get("ContourStep")
        engrave_cls = step_registry.get("EngraveStep")
        assert contour_cls is not None, "ContourStep not registered"
        assert engrave_cls is not None, "EngraveStep not registered"
        return contour_cls, engrave_cls

    def test_image_layer_creates_engrave_step(self):
        contour_cls, engrave_cls = self._step_classes()

        workflow = WorkflowByStep("img")
        ItemAssembler.apply_settings_to_workflow(
            workflow,
            "img",
            {
                "power": 0.5,
                "min_power_level": 0.1,
                "max_power_level": 0.5,
                "cut_speed": 600,
                "dot_width_correction_mm": 0.04,
                "line_interval_mm": 0.04,
                "scan_angle": 45.0,
                "step_type": "EngraveStep",
            },
        )
        wf = workflow
        assert wf is not None and wf.has_steps()
        step: Any = wf.steps[0]
        assert isinstance(step, engrave_cls)
        assert not isinstance(step, contour_cls)
        step = cast(Any, step)
        # EngraveStep-specific raster settings must all be applied.
        assert step.dot_width_correction_mm == 0.04
        assert step.line_interval_mm == 0.04
        assert step.scan_angle == 45.0
        # The raster range is set directly from the canonical settings.
        assert step.min_power_level == 0.1
        assert step.max_power_level == 0.5

    def test_vector_layer_creates_contour_step(self):
        contour_cls, engrave_cls = self._step_classes()

        workflow = WorkflowByStep("cut")
        ItemAssembler.apply_settings_to_workflow(
            workflow,
            "cut",
            {"power": 0.7, "cut_speed": 400, "offset_mm": 0.03},
        )
        wf = workflow
        assert wf is not None and wf.has_steps()
        step: Any = wf.steps[0]
        assert isinstance(step, contour_cls)
        assert not isinstance(step, engrave_cls)
        step = cast(Any, step)
        # ContourStep has no dot_width_correction_mm attribute.
        assert not hasattr(step, "dot_width_correction_mm")
        assert step.offset_mm == 0.03
        assert step.power == 0.7
        assert step.cut_speed == 400

    def test_image_layer_without_dot_width_still_uses_engrave_step(self):
        # A layer-named step_type alone — without dot_width_correction_mm
        # — must still route to EngraveStep. offset is a vector concept
        # but should be tolerated on image layers without crashing.
        _contour_cls, engrave_cls = self._step_classes()

        workflow = WorkflowByStep("img")
        ItemAssembler.apply_settings_to_workflow(
            workflow,
            "img",
            {"step_type": "EngraveStep", "offset_mm": 0.0},
        )
        wf = workflow
        assert wf is not None and wf.has_steps()
        assert isinstance(wf.steps[0], engrave_cls)


def _group_import(data: bytes, mode=LayerImportMode.NEW_WORKFLOWS):
    """Imports the given project and returns its result."""
    importer = LightBurnImporter(data, source_file=Path("groups.lbrn2"))
    spec = ImportSpec(PassthroughSpec(), layer_import_mode=mode)
    result = importer.get_doc_items(spec)
    assert result is not None
    return result


def _groups_of(items) -> list:
    found = []
    for item in items:
        if isinstance(item, Group):
            found.append(item)
        else:
            found.extend(_groups_of(getattr(item, "children", [])))
    return found


def _parts_in(item) -> list:
    """Every WorkPiece inside the given item, groups included."""
    parts = []
    for child in getattr(item, "children", []):
        if isinstance(child, WorkPiece):
            parts.append(child)
        else:
            parts.extend(_parts_in(child))
    return parts


_TWO_LAYER_GROUP_PROJECT = b"""<Project>
  <CutSetting><index Value="0"/><name Value="CUT"/></CutSetting>
  <CutSetting><index Value="1"/><name Value="ENGRAVE"/></CutSetting>
  <Shape Type="Rect" CutIndex="0" W="5" H="5">
    <XForm>1 0 0 1 0 0</XForm>
  </Shape>
  <Shape Type="Group" Name="Assembly">
    <XForm>1 0 0 1 100 100</XForm>
    <Children>
      <Shape Type="Rect" CutIndex="0" W="10" H="10">
        <XForm>1 0 0 1 0 0</XForm>
      </Shape>
      <Shape Type="Rect" CutIndex="1" W="4" H="4">
        <XForm>1 0 0 1 20 0</XForm>
      </Shape>
    </Children>
  </Shape>
</Project>"""


class TestLightBurnGroups:
    """A group in the file becomes one group in the document."""

    def test_a_group_becomes_one_group(self):
        result = _group_import(
            _TWO_LAYER_GROUP_PROJECT, LayerImportMode.NEW_WORKFLOWS
        )
        assert result.payload is not None

        (group,) = _groups_of(result.payload.items)
        assert group.name == "Assembly"
        assert len(group.children) == 2

    def test_a_group_keeps_one_part_per_layer(self):
        """Each part keeps the layer, and so the operation, it draws on."""
        result = _group_import(
            _TWO_LAYER_GROUP_PROJECT, LayerImportMode.NEW_WORKFLOWS
        )
        assert result.payload is not None

        (group,) = _groups_of(result.payload.items)
        layers = sorted(
            part.source_segment.layer_id for part in _parts_in(group)
        )
        assert layers == ["0", "1"]

    def test_content_outside_a_group_stays_outside(self):
        result = _group_import(
            _TWO_LAYER_GROUP_PROJECT, LayerImportMode.NEW_WORKFLOWS
        )
        assert result.payload is not None

        loose = [
            item
            for item in result.payload.items
            if isinstance(item, WorkPiece)
        ]
        assert len(loose) == 1
        segment = loose[0].source_segment
        assert segment is not None
        assert segment.layer_id == "0"

    def test_a_file_without_groups_reports_no_structure(self):
        """Assembly then falls back to the layer geometry."""
        data = b"""<Project>
          <Shape Type="Rect" CutIndex="0" W="10" H="10">
            <XForm>1 0 0 1 0 0</XForm>
          </Shape>
        </Project>"""
        result = _group_import(data, LayerImportMode.NEW_WORKFLOWS)
        assert result.vectorization_result is not None

        nodes = result.vectorization_result.nodes
        assert [type(node).__name__ for node in nodes] == ["Shape"]

    def test_a_flat_import_keeps_the_group_and_the_loose_content(self):
        """A flat import decides the steps, not the document."""
        result = _group_import(_TWO_LAYER_GROUP_PROJECT)
        assert result.payload is not None

        (group,) = _groups_of(result.payload.items)
        assert len(_parts_in(group)) == 2

        loose = [
            item
            for item in result.payload.items
            if isinstance(item, WorkPiece)
        ]
        assert len(loose) == 1

    def test_a_nested_group_stays_inside_its_parent(self):
        """A group inside a group arrives nested, not flattened."""
        data = b"""<Project>
          <CutSetting><index Value="0"/><name Value="C"/></CutSetting>
          <Shape Type="Group" Name="Outer">
            <XForm>1 0 0 1 0 0</XForm>
            <Children>
              <Shape Type="Rect" CutIndex="0" W="10" H="10">
                <XForm>1 0 0 1 0 0</XForm>
              </Shape>
              <Shape Type="Group" Name="Inner">
                <XForm>1 0 0 1 50 0</XForm>
                <Children>
                  <Shape Type="Rect" CutIndex="0" W="4" H="4">
                    <XForm>1 0 0 1 0 0</XForm>
                  </Shape>
                </Children>
              </Shape>
            </Children>
          </Shape>
        </Project>"""
        result = _group_import(data, LayerImportMode.NEW_WORKFLOWS)
        assert result.payload is not None

        (outer,) = _groups_of(result.payload.items)
        assert outer.name == "Outer"
        nested = [
            child for child in outer.children if isinstance(child, Group)
        ]
        assert [group.name for group in nested] == ["Inner"]
        assert len(_parts_in(nested[0])) == 1

        part = _parts_in(nested[0])[0]
        geometry = part.boundaries
        assert geometry is not None
        world = geometry.copy()
        world.transform(part.get_world_transform())
        min_x, _min_y, _max_x, _max_y = world.rect()
        assert min_x == pytest.approx(48.0)

    def test_a_hidden_layer_drops_only_its_shapes(self):
        """A group keeps the layers the import left in."""
        importer = LightBurnImporter(
            _TWO_LAYER_GROUP_PROJECT, source_file=Path("groups.lbrn2")
        )
        spec = ImportSpec(
            PassthroughSpec(),
            layer_import_mode=LayerImportMode.NEW_WORKFLOWS,
            active_layer_ids=["0"],
        )
        result = importer.get_doc_items(spec)
        assert result is not None and result.payload is not None

        (group,) = _groups_of(result.payload.items)
        layers = [part.source_segment.layer_id for part in _parts_in(group)]
        assert layers == ["0"]

    def test_a_group_holding_only_groups_is_not_lost(self):
        """The outer group still carries what the groups inside draw."""
        data = b"""<Project>
          <CutSetting><index Value="0"/><name Value="C"/></CutSetting>
          <Shape Type="Group" Name="Outer">
            <XForm>1 0 0 1 0 0</XForm>
            <Children>
              <Shape Type="Group" Name="Inner">
                <XForm>1 0 0 1 30 0</XForm>
                <Children>
                  <Shape Type="Rect" CutIndex="0" W="4" H="4">
                    <XForm>1 0 0 1 0 0</XForm>
                  </Shape>
                </Children>
              </Shape>
            </Children>
          </Shape>
        </Project>"""
        result = _group_import(data, LayerImportMode.NEW_WORKFLOWS)
        assert result.payload is not None

        (outer,) = _groups_of(result.payload.items)
        assert outer.name == "Outer"
        assert len(_parts_in(outer)) == 1

    def test_a_group_of_groups_stays_between_them(self):
        """A group holding only groups keeps each one as its own unit."""
        data = b"""<Project>
            <CutSetting type="Cut">
                <index Value="0"/><name Value="C00"/>
            </CutSetting>
            <Shape Type="Group" Name="Assembly">
                <XForm>1 0 0 1 100 0</XForm>
                <Children>
                    <Shape Type="Group" Name="Left">
                        <XForm>1 0 0 1 0 0</XForm>
                        <Children>
                            <Shape Type="Rect" CutIndex="0" W="10" H="10">
                                <XForm>1 0 0 1 0 0</XForm>
                            </Shape>
                        </Children>
                    </Shape>
                    <Shape Type="Group" Name="Right">
                        <XForm>1 0 0 1 20 0</XForm>
                        <Children>
                            <Shape Type="Rect" CutIndex="0" W="10" H="10">
                                <XForm>1 0 0 1 0 0</XForm>
                            </Shape>
                        </Children>
                    </Shape>
                </Children>
            </Shape>
        </Project>"""
        result = _group_import(data, LayerImportMode.NEW_WORKFLOWS)
        assert result.payload is not None

        (assembly,) = result.payload.items
        assert isinstance(assembly, Group)
        assert assembly.name == "Assembly"
        assert [child.name for child in assembly.children] == [
            "Left",
            "Right",
        ]

    def test_a_layer_names_only_the_shapes_it_draws(self):
        """A group on two layers is targeted part by part, not as a group.

        Neither layer covers the whole group, so neither may stand for
        it; a step targeting the group would run both layers' shapes.
        """
        result = _group_import(
            _TWO_LAYER_GROUP_PROJECT, LayerImportMode.NEW_WORKFLOWS
        )
        assert result.payload is not None

        (group,) = _groups_of(result.payload.items)
        by_uid = {
            item.uid: item
            for top in result.payload.items
            for item in [top] + top.get_descendants()
        }
        for info in result.payload.source_layers:
            assert any(target.uid == group.uid for target in info.targets)
            covered: set[str | None] = set()
            for target in info.targets:
                assert target.source_layer_ids == (info.layer_id,)
                item = by_uid[target.uid]
                if isinstance(item, Group):
                    parts: list[WorkPiece] = item.all_workpieces
                elif isinstance(item, WorkPiece):
                    parts = [item]
                else:
                    parts = []
                assert parts
                for part in parts:
                    segment = part.source_segment
                    assert segment is not None
                    if target.covers(segment.all_layer_ids):
                        covered.add(segment.layer_id)
            assert covered == {info.layer_id}

    def test_a_layer_covering_a_whole_group_targets_the_group(self):
        """One layer holding a whole group names the group once.

        Naming the group instead of each shape inside it says the same
        thing with one target, which is what the user sees in the tree.
        """
        data = b"""<Project>
          <CutSetting><index Value="0"/><name Value="C"/></CutSetting>
          <Shape Type="Group" Name="Assembly">
            <XForm>1 0 0 1 0 0</XForm>
            <Children>
              <Shape Type="Rect" CutIndex="0" W="10" H="10">
                <XForm>1 0 0 1 0 0</XForm>
              </Shape>
              <Shape Type="Rect" CutIndex="0" W="4" H="4">
                <XForm>1 0 0 1 20 0</XForm>
              </Shape>
            </Children>
          </Shape>
        </Project>"""
        result = _group_import(data, LayerImportMode.NEW_WORKFLOWS)
        assert result.payload is not None

        (group,) = _groups_of(result.payload.items)
        (info,) = result.payload.source_layers
        (target,) = info.targets
        assert target.uid == group.uid
        assert target.source_layer_ids == (info.layer_id,)

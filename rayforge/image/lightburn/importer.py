from __future__ import annotations

import base64
import binascii
import logging
import math
import re
import warnings
from dataclasses import dataclass, field
from gettext import gettext as _
from pathlib import Path
from typing import Any, ClassVar
from xml.etree import ElementTree as ET

from raygeo.geo import Geometry

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    import pyvips

from raygeo.geo import Matrix

from ...core.source_asset import SourceAsset
from ...core.vectorization_spec import (
    LayerSource,
    PassthroughSpec,
    TraceSpec,
    VectorizationSpec,
)
from ...image import util
from ...image.geo_renderer import render_geometry_to_png
from ...image.tracing import trace_surface
from ..base_importer import (
    Importer,
    ImporterFeature,
)
from ..engine import NormalizationEngine
from ..structures import (
    ImportManifest,
    LayerGeometry,
    LayerInfo,
    ParsingResult,
    Shape,
    ShapeGroup,
    VectorizationResult,
)
from .renderer import LIGHTBURN_RENDERER

logger = logging.getLogger(__name__)


_XFORM_RE = re.compile(r"\s+")
_VERTLIST_RE = re.compile(
    r"V\s*"
    r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+"
    r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"\s*"
    r"((?:c0[xXyY]-?(?:\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)?"
    r"|c1[xXyY]-?(?:\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)?)*)"
)
_CONTROL_PT_RE = re.compile(
    r"(c0[xXyY]|c1[xXyY])(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)
_PRIMLIST_ITEM_RE = re.compile(r"([A-Za-z])\s*(-?\d+(?:\s+-?\d+)*)?")
# Stored paths can end a rounding error short of their start point.
_PATH_CLOSE_TOLERANCE_MM = 0.005


def _parse_xform(text: str) -> Matrix:
    parts = _XFORM_RE.split(text.strip())
    if len(parts) != 6:
        logger.warning("Invalid XForm string: %s, using identity", text)
        return Matrix()
    try:
        a, b, c, d, tx, ty = (float(v) for v in parts)
    except ValueError:
        logger.warning("Invalid XForm values: %s, using identity", text)
        return Matrix()
    return Matrix(
        [
            [a, c, tx],
            [b, d, ty],
            [0, 0, 1],
        ]
    )


def _parse_verts(text: str) -> list[dict[str, float]]:
    verts: list[dict[str, float]] = []
    for match in _VERTLIST_RE.finditer(text):
        x = float(match.group(1))
        y = float(match.group(2))
        v: dict[str, float] = {"x": x, "y": y}
        cp_str = match.group(3)
        for cp_match in _CONTROL_PT_RE.finditer(cp_str):
            key = cp_match.group(1).lower()
            value = float(cp_match.group(2))
            v[key] = value
        verts.append(v)
    return verts


def _parse_prims(text: str) -> list[tuple[str, int, int]]:
    prims: list[tuple[str, int, int]] = []
    for match in _PRIMLIST_ITEM_RE.finditer(text):
        prim_type = match.group(1)
        args_str = match.group(2)
        if prim_type == "L" and args_str:
            parts = [int(x) for x in args_str.split()]
            if len(parts) >= 2:
                prims.append(("L", parts[0], parts[1]))
        elif prim_type == "B" and args_str:
            parts = [int(x) for x in args_str.split()]
            if len(parts) >= 2:
                prims.append(("B", parts[0], parts[1]))
    return prims


def _apply_xform_to_geo(geo: Geometry, xform: Matrix) -> Geometry:
    if xform.is_identity():
        return geo
    geo = geo.copy()
    geo.transform(xform)
    return geo


def _build_rect(w: float, h: float, cr: float) -> Geometry:
    geo = Geometry()
    if w <= 0 or h <= 0:
        return geo
    hw, hh = w / 2.0, h / 2.0

    if cr <= 0:
        geo.move_to(-hw, -hh)
        geo.line_to(hw, -hh)
        geo.line_to(hw, hh)
        geo.line_to(-hw, hh)
        geo.close_path()
    else:
        cr = min(cr, hw, hh)
        segments = 8
        pts = _rounded_rect_points(-hw, -hh, w, h, cr, segments)
        geo.move_to(pts[0][0], pts[0][1])
        for px, py in pts[1:]:
            geo.line_to(px, py)
        geo.close_path()
    return geo


def _rounded_rect_points(
    x: float, y: float, w: float, h: float, r: float, seg: int
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(seg + 1):
        a = (math.pi / 2) * (i / seg)
        pts.append((x + r - r * math.cos(a), y + r - r * math.sin(a)))
    for i in range(seg + 1):
        a = (math.pi / 2) * (i / seg)
        pts.append((x + w - r + r * math.sin(a), y + r - r * math.cos(a)))
    for i in range(seg + 1):
        a = (math.pi / 2) * (i / seg)
        pts.append((x + w - r + r * math.cos(a), y + h - r + r * math.sin(a)))
    for i in range(seg + 1):
        a = (math.pi / 2) * (i / seg)
        pts.append((x + r - r * math.sin(a), y + h - r + r * math.cos(a)))
    return pts


def _build_ellipse(rx: float, ry: float) -> Geometry:
    geo = Geometry()
    if rx <= 0 or ry <= 0:
        return geo

    n_segments = 32
    pts: list[tuple[float, float]] = []
    for i in range(n_segments):
        a = 2 * math.pi * i / n_segments
        pts.append((rx * math.cos(a), ry * math.sin(a)))

    if pts:
        geo.move_to(pts[0][0], pts[0][1])
        for px, py in pts[1:]:
            geo.line_to(px, py)
        geo.close_path()

    return geo


def _build_path_from_verts_and_prims(
    verts: list[dict[str, float]],
    prims: list[tuple[str, int, int]],
    prim_list_raw: str,
) -> Geometry:
    geo = Geometry()
    if not verts:
        return geo

    if prim_list_raw.strip() == "LineClosed" or not prims:
        if len(verts) == 1:
            geo.move_to(verts[0]["x"], verts[0]["y"])
            geo.close_path()
        elif len(verts) > 1:
            geo.move_to(verts[0]["x"], verts[0]["y"])
            for v in verts[1:]:
                geo.line_to(v["x"], v["y"])
            geo.close_path()
        return geo

    for prim_type, si, ei in prims:
        if si < 0 or si >= len(verts) or ei < 0 or ei >= len(verts):
            logger.warning("Path primitive index out of range: %d, %d", si, ei)
            continue
        sv = verts[si]
        ev = verts[ei]
        sx, sy = sv["x"], sv["y"]
        ex, ey = ev["x"], ev["y"]

        need_move = geo.is_empty()
        if not need_move:
            lx, ly, _ = geo.get_last_point()
            if abs(lx - sx) > 1e-8 or abs(ly - sy) > 1e-8:
                need_move = True

        if need_move:
            geo.move_to(sx, sy)

        if prim_type == "L":
            geo.line_to(ex, ey)
        elif prim_type == "B":
            c0x = sv.get("c0x")
            c0y = sv.get("c0y")
            c1x = ev.get("c1x")
            c1y = ev.get("c1y")
            if (
                c0x is not None
                and c0y is not None
                and c1x is not None
                and c1y is not None
            ):
                geo.bezier_to(ex, ey, c0x, c0y, c1x, c1y)
            else:
                geo.line_to(ex, ey)

    return geo


def _build_path_text(shape_elem: ET.Element) -> Geometry | None:
    backup_path = shape_elem.find("BackupPath")
    if backup_path is None:
        return None
    bp_shape = backup_path.find("Shape")
    if bp_shape is None:
        return None
    if bp_shape.get("Type") != "Path":
        return None
    vert_list_el = bp_shape.find("VertList")
    prim_list_el = bp_shape.find("PrimList")
    if vert_list_el is None or vert_list_el.text is None:
        return None
    verts = _parse_verts(vert_list_el.text)
    prim_list_raw = (
        prim_list_el.text
        if prim_list_el is not None and prim_list_el.text
        else ""
    )
    prims = _parse_prims(prim_list_raw)
    return _build_path_from_verts_and_prims(verts, prims, prim_list_raw)


@dataclass
class BitmapInfo:
    cut_index: int
    xform: Matrix
    width: float
    height: float
    png_data: bytes


@dataclass
class PathDataCache:
    """Path data by ID, as later shapes may reference it without a copy."""

    verts: dict[str, list[dict[str, float]]] = field(default_factory=dict)
    prims: dict[str, str] = field(default_factory=dict)


def _resolve_path_data(
    shape_elem: ET.Element, cache: PathDataCache | None
) -> tuple[list[dict[str, float]] | None, str]:
    """Return a Path's vertices and raw primitive list, stored or shared."""
    cache = cache if cache is not None else PathDataCache()
    vert_id = shape_elem.get("VertID")
    prim_id = shape_elem.get("PrimID")

    vert_list_el = shape_elem.find("VertList")
    if vert_list_el is not None and vert_list_el.text is not None:
        verts = _parse_verts(vert_list_el.text)
        if vert_id is not None:
            cache.verts[vert_id] = verts
    else:
        verts = cache.verts.get(vert_id or "")

    prim_list_el = shape_elem.find("PrimList")
    if prim_list_el is not None:
        prim_list_raw = prim_list_el.text or ""
        if prim_id is not None:
            cache.prims[prim_id] = prim_list_raw
    else:
        prim_list_raw = cache.prims.get(prim_id or "", "")

    return verts, prim_list_raw


def _shape_to_geometry(
    shape_elem: ET.Element,
    cut_settings: dict[int, dict[str, Any]],
    bitmaps: list[BitmapInfo] | None = None,
    path_cache: PathDataCache | None = None,
) -> tuple[int, Geometry] | None:
    shape_type = shape_elem.get("Type")
    cut_index = int(shape_elem.get("CutIndex", "0"))

    xform_el = shape_elem.find("XForm")
    xform = Matrix()
    if xform_el is not None and xform_el.text:
        xform = _parse_xform(xform_el.text)

    geo: Geometry | None = None

    if shape_type == "Rect":
        w = float(shape_elem.get("W", "0"))
        h = float(shape_elem.get("H", "0"))
        cr = float(shape_elem.get("Cr", "0"))
        if w > 0 and h > 0:
            geo = _build_rect(w, h, cr)

    elif shape_type == "Ellipse":
        rx = float(shape_elem.get("Rx", "0"))
        ry = float(shape_elem.get("Ry", "0"))
        if rx > 0 and ry > 0:
            geo = _build_ellipse(rx, ry)

    elif shape_type == "Path":
        verts, prim_list_raw = _resolve_path_data(shape_elem, path_cache)
        if verts is not None:
            prims = _parse_prims(prim_list_raw)
            geo = _build_path_from_verts_and_prims(verts, prims, prim_list_raw)
            geo.close_gaps(tolerance=_PATH_CLOSE_TOLERANCE_MM)

    elif shape_type == "Text":
        has_backup = shape_elem.get("HasBackupPath", "0") == "1"
        if has_backup:
            geo = _build_path_text(shape_elem)

    elif shape_type == "Bitmap":
        w = float(shape_elem.get("W", "0"))
        h = float(shape_elem.get("H", "0"))
        data_b64 = shape_elem.get("Data", "")
        if w > 0 and h > 0 and data_b64:
            try:
                png_bytes = base64.b64decode(data_b64)
            except (binascii.Error, ValueError):
                logger.warning("Failed to decode Bitmap data")
                return None
            if bitmaps is not None:
                bitmaps.append(
                    BitmapInfo(
                        cut_index=cut_index,
                        xform=xform,
                        width=w,
                        height=h,
                        png_data=png_bytes,
                    )
                )
            geo = _build_rect(w, h, cr=0)
        else:
            return None

    if geo is None or geo.is_empty():
        return None

    geo = _apply_xform_to_geo(geo, xform)
    return (cut_index, geo)


def _shape_to_layer_geometries(
    shape_elem: ET.Element,
    cut_settings: dict[int, dict[str, Any]],
    bitmaps: list[BitmapInfo] | None = None,
    path_cache: PathDataCache | None = None,
) -> list[tuple[int, Geometry]]:
    """Return a shape's geometry per cut layer.

    Groups have no layer of their own that matters: each child stays on
    its own cut layer, with the group's transform applied.
    """
    if shape_elem.get("Type") != "Group":
        result = _shape_to_geometry(
            shape_elem, cut_settings, bitmaps, path_cache
        )
        return [result] if result is not None else []

    children_elem = shape_elem.find("Children")
    if children_elem is None:
        return []

    xform_el = shape_elem.find("XForm")
    xform = Matrix()
    if xform_el is not None and xform_el.text:
        xform = _parse_xform(xform_el.text)

    layer_geometries: list[tuple[int, Geometry]] = []
    for child in children_elem.findall("Shape"):
        for cut_index, geo in _shape_to_layer_geometries(
            child, cut_settings, bitmaps, path_cache
        ):
            layer_geometries.append(
                (cut_index, _apply_xform_to_geo(geo, xform))
            )
    return layer_geometries


def _shape_counts(project: ET.Element) -> dict[int, int]:
    """How many shapes each cut setting holds, including nested ones.

    The scan phase offers the layers before anything is vectorized, so
    the count comes from the document tree rather than from geometry.
    """
    counts: dict[int, int] = {}

    def visit(shape_elem: ET.Element) -> None:
        if shape_elem.get("Type") == "Group":
            children = shape_elem.find("Children")
            if children is not None:
                for child in children.findall("Shape"):
                    visit(child)
            return
        try:
            cut_index = int(shape_elem.get("CutIndex", "0"))
        except ValueError:
            return
        counts[cut_index] = counts.get(cut_index, 0) + 1

    for shape_elem in project.findall("Shape"):
        visit(shape_elem)
    return counts


def _shape_xform(shape_elem: ET.Element) -> Matrix:
    """The transform a shape places itself with."""
    xform_el = shape_elem.find("XForm")
    if xform_el is None or not xform_el.text:
        return Matrix()
    return _parse_xform(xform_el.text)


def _apply_xforms_to_geo(geo: Geometry, xforms: list[Matrix]) -> Geometry:
    """Apply transforms to a geometry, innermost first."""
    for xform in reversed(xforms):
        geo = _apply_xform_to_geo(geo, xform)
    return geo


def _group_node(
    shape_elem: ET.Element,
    cut_settings: dict[int, dict[str, Any]],
    path_cache: PathDataCache,
    path: tuple[int, ...],
    xforms: list[Matrix],
    layer_node_ids: dict[str | None, list[str]],
) -> tuple[ShapeGroup, list[str | None]] | None:
    """One group of the file, with the shapes and groups inside it.

    A group is one unit, so it becomes one ``ShapeGroup`` whatever layers
    its shapes are on: its own shapes become one ``Shape`` per cut layer,
    and each group inside it becomes a nested ``ShapeGroup``, in file
    order.

    ``path`` identifies a group by its position in the file, and is
    extended for each group inside it. ``xforms`` holds the transforms of
    the enclosing groups, outermost first; they are applied
    innermost-first, on top of the transform the shape itself carries,
    which is the order ``_shape_to_layer_geometries`` uses.

    ``layer_node_ids`` is filled in as the tree is built: a shape is
    covered by its own cut layer, and a group by every layer below it, so
    a layer still reaches the group it draws on.
    """
    group_id = "lightburn-group-" + "-".join(str(part) for part in path)
    xforms = xforms + [_shape_xform(shape_elem)]

    children_elem = shape_elem.find("Children")
    if children_elem is None:
        return None

    children: list[ShapeGroup | Shape] = []
    covering: list[str | None] = []
    for index, child in enumerate(children_elem.findall("Shape")):
        if child.get("Type") == "Group":
            nested = _group_node(
                child,
                cut_settings,
                path_cache,
                path + (index,),
                xforms,
                layer_node_ids,
            )
            if nested is not None:
                children.append(nested[0])
                covering.extend(nested[1])
            continue
        result = _shape_to_geometry(child, cut_settings, None, path_cache)
        if result is None:
            continue
        cut_index, geo = result
        layer_id = str(cut_index)
        shape_id = f"{group_id}-{index}"
        children.append(
            Shape(
                shape_id=shape_id,
                geometry=_apply_xforms_to_geo(geo, xforms),
            )
        )
        _add_covered(layer_node_ids, layer_id, shape_id)
        covering.append(layer_id)

    if not children:
        return None
    for layer_id in dict.fromkeys(covering):
        _add_covered(layer_node_ids, layer_id, group_id)
    name = str(shape_elem.get("Name") or _("Group"))
    node = ShapeGroup(group_id=group_id, name=name, children=children)
    return node, list(dict.fromkeys(covering))


def _add_covered(
    covered: dict[str | None, list[str]],
    layer_id: str | None,
    node_id: str,
) -> None:
    """Record that a layer covers a node, once."""
    node_ids = covered.setdefault(layer_id, [])
    if node_id not in node_ids:
        node_ids.append(node_id)


def _prune_to_layers(
    node: ShapeGroup | Shape,
    active: set[str],
    layers_of: dict[str, set[str | None]],
) -> ShapeGroup | Shape | None:
    """The part of a node that the active layers still cover.

    A shape is dropped when its layer was deselected, and a group when
    nothing inside it is left. The tree is otherwise untouched, so
    deselecting a layer removes geometry without regrouping anything.

    ``layers_of`` is the layer-to-node map read for one node at a time,
    so no node has to carry a layer of its own.
    """
    node_id = node.shape_id if isinstance(node, Shape) else node.group_id
    if not layers_of.get(node_id, set()) & active:
        return None
    if isinstance(node, Shape):
        return node
    children = [
        kept
        for child in node.children
        if (kept := _prune_to_layers(child, active, layers_of)) is not None
    ]
    if not children:
        return None
    if len(children) == len(node.children):
        return node
    return ShapeGroup(
        group_id=node.group_id, name=node.name, children=children
    )


def _layers_by_node(
    layer_node_ids: dict[str | None, list[str]],
) -> dict[str, set[str | None]]:
    """Invert the layer-to-node map, as the engine does for layout."""
    inverted: dict[str, set[str | None]] = {}
    for layer_id, node_ids in layer_node_ids.items():
        for node_id in node_ids:
            inverted.setdefault(node_id, set()).add(layer_id)
    return inverted


#: LightBurn image modes (``ditherMode``) that map onto a dither
#: algorithm of the Engrave step.
_LIGHTBURN_DITHER_ALGORITHMS = {
    "dithered": "FLOYD_STEINBERG",
    "atkinson": "ATKINSON",
    "stucki": "STUCKI",
    "jarvis": "JARVIS_JUDICE_NINKE",
    "ordered": "BAYER8",
    "newsprint": "NEWSPRINT",
    "halftone": "HALFTONE",
}


def _build_image_mode_config(cs: dict[str, Any]) -> dict[str, Any]:
    """Translate LightBurn's image mode to Engrave-step settings."""
    mode = cs.get("ditherMode")
    if mode == "threshold":
        return {"depth_mode": "CONSTANT_POWER", "threshold": 128}
    if mode == "grayscale":
        return {"depth_mode": "POWER_MODULATION"}
    algorithm = _LIGHTBURN_DITHER_ALGORITHMS.get(str(mode))
    if algorithm is None:
        return {}
    config: dict[str, Any] = {
        "depth_mode": "DITHER",
        "dither_algorithm": algorithm,
    }
    if algorithm == "HALFTONE":
        cells_per_inch = cs.get("cellsPerInch")
        if cells_per_inch:
            config["halftone_cell_mm"] = 25.4 / float(cells_per_inch)
        angle = cs.get("halftoneAngle")
        if angle is not None:
            config["halftone_angle"] = float(angle)
    return config


def _build_step_config(
    cs: dict[str, Any],
) -> dict[str, Any] | None:
    """Translate LightBurn cut settings to generic step configuration."""
    config: dict[str, Any] = _build_image_mode_config(cs)
    max_power = cs.get("maxPower")
    if max_power is not None:
        config["power"] = float(max_power) / 100.0
    min_power = cs.get("minPower")
    if min_power is not None:
        config["min_power_level"] = float(min_power) / 100.0
    speed = cs.get("speed")
    if speed is not None:
        config["cut_speed"] = round(float(speed) * 60.0)
    kerf = cs.get("kerf")
    if kerf is not None:
        # LightBurn's kerf is the full beam width; rayforge's offset_mm
        # is the displacement applied to the path (half the width), so
        # halve the imported value to preserve behaviour.
        config["offset_mm"] = float(kerf) / 2.0
    dot_width = cs.get("dotWidth")
    if dot_width is not None:
        # LightBurn's dotWidth is the total amount shortened per run;
        # raygeo's dot_width_correction_mm is applied at each end, so
        # halve the imported value to preserve behaviour.
        config["dot_width_correction_mm"] = float(dot_width) / 2.0
    interval = cs.get("interval")
    if interval is not None:
        config["line_interval_mm"] = float(interval)
    angle = cs.get("angle")
    if angle is not None:
        config["scan_angle"] = float(angle)
    num_passes = cs.get("numPasses")
    if num_passes is not None:
        config["passes"] = int(num_passes)
    return config or None


class LightBurnImporter(Importer):
    label = "LightBurn project files"
    mime_types = ("application/x-lightburn",)
    extensions = (".lbrn", ".lbrn2")
    features: ClassVar[set[ImporterFeature]] = {
        ImporterFeature.DIRECT_VECTOR,
        ImporterFeature.LAYER_SELECTION,
        ImporterFeature.BITMAP_TRACING,
        ImporterFeature.GEOMETRY_REPAIR,
    }

    layer_sources = (LayerSource.LAYERS, LayerSource.FLAT)

    def __init__(self, data: bytes, source_file: Path | None = None):
        super().__init__(data, source_file)
        self._geometries_by_layer: dict[str, Geometry] = {}
        self._cut_settings: dict[int, dict[str, Any]] = {}
        self._cut_setting_kinds: dict[int, str] = {}
        self._project_title: str = ""
        self._bitmaps: list[BitmapInfo] = []
        self._nodes: list[ShapeGroup | Shape] = []
        self._layer_node_ids: dict[str | None, list[str]] = {}

    def scan(self) -> ImportManifest:
        try:
            root = ET.fromstring(self.raw_data)
        except ET.ParseError as e:
            logger.warning("LightBurn scan failed: %s", e)
            self.add_error(_("LightBurn file is invalid XML: {}").format(e))
            return ImportManifest(
                title=self.source_file.name, errors=self._errors
            )

        project = root.find("LightBurnProject")
        if project is None:
            project = root

        title = project.get("AppVersion", self.source_file.stem)
        layers: list[LayerInfo] = []
        cut_settings = self._parse_cut_settings(project)
        counts = _shape_counts(project)

        for cs in cut_settings.values():
            name = cs.get("name", f"Layer {cs['index']}")
            layers.append(
                LayerInfo(
                    id=str(cs["index"]),
                    name=name,
                    feature_count=counts.get(cs["index"], 0),
                )
            )

        return ImportManifest(
            title=title,
            layers=layers,
            natural_size_mm=None,
            warnings=self._warnings,
            errors=self._errors,
        )

    def _parse_cut_settings(
        self, project: ET.Element
    ) -> dict[int, dict[str, Any]]:
        cut_settings: dict[int, dict[str, Any]] = {}
        for cs_elem in list(project.findall("CutSetting")) + list(
            project.findall("CutSetting_Img")
        ):
            index_el = cs_elem.find("index")
            if index_el is None:
                continue
            idx = int(index_el.get("Value", "0"))
            params: dict[str, Any] = {"index": idx}
            for child in cs_elem:
                tag = child.tag
                val = child.get("Value")
                if val is not None:
                    try:
                        if "." in val or "e" in val.lower():
                            params[tag] = float(val)
                        else:
                            params[tag] = int(val)
                    except ValueError:
                        params[tag] = val
                else:
                    params[tag] = child.text or ""
            cut_settings[idx] = params
            self._cut_setting_kinds[idx] = (
                "image" if cs_elem.tag == "CutSetting_Img" else "cut"
            )
        return cut_settings

    def _render_bitmaps_to_svg(self) -> bytes | None:
        if not self._bitmaps:
            return None

        min_x = float("inf")
        min_y = float("inf")
        max_x = float("-inf")
        max_y = float("-inf")
        image_tags: list[str] = []

        for bm in self._bitmaps:
            hw, hh = bm.width / 2.0, bm.height / 2.0
            a, b, c, d, tx, ty = bm.xform.for_cairo()
            data_url = "data:image/png;base64," + base64.b64encode(
                bm.png_data
            ).decode("ascii")
            transform = f"matrix({a} {-b} {c} {-d} {tx} {-ty})"

            corners_lx = [-hw, hw, hw, -hw]
            corners_ly = [-hh, -hh, hh, hh]
            for lx, ly in zip(corners_lx, corners_ly):
                sx = a * lx + c * ly + tx
                sy = -(b * lx + d * ly + ty)
                min_x = min(min_x, sx)
                min_y = min(min_y, sy)
                max_x = max(max_x, sx)
                max_y = max(max_y, sy)

            image_tags.append(
                f'<image x="{-hw}" y="{-hh}" '
                f'width="{bm.width}" height="{bm.height}" '
                f'transform="{transform}" '
                f'xlink:href="{data_url}"/>'
            )

        if min_x == float("inf"):
            return None

        vw = max(max_x - min_x, 1.0)
        vh = max(max_y - min_y, 1.0)
        svg_parts = [
            (
                '<svg xmlns="http://www.w3.org/2000/svg"'
                ' xmlns:xlink="http://www.w3.org/1999/xlink"'
                f' viewBox="{min_x} {min_y} {vw} {vh}">'
            )
        ]
        svg_parts.extend(image_tags)
        svg_parts.append("</svg>")
        return "".join(svg_parts).encode("utf-8")

    def create_source_asset(self, parse_result: ParsingResult) -> SourceAsset:
        _, _, w, h = parse_result.document_bounds

        merged = Geometry()
        for geo in self._geometries_by_layer.values():
            if geo:
                merged.extend(geo)
        thumbnail_data = (
            render_geometry_to_png(
                merged,
                256,
                line_width=2.0,
                color=(0.2, 0.2, 0.2, 1.0),
            )
            if not merged.is_empty()
            else None
        )

        # Store LightBurn cut settings in source asset metadata so they
        # survive project save/load and can be re-applied on re-import.
        cut_settings_by_name: dict[str, dict[str, Any]] = {}
        for idx, cs in self._cut_settings.items():
            name = cs.get("name", str(idx))
            cut_settings_by_name[name] = dict(cs)

        source = SourceAsset(
            source_file=self.source_file,
            original_data=self.raw_data,
            renderer=LIGHTBURN_RENDERER,
            thumbnail_data=thumbnail_data,
            width_mm=w,
            height_mm=h,
        )
        source.metadata["lightburn_cut_settings"] = cut_settings_by_name

        if self._bitmaps:
            svg_data = self._render_bitmaps_to_svg()
            if svg_data:
                source.base_render_data = svg_data

        return source

    def _trace_bitmaps(
        self,
        parse_result: ParsingResult,
        spec: TraceSpec,
    ) -> dict[str | None, Geometry]:
        geometries_by_layer: dict[str | None, Geometry] = {}
        for bm in self._bitmaps:
            layer_id = str(bm.cut_index)
            try:
                img = pyvips.Image.pngload_buffer(
                    bm.png_data, access=pyvips.Access.SEQUENTIAL
                )
            except pyvips.Error:
                logger.warning("Failed to load bitmap for tracing")
                continue

            normalized = util.normalize_to_rgba(img)
            if normalized is None:
                continue

            surface = util.vips_rgba_to_cairo_surface(normalized)
            traced_geom_list = trace_surface(surface, spec)

            traced_geo = Geometry()
            for g in traced_geom_list:
                traced_geo.extend(g)

            if traced_geo.is_empty():
                continue

            traced_geo = _apply_xform_to_geo(traced_geo, bm.xform)
            if layer_id not in geometries_by_layer:
                geometries_by_layer[layer_id] = Geometry()
            geometries_by_layer[layer_id].extend(traced_geo)

        return geometries_by_layer

    def vectorize(
        self,
        parse_result: ParsingResult,
        spec: VectorizationSpec,
    ) -> VectorizationResult:
        if isinstance(spec, TraceSpec):
            traced = self._trace_bitmaps(parse_result, spec)
            merged = Geometry()
            for geo in traced.values():
                merged.extend(geo)
            return VectorizationResult(
                geometries_by_layer=traced or {None: merged},
                source_parse_result=parse_result,
            )

        split_layers = False
        active_layers_set = None
        if isinstance(spec, PassthroughSpec):
            split_layers = spec.layer_source is not LayerSource.FLAT
            if spec.active_layer_ids:
                active_layers_set = set(spec.active_layer_ids)

        geometries: dict[str | None, Geometry]
        if active_layers_set:
            geometries = {
                layer_id: geo
                for layer_id, geo in self._geometries_by_layer.items()
                if layer_id in active_layers_set
            }
        else:
            g: dict[str | None, Geometry] = {}
            for k, v in self._geometries_by_layer.items():
                g[k] = v
            geometries = g

        merged_geo = Geometry()
        for geo in geometries.values():
            merged_geo.extend(geo)

        if split_layers:
            final_geometries: dict[str | None, Geometry] = geometries or {
                None: merged_geo
            }
        else:
            final_geometries = {None: merged_geo}

        # Build per-layer settings from cut settings for the assembler.
        layer_settings: dict[str | None, dict[str, Any]] = {}
        for layer_id in final_geometries:
            if layer_id is None:
                continue
            try:
                layer_idx = int(layer_id)
            except (ValueError, TypeError):
                continue
            cs = self._cut_settings.get(layer_idx)
            if cs is None:
                continue
            config = _build_step_config(cs)
            if not config:
                continue
            if self._cut_setting_kinds.get(layer_idx) == "image":
                config["step_type"] = "EngraveStep"
                # EngraveStep modulates between min_power_level /
                # max_power_level; LightBurn's power is the raster
                # ceiling, so mirror it into max_power_level as well.
                if "power" in config:
                    config["max_power_level"] = config["power"]
            layer_settings[layer_id] = config

        return VectorizationResult(
            geometries_by_layer=final_geometries,
            source_parse_result=parse_result,
            layer_settings=layer_settings,
            nodes=self._visible_nodes(active_layers_set),
            layer_node_ids={
                layer_id: list(node_ids)
                for layer_id, node_ids in self._layer_node_ids.items()
            },
        )

    def _visible_nodes(
        self,
        active_layers_set: set[str] | None,
    ) -> list[ShapeGroup | Shape]:
        """The structure the import leaves in.

        Deselecting every layer a group draws on drops the group, which
        is what deselecting a layer does to its geometry. Flattening
        keeps the tree: the layout merges each group into one part
        rather than the importer dropping the structure.
        """
        if not active_layers_set:
            return list(self._nodes)
        layers_of = _layers_by_node(self._layer_node_ids)
        kept: list[ShapeGroup | Shape] = []
        for node in self._nodes:
            visible = _prune_to_layers(node, active_layers_set, layers_of)
            if visible is not None:
                kept.append(visible)
        return kept

    def _layer_order_key(self, cut_index: int) -> tuple[int, int]:
        """Sort key placing layers in the file's cut order."""
        cut_setting = self._cut_settings.get(cut_index, {})
        return (int(cut_setting.get("priority", cut_index)), cut_index)

    def _read_structure(
        self, project: ET.Element, path_cache: PathDataCache
    ) -> tuple[list[ShapeGroup | Shape], dict[str | None, list[str]]]:
        """The file's content as a tree, and the layers covering each node.

        A group becomes a ``ShapeGroup``, and a shape outside every group
        becomes a top-level ``Shape``, so the whole file is described and
        nothing is left over to be placed a second way.
        """
        nodes: list[ShapeGroup | Shape] = []
        layer_node_ids: dict[str | None, list[str]] = {}
        for index, shape_elem in enumerate(project.findall("Shape")):
            if shape_elem.get("Type") == "Group":
                built = _group_node(
                    shape_elem,
                    self._cut_settings,
                    path_cache,
                    (index,),
                    [],
                    layer_node_ids,
                )
                if built is not None:
                    nodes.append(built[0])
                continue
            result = _shape_to_geometry(
                shape_elem, self._cut_settings, None, path_cache
            )
            if result is None:
                continue
            cut_index, geo = result
            shape_id = f"lightburn-shape-{index}"
            nodes.append(Shape(shape_id=shape_id, geometry=geo))
            _add_covered(layer_node_ids, str(cut_index), shape_id)
        return nodes, layer_node_ids

    def parse(self) -> ParsingResult | None:
        try:
            root = ET.fromstring(self.raw_data)
        except ET.ParseError as e:
            self.add_error(
                _("LightBurn file is corrupt or invalid: {}").format(e)
            )
            return None

        project = root.find("LightBurnProject")
        if project is None:
            project = root

        self._cut_settings = self._parse_cut_settings(project)
        self._bitmaps = []

        geometries_by_layer: dict[str, Geometry] = {}
        shape_count_by_layer: dict[int, int] = {}
        path_cache = PathDataCache()

        for shape_elem in project.findall("Shape"):
            for cut_idx, geo in _shape_to_layer_geometries(
                shape_elem, self._cut_settings, self._bitmaps, path_cache
            ):
                layer_id = str(cut_idx)
                if layer_id not in geometries_by_layer:
                    geometries_by_layer[layer_id] = Geometry()
                geometries_by_layer[layer_id].extend(geo)
                shape_count_by_layer[cut_idx] = (
                    shape_count_by_layer.get(cut_idx, 0) + 1
                )

        self._nodes, self._layer_node_ids = self._read_structure(
            project, path_cache
        )

        geometries_by_layer = dict(
            sorted(
                geometries_by_layer.items(),
                key=lambda item: self._layer_order_key(int(item[0])),
            )
        )
        self._geometries_by_layer = geometries_by_layer

        for idx, cs in self._cut_settings.items():
            cs["shape_count"] = shape_count_by_layer.get(idx, 0)

        all_geo = Geometry()
        for geo in geometries_by_layer.values():
            if geo:
                all_geo.extend(geo)

        if all_geo.is_empty():
            document_bounds = (0.0, 0.0, 0.0, 0.0)
        else:
            min_x, min_y, max_x, max_y = all_geo.rect()
            w = max(max_x - min_x, 1e-9)
            h = max(max_y - min_y, 1e-9)
            document_bounds = (min_x, min_y, w, h)

        temp_result = ParsingResult(
            document_bounds=document_bounds,
            native_unit_to_mm=1.0,
            is_y_down=False,
            layers=[],
            world_frame_of_reference=document_bounds,
            background_world_transform=None,  # type: ignore
        )

        bg_item = NormalizationEngine.calculate_layout_item(
            document_bounds, temp_result
        )

        layer_geometries: list[LayerGeometry] = []
        for layer_id, geo in geometries_by_layer.items():
            if geo.is_empty():
                continue
            min_x, min_y, max_x, max_y = geo.rect()
            w = max(max_x - min_x, 1e-9)
            h = max(max_y - min_y, 1e-9)
            cs = self._cut_settings.get(int(layer_id), {})
            name = cs.get("name", layer_id)
            layer_geometries.append(
                LayerGeometry(
                    layer_id=layer_id,
                    name=str(name),
                    content_bounds=(min_x, min_y, w, h),
                )
            )

        return ParsingResult(
            document_bounds=document_bounds,
            native_unit_to_mm=1.0,
            is_y_down=False,
            layers=layer_geometries,
            world_frame_of_reference=document_bounds,
            background_world_transform=bg_item.world_matrix,
        )

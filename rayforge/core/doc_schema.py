"""Versioned schema migrations for .ryp documents.

Documents did not carry a schema version historically (schema_version
absent means version 0, the layer-based format). :func:`migrate`
chains pure dict→dict transforms up to
:data:`CURRENT_DOC_SCHEMA_VERSION` and stamps the result, so
``Doc.from_dict`` always parses current-format data. Every future
document-model change adds one migration function here and bumps the
version; legacy branches never accumulate in model code.
"""

from __future__ import annotations

import copy
import logging
import uuid
from collections.abc import Callable
from gettext import gettext as _
from typing import Any

from raygeo.geo import Matrix

logger = logging.getLogger(__name__)

CURRENT_DOC_SCHEMA_VERSION = 8

_IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

# Fields of a schema-0 layer that describe the layer itself. Everything
# else on the layer dict is carried over to the workflow it becomes.
_LAYER_KEYS = {
    "uid",
    "type",
    "name",
    "matrix",
    "visible",
    "color",
    "post_processors_dicts",
    "wcs",
    "rotary_enabled",
    "rotary_diameter",
    "rotary_module_uid",
    "stock_material_uid",
    "children",
}

# Settings that describe the physical setup. Schema-0 layers sharing
# these values can live in one schema-1 layer.
_SETUP_KEYS = (
    "wcs",
    "rotary_enabled",
    "rotary_diameter",
    "rotary_module_uid",
    "stock_material_uid",
)


def _migrate_v0_to_v1(data: dict[str, Any]) -> dict[str, Any]:
    """Turns schema-0 layers into the flat schema-1 document.

    A schema-0 layer was one operation pass over the document, which is
    exactly what a schema-1 workflow is. Each old layer becomes a
    workflow restricted to its own workpieces. Layers sharing physical
    settings become one setup, and the document owns the parts, stock,
    and workflows directly.

    Layers with different setup settings (WCS, rotary, stock material)
    cannot share one setup, so they are grouped by those settings.
    Document-level stock moves into the first setup.
    """
    children = copy.deepcopy(data.get("children", []))
    old_layers = [c for c in children if c.get("type") == "layer"]
    stocks = [c for c in children if c.get("type") == "stockitem"]
    others = [
        c for c in children if c.get("type") not in ("layer", "stockitem")
    ]

    groups = _group_layers(old_layers)
    new_layers: list[dict[str, Any]] = []
    for new_index, group in enumerate(groups):
        new_layers.append(_group_to_v1(group, new_index))

    if stocks:
        if new_layers:
            new_layers[0]["children"] = stocks + new_layers[0]["children"]
        else:
            new_layers.append(
                {
                    "uid": str(uuid.uuid4()),
                    "type": "layer",
                    "name": _("Layer 1"),
                    "matrix": copy.deepcopy(_IDENTITY),
                    "visible": True,
                    "children": stocks,
                }
            )

    result = dict(data)
    result["children"] = _migrate_import_modes(new_layers + others)
    active_index = data.get("active_layer_index")
    if isinstance(active_index, int):
        for group_index, group in enumerate(groups):
            if any(index == active_index for index, _layer in group):
                result["active_setup_uid"] = new_layers[group_index]["uid"]
                break
    return _flatten_layers(result)


def _setup_key(layer: dict[str, Any]) -> tuple[Any, ...]:
    """The normalized physical setup of a schema-0 layer."""
    return (
        layer.get("wcs"),
        bool(layer.get("rotary_enabled", False)),
        float(layer.get("rotary_diameter", 25.0)),
        layer.get("rotary_module_uid"),
        layer.get("stock_material_uid"),
    )


def _group_layers(
    layers: list[dict[str, Any]],
) -> list[list[tuple[int, dict[str, Any]]]]:
    """Groups old layers by their physical setup, preserving order."""
    groups: list[list[tuple[int, dict[str, Any]]]] = []
    keys: list[tuple[Any, ...]] = []
    for index, layer in enumerate(layers):
        key = _setup_key(layer)
        try:
            position = keys.index(key)
        except ValueError:
            keys.append(key)
            groups.append([])
            position = len(groups) - 1
        groups[position].append((index, layer))
    return groups


def _group_to_v1(
    group: list[tuple[int, dict[str, Any]]], index: int
) -> dict[str, Any]:
    """Builds one schema-1 layer from a group of same-setup old layers."""
    first = group[0][1]
    new_layer: dict[str, Any] = {
        "uid": str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"rayforge-layer:{first.get('uid', index)}",
            )
        ),
        "type": "layer",
        "name": _("Layer {number}").format(number=index + 1),
        "matrix": copy.deepcopy(_IDENTITY),
        "visible": any(
            layer.get("visible", True) for _old_index, layer in group
        ),
        "children": [],
    }
    for key in _SETUP_KEYS:
        if key in first:
            new_layer[key] = copy.deepcopy(first[key])

    children: list[dict[str, Any]] = []
    for _old_index, old_layer in group:
        children.extend(_layer_children_to_v1(old_layer))
    new_layer["children"] = children
    return new_layer


def _layer_children_to_v1(source: dict[str, Any]) -> list[dict[str, Any]]:
    """Converts one old layer's children into a workflow and content."""
    layer_matrix = source.get("matrix")
    content: list[dict[str, Any]] = []
    workflows: list[dict[str, Any]] = []
    for child in source.get("children", []):
        if child.get("type") == "workflow":
            workflows.append(child)
        else:
            content.append(child)

    workpiece_uids = _collect_workpiece_uids(content)
    part_names = _collect_workpiece_names(content)
    if not workflows:
        workflows = [
            {
                "uid": source.get("uid"),
                "type": "workflow",
                "name": source.get("name", ""),
                "matrix": copy.deepcopy(_IDENTITY),
                "children": [],
            }
        ]

    result: list[dict[str, Any]] = []
    for index, workflow in enumerate(workflows):
        result.append(
            _workflow_to_v1(
                source,
                workflow,
                index,
                workpiece_uids,
                part_names,
            )
        )
    for item in content:
        item = copy.deepcopy(item)
        item["matrix"] = _bake_matrix(layer_matrix, item.get("matrix"))
        result.append(item)
    return result


def _workflow_to_v1(
    layer: dict[str, Any],
    workflow: dict[str, Any],
    index: int,
    workpiece_uids: list[str],
    part_names: set[str],
) -> dict[str, Any]:
    """Builds the workflow for one old layer."""
    migrated = copy.deepcopy(workflow)
    migrated["type"] = "workflow"
    # The old layer transform has nowhere to go: a workflow's matrix is
    # not consumed by anything. Drop it rather than carry a value that
    # only ever round-trips.
    migrated.pop("matrix", None)
    migrated["workpiece_uids"] = list(workpiece_uids)
    if index == 0:
        # The old layer's uid identified the cut span in jobs, so the
        # workflow inherits it. Its name is the user-visible operation.
        migrated["uid"] = layer.get("uid", migrated.get("uid"))
        layer_name = layer.get("name")
        workflow_name = workflow.get("name")
        if (
            layer_name
            and layer_name in part_names
            and workflow_name
            and workflow_name != layer_name
        ):
            # An old layer named after its only part makes a confusing
            # workflow name; keep the more descriptive old workflow name.
            migrated["name"] = workflow_name
        else:
            migrated["name"] = layer_name or workflow_name or _("Workflow")
        for key, value in layer.items():
            if key not in _LAYER_KEYS and key not in migrated:
                migrated[key] = copy.deepcopy(value)

    color = layer.get("color")
    if color is not None:
        migrated["color"] = color
    post_processors = layer.get("post_processors_dicts")
    if post_processors:
        migrated["post_processors_dicts"] = copy.deepcopy(post_processors)
    step_uids = migrated.get("workpiece_uids", [])
    for step in migrated.get("children", []):
        if step.get("type") != "step":
            continue
        if not step.get("workpiece_uids"):
            step["workpiece_uids"] = list(step_uids)
    return migrated


def _collect_workpiece_uids(items: list[dict[str, Any]]) -> list[str]:
    """Collects the uids of all workpieces in a content subtree."""
    uids: list[str] = []
    for item in items:
        uid = item.get("uid")
        if item.get("type") == "workpiece" and uid:
            uids.append(uid)
        uids.extend(_collect_workpiece_uids(item.get("children", [])))
    return uids


def _collect_workpiece_names(items: list[dict[str, Any]]) -> set[str]:
    """Collects the names of all workpieces in a content subtree."""
    names: set[str] = set()
    for item in items:
        name = item.get("name")
        if item.get("type") == "workpiece" and name:
            names.add(name)
        names.update(_collect_workpiece_names(item.get("children", [])))
    return names


def _bake_matrix(
    parent: list[list[float]] | None, child: list[list[float]] | None
) -> list[list[float]]:
    """Composes an old layer transform into a child's transform."""
    if parent is None:
        return (
            copy.deepcopy(child)
            if child is not None
            else copy.deepcopy(_IDENTITY)
        )
    parent_matrix = Matrix.from_list(parent)
    if parent_matrix == Matrix.identity():
        return (
            copy.deepcopy(child)
            if child is not None
            else copy.deepcopy(_IDENTITY)
        )
    child_matrix = (
        Matrix.from_list(child) if child is not None else Matrix.identity()
    )
    return (parent_matrix @ child_matrix).to_list()


def _migrate_import_modes(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Renames the legacy new-layers import mode in segment specs."""
    for item in items:
        segment = item.get("source_segment")
        if isinstance(segment, dict):
            spec = segment.get("vectorization_spec")
            if (
                isinstance(spec, dict)
                and spec.get("layer_import_mode") == "new_layers"
            ):
                spec = dict(spec)
                spec["layer_import_mode"] = "new_workflows"
                segment = dict(segment)
                segment["vectorization_spec"] = spec
                item["source_segment"] = segment
        children = item.get("children")
        if isinstance(children, list):
            _migrate_import_modes(children)
    return items


_LAYER_TO_SETUP_KEYS = {
    "uid",
    "type",
    "name",
    "matrix",
    "visible",
    "children",
    "rotary_enabled",
    "rotary_diameter",
    "rotary_module_uid",
    "stock_material_uid",
    "wcs",
    "stock_uids",
}


def _flatten_layers(data: dict[str, Any]) -> dict[str, Any]:
    """Flattens the intermediate layer form into the document model.

    Each layer becomes a setup; its parts and stock move to the
    document, and its workflows reference the setup. The layer
    transform is baked into every item it used to contain.

    Every workflow that used the implicit part form receives the
    layer's part UIDs, and every step that used the implicit form
    receives its workflow's part UIDs. Workflows then drop their own
    part list: only steps store part assignments.
    """
    result = copy.deepcopy(data)
    children = result.get("children", [])
    layers = [c for c in children if c.get("type") == "layer"]
    others = [c for c in children if c.get("type") != "layer"]

    setups: list[dict[str, Any]] = []
    flat: list[dict[str, Any]] = []
    for layer in layers:
        layer.setdefault("uid", str(uuid.uuid4()))
        setups.append(_layer_to_setup(layer))
        flat.extend(_layer_children_to_flat(layer))

    if not setups:
        setup = _empty_setup()
        setups.append(setup)
    default_uid = setups[0]["uid"]

    for item in flat:
        if item.get("type") == "workflow" and not item.get("setup_uid"):
            item["setup_uid"] = default_uid

    result["children"] = setups + flat + others
    setup_uids = {setup["uid"] for setup in setups}
    if result.get("active_setup_uid") not in setup_uids:
        result["active_setup_uid"] = setups[0]["uid"]
    result.pop("active_layer_index", None)
    return result


def _empty_setup() -> dict[str, Any]:
    """A setup for documents that had no layer to convert."""
    return {
        "uid": str(uuid.uuid4()),
        "type": "setup",
        "name": _("Setup 1"),
        "rotary_enabled": False,
        "rotary_diameter": 25.0,
        "rotary_module_uid": None,
        "stock_material_uid": None,
        "wcs": None,
        "stock_uids": [],
    }


def _layer_to_setup(layer: dict[str, Any]) -> dict[str, Any]:
    """Builds a setup from a schema-1 layer's machine configuration."""
    setup: dict[str, Any] = {
        "uid": layer["uid"],
        "type": "setup",
        "name": layer.get("name", _("Setup")),
        "rotary_enabled": bool(layer.get("rotary_enabled", False)),
        "rotary_diameter": float(layer.get("rotary_diameter", 25.0)),
        "rotary_module_uid": layer.get("rotary_module_uid"),
        "stock_material_uid": layer.get("stock_material_uid"),
        "wcs": layer.get("wcs"),
        "stock_uids": _collect_stock_uids(layer.get("children", [])),
    }
    for key, value in layer.items():
        if key not in _LAYER_TO_SETUP_KEYS:
            setup[key] = copy.deepcopy(value)
    return setup


def _collect_stock_uids(items: list[dict[str, Any]]) -> list[str]:
    """Collects the uids of a layer's direct stock items."""
    return [
        item["uid"]
        for item in items
        if item.get("type") == "stockitem" and item.get("uid")
    ]


def _layer_children_to_flat(layer: dict[str, Any]) -> list[dict[str, Any]]:
    """Moves a layer's content and workflows into the flat document."""
    layer_matrix = layer.get("matrix")
    layer_uids = _collect_workpiece_uids(layer.get("children", []))
    items: list[dict[str, Any]] = []
    for child in layer.get("children", []):
        if child.get("type") == "workflow":
            items.append(_workflow_to_flat(child, layer["uid"], layer_uids))
            continue
        item = copy.deepcopy(child)
        item["matrix"] = _bake_matrix(layer_matrix, child.get("matrix"))
        items.append(item)
    return items


def _workflow_to_flat(
    workflow: dict[str, Any],
    setup_uid: str,
    layer_uids: list[str],
) -> dict[str, Any]:
    """Moves one workflow out of its layer and assigns its steps' parts."""
    migrated = copy.deepcopy(workflow)
    migrated["setup_uid"] = setup_uid
    migrated.pop("matrix", None)
    workflow_uids = migrated.pop("workpiece_uids", None)
    if not workflow_uids:
        workflow_uids = list(layer_uids)
    for step in migrated.get("children", []):
        if step.get("type") != "step":
            continue
        if not step.get("workpiece_uids"):
            step["workpiece_uids"] = list(workflow_uids)
    return migrated


def _migrate_v1_to_v2(data: dict[str, Any]) -> dict[str, Any]:
    """Folds the legacy asset dictionaries into the unified asset list.

    Early files stored stock and sketches in separate dictionaries and
    stock items separately from their asset. Schema 1 has one ``assets``
    list and stock items referencing it by uid, so the old loaders in
    ``Doc.from_dict`` are expressed here once instead of running on
    every load.
    """
    result = copy.deepcopy(data)

    assets = list(result.get("assets") or [])
    for legacy_key in ("stock_assets", "sketches", "source_assets"):
        assets.extend((result.get(legacy_key) or {}).values())

    children = list(result.get("children") or [])
    for item_data in result.pop("stock_items", None) or []:
        if "geometry" in item_data and "stock_asset_uid" not in item_data:
            # The old shape kept the geometry on the item. Split it into
            # an asset and a reference, the way schema 1 stores it.
            asset = {
                "uid": str(uuid.uuid4()),
                "type": "stock",
                "name": item_data.get("name", "Stock"),
                "geometry": item_data.get("geometry"),
                "thickness": item_data.get("thickness"),
                "material_uid": item_data.get("material_uid"),
            }
            assets.append(asset)
            children.append(
                {
                    "uid": item_data["uid"],
                    "type": "stockitem",
                    "name": item_data.get("name", "Stock"),
                    "matrix": item_data["matrix"],
                    "visible": item_data.get("visible", True),
                    "stock_asset_uid": asset["uid"],
                }
            )
        else:
            children.append(item_data)

    for key in ("stock_assets", "sketches", "source_assets"):
        result.pop(key, None)

    result["assets"] = assets
    result["children"] = children
    return result


def _migrate_v2_to_v3(data: dict[str, Any]) -> dict[str, Any]:
    """Gives every stock item an ``enabled`` flag.

    Before this version, hiding a stock item also left it out of the
    job: the material fold and the boundary cropping steps clip to both
    read ``visible``. The two concerns are now separate, so an old file
    whose stock was hidden must load as disabled to keep producing the
    same job.
    """
    result = copy.deepcopy(data)

    def _enable(items: list[dict[str, Any]]) -> None:
        for item in items:
            if item.get("type") == "stockitem" and "enabled" not in item:
                item["enabled"] = item.get("visible", True)
            # Schema 1 kept stock inside a setup's children; visit the
            # subtree so either shape is covered.
            _enable(item.get("children") or [])

    _enable(result.get("children") or [])
    return result


def _migrate_v3_to_v4(data: dict[str, Any]) -> dict[str, Any]:
    """Renames a step's ``workpiece_uids`` to ``target_uids``.

    The name said what a step's targets happened to be rather than what
    they are, which is a step target: a part or a group of parts. Both
    legacy keys are consumed here rather than in ``Step.from_dict``, so
    the model only ever sees the current shape. A step that named no
    target ends up without the key, which is what "no targets" means.
    """
    result = copy.deepcopy(data)

    def _rename(items: list[dict[str, Any]]) -> None:
        for item in items:
            if item.get("type") == "step":
                uids = item.pop("workpiece_uids", None)
                single = item.pop("generated_workpiece_uid", None)
                if uids is None and single:
                    uids = [single]
                if uids is not None:
                    item["target_uids"] = list(uids)
            _rename(item.get("children") or [])

    _rename(result.get("children") or [])
    return result


def _migrate_v4_to_v5(data: dict[str, Any]) -> dict[str, Any]:
    """Rewrites the old import options into a layer source.

    ``LayerImportMode`` used to carry a third state, ``flatten``, and the
    spec carried a ``group_imported_layers`` flag. Both described what the
    import divided a file into, which ``layer_source`` states directly now,
    so they are consumed here rather than in ``PassthroughSpec.from_dict``:
    the model only ever sees the current shape.
    """
    result = copy.deepcopy(data)

    def _rewrite(items: list[dict[str, Any]]) -> None:
        for item in items:
            segment = item.get("source_segment")
            if isinstance(segment, dict):
                spec = segment.get("vectorization_spec")
                if isinstance(spec, dict):
                    spec = dict(spec)
                    spec.pop("group_imported_layers", None)
                    if spec.get("layer_source") == "svg_layers":
                        spec["layer_source"] = "layers"
                    if spec.get("layer_import_mode") == "flatten":
                        spec["layer_import_mode"] = "new_workflows"
                        spec["layer_source"] = "flat"
                    if spec.get("layer_import_mode") == "new_layers":
                        spec["layer_import_mode"] = "new_workflows"
                    segment = dict(segment)
                    segment["vectorization_spec"] = spec
                    item["source_segment"] = segment
            _rewrite(item.get("children") or [])

    _rewrite(result.get("children") or [])
    return result


def _migrate_v5_to_v6(data: dict[str, Any]) -> dict[str, Any]:
    """Gives every workflow an explicit ``workflow_type``.

    Before this version a workflow had no class of its own: every one
    ran step by step. Writing the class here keeps the model free of a
    migration branch and lets an unknown type from a newer build stay in
    ``extra``.
    """
    result = copy.deepcopy(data)

    def _add_type(items: list[dict[str, Any]]) -> None:
        for item in items:
            if item.get("type") == "workflow" and "workflow_type" not in item:
                item["workflow_type"] = "WorkflowByStep"
            _add_type(item.get("children") or [])

    _add_type(result.get("children") or [])
    return result


def _migrate_v6_to_v7(data: dict[str, Any]) -> dict[str, Any]:
    """Splits a segment's flat spec into an ``ImportSpec``.

    A segment stored one spec that said both how its vectors were made
    and which layers were imported and how they joined a workflow. Those
    document-level choices live on ``ImportSpec`` now, so they are hoisted
    into it here: a vectorization spec only ever describes geometry.
    """
    result = copy.deepcopy(data)

    def _rewrite(items: list[dict[str, Any]]) -> None:
        for item in items:
            segment = item.get("source_segment")
            if isinstance(segment, dict):
                legacy = segment.get("vectorization_spec")
                if isinstance(legacy, dict):
                    segment = dict(segment)
                    vectorization = dict(legacy)
                    active_layer_ids = vectorization.pop(
                        "active_layer_ids", None
                    )
                    layer_import_mode = vectorization.pop(
                        "layer_import_mode", "map_to_existing"
                    )
                    target_workflow_uid = vectorization.pop(
                        "target_workflow_uid", None
                    )
                    segment.pop("vectorization_spec", None)
                    segment["import_spec"] = {
                        "vectorization": vectorization,
                        "active_layer_ids": active_layer_ids,
                        "layer_import_mode": layer_import_mode,
                        "target_workflow_uid": target_workflow_uid,
                    }
                    item["source_segment"] = segment
            _rewrite(item.get("children") or [])

    _rewrite(result.get("children") or [])
    return result


def _migrate_v7_to_v8(data: dict[str, Any]) -> dict[str, Any]:
    """Turns step target uids into explicit target objects.

    A target used to be a bare uid list. It is now a list of
    ``{"uid": ...}`` objects, so a target can also name the source layer
    it is scoped to. Old targets have no scope.
    """
    result = copy.deepcopy(data)

    def rewrite_steps(item: dict[str, Any]) -> None:
        if item.get("type") == "step":
            if "targets" not in item:
                item["targets"] = [
                    {"uid": uid} for uid in item.pop("target_uids", [])
                ]
            else:
                item.pop("target_uids", None)
        for child in item.get("children") or []:
            rewrite_steps(child)

    for child in result.get("children") or []:
        rewrite_steps(child)
    return result


_MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {
    1: _migrate_v0_to_v1,
    2: _migrate_v1_to_v2,
    3: _migrate_v2_to_v3,
    4: _migrate_v3_to_v4,
    5: _migrate_v4_to_v5,
    6: _migrate_v5_to_v6,
    7: _migrate_v6_to_v7,
    8: _migrate_v7_to_v8,
}


def migrate(data: dict[str, Any]) -> dict[str, Any]:
    """Chains all migrations up to the current version and stamps it.

    Passes the dict through unchanged when it is already current. The
    input dict is not mutated.
    """
    version = data.get("schema_version", 0)
    if version > CURRENT_DOC_SCHEMA_VERSION:
        logger.warning(
            "Document schema version %s is newer than this app "
            "understands (%s); loading as-is",
            version,
            CURRENT_DOC_SCHEMA_VERSION,
        )
        return data
    result = data
    while version < CURRENT_DOC_SCHEMA_VERSION:
        version += 1
        migration = _MIGRATIONS.get(version)
        if migration is None:
            raise ValueError(f"No migration to schema version {version}")
        result = migration(result)
    result["schema_version"] = CURRENT_DOC_SCHEMA_VERSION
    return result

"""The specification of one import.

An ``ImportSpec`` is Rayforge's request for an import. It is not
``raygeo.importing.ImportSpec``, which describes what one reader does
with a file.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .vectorization_spec import VectorizationSpec


class LayerImportMode(Enum):
    """Determines which workflow imported parts are added to.

    A mode decides the steps, never the document objects: the groups and
    parts an import produces are the file's own structure and do not
    depend on this choice.
    """

    #: Add the parts to one existing workflow, named by
    #: ``ImportSpec.target_workflow_uid``.
    MAP_TO_EXISTING = "map_to_existing"
    #: Give each source layer a workflow of its own.
    NEW_WORKFLOWS = "new_workflows"


class RunOrder(Enum):
    """The order a derived workflow runs its work in.

    AUTO lets the import decide: part by part when one group spans more
    than one layer, otherwise layer by layer.
    """

    AUTO = "auto"
    PART_BY_PART = "part_by_part"
    LAYER_BY_LAYER = "layer_by_layer"


@dataclass
class ImportSpec:
    """Everything one import is asked for.

    The specification has two parts. ``vectorization`` is what the
    geometry-producing phase needs and all it ever sees. The rest
    describes the document: which division of the file to take, which of
    its layers to import, and how the result joins the document's
    workflows. Keeping them apart means the phase that makes the vectors
    depends only on geometry-relevant settings.

    Attributes:
        vectorization: How the file becomes vectors. Tracing settings,
            passthrough parsing, and the units the file is read in.
        active_layer_ids: The layers of the vectorization's division to
            import, or None to import all of them. Applied after
            vectorizing, so the vectorization phase does not read it.
        layer_import_mode: Whether the imported parts join one existing
            workflow or get a workflow per source layer.
        target_workflow_uid: The workflow to add to when
            ``layer_import_mode`` is ``MAP_TO_EXISTING``. None means the
            document has no workflow to add to, so one is created.
        run_order: The order a built workflow runs in, or None when the
            import contributes no workflow. Import-time only: a reload
            and a reimport keep the document's workflows, so a segment
            does not store it.
        step_type_of_color: Resolves a colour to the step class a colour
            rule gives it. Runtime only, never serialized: the rules are
            application state, so the same document can be opened by a
            build with different ones.
    """

    vectorization: VectorizationSpec
    active_layer_ids: list[str] | None = None
    layer_import_mode: LayerImportMode = LayerImportMode.MAP_TO_EXISTING
    target_workflow_uid: str | None = None
    run_order: RunOrder | None = None
    step_type_of_color: Callable[[str], str | None] | None = field(
        default=None, compare=False
    )

    def to_dict(self) -> dict[str, Any]:
        """Serializes the specification to a dictionary.

        ``run_order`` is left out: it decides the workflow an import
        builds, and neither a reload nor a reimport builds one.
        """
        return {
            "vectorization": self.vectorization.to_dict(),
            "active_layer_ids": self.active_layer_ids,
            "layer_import_mode": self.layer_import_mode.value,
            "target_workflow_uid": self.target_workflow_uid,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ImportSpec:
        """Factory to create an ImportSpec from a dictionary.

        A stored ``run_order`` is still read, so a document written
        before the order stopped being stored keeps its choice.
        """
        return cls(
            vectorization=VectorizationSpec.from_dict(data["vectorization"]),
            active_layer_ids=data.get("active_layer_ids"),
            layer_import_mode=LayerImportMode(
                data.get("layer_import_mode")
                or LayerImportMode.MAP_TO_EXISTING.value
            ),
            target_workflow_uid=data.get("target_workflow_uid"),
            run_order=RunOrder(data["run_order"])
            if data.get("run_order")
            else None,
        )

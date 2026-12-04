"""The row for one workpiece, with the features detected in it."""

from gettext import gettext as _
from gettext import ngettext

from ...core.workpiece import WorkPiece, WorkpieceFeatureKind
from .feature_node import FeatureNode, FeatureRef
from .group_node import ContentNode
from .specs import NodeSpec

_WORKPIECE_ICON = "model-symbolic"
_FEATURE_LABELS = {
    WorkpieceFeatureKind.OUTER_PATHS: _("Outer paths"),
    WorkpieceFeatureKind.INNER_PATHS: _("Inner paths"),
    WorkpieceFeatureKind.OPEN_PATHS: _("Open paths"),
    WorkpieceFeatureKind.FILLS: _("Fills"),
}


class WorkPieceNode(ContentNode):
    """The row for one part, optionally followed by its features."""

    SPEC_KIND = "workpiece"
    default_expanded = False

    @property
    def workpiece(self) -> WorkPiece:
        return self.item

    @property
    def drag_payload(self) -> WorkPiece:
        """Dragging a part row carries the workpiece."""
        return self.workpiece

    @classmethod
    def build_spec(cls, workpiece: WorkPiece, depth: int, context) -> NodeSpec:
        return cls.make_spec(
            uid=workpiece.uid,
            depth=depth,
            label=workpiece.name,
            icon=_WORKPIECE_ICON,
            detail=_size_detail(workpiece),
            eye=True,
            on=workpiece.visible,
            multi_selectable=True,
            selected=workpiece.uid in context.selected,
            has_children=_has_features(workpiece),
            expanded=context.is_expanded(cls, workpiece.uid),
        )

    def install_drag(self, drag) -> None:
        drag.add_source(self, drag.COPY)

    @classmethod
    def child_rows(cls, workpiece: WorkPiece, depth: int, context):
        if not context.is_expanded(cls, workpiece.uid):
            return []
        return _feature_rows(workpiece, depth, context)


def _has_features(workpiece: WorkPiece) -> bool:
    boundaries = workpiece.boundaries
    if boundaries is not None and not boundaries.is_empty():
        return True
    return bool(workpiece.fills)


def _feature_rows(workpiece: WorkPiece, depth: int, context):
    rows = []
    for feature in workpiece.detect_features():
        if feature.kind is WorkpieceFeatureKind.FILLS:
            detail = ngettext("{n} fill", "{n} fills", feature.count).format(
                n=feature.count
            )
        else:
            detail = _("{n} paths").format(n=feature.count)
        rows.append(
            FeatureNode(
                FeatureRef(
                    workpiece.uid,
                    feature.kind.value,
                    _FEATURE_LABELS[feature.kind],
                    detail,
                ),
                context=context,
                depth=depth,
            )
        )
    return rows


def _size_detail(workpiece: WorkPiece) -> str:
    width = workpiece.natural_width_mm
    height = workpiece.natural_height_mm
    if width <= 0 and height <= 0:
        return ""
    return f"{width:.0f} × {height:.0f} mm"

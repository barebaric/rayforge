"""A read-only feature row shown beneath a part."""

from dataclasses import dataclass

from .node import NodeRow
from .specs import NodeSpec


@dataclass(frozen=True)
class FeatureRef:
    """One detected feature of a workpiece, as a row describes it."""

    workpiece_uid: str
    key: str
    label: str
    detail: str = ""


class FeatureNode(NodeRow):
    """A non-editable summary of a feature detected in a workpiece."""

    SPEC_KIND = "feature"
    has_twisty = False
    has_eye = False
    lead_width = 60
    trail_width = 28

    def __init__(self, feature, callbacks=None, context=None, depth=2):
        super().__init__(feature, callbacks, context, depth)

    @classmethod
    def build_spec(cls, feature, depth: int, context) -> NodeSpec:
        return cls.make_spec(
            uid=f"feature:{feature.workpiece_uid}:{feature.key}",
            depth=depth,
            label=feature.label,
            detail=feature.detail,
            selectable=False,
        )

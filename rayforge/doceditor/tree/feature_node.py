"""A read-only feature row shown beneath a part."""

from .node import NodeRow


class FeatureNode(NodeRow):
    """A non-editable summary of a feature detected in a workpiece."""

    has_twisty = False
    has_eye = False
    css_class = "rf-feature"
    lead_width = 60
    trail_width = 28

"""The row for one workpiece, with the features detected in it."""

from .node import NodeRow


class WorkPieceNode(NodeRow):
    """The row for one part, optionally followed by its features."""

    def install_drag(self, drag) -> None:
        drag.add_source(self, drag.MOVE)
        drag.add_content_reorder_target(self)

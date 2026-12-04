"""The row for one group of parts."""

from .node import NodeRow


class GroupNode(NodeRow):
    """The row for one group, optionally followed by what is inside it."""

    hover_reporting = True

"""The color a toolpath is drawn in when nothing names one.

A step and its workflow can both be uncolored, and then the head decides
the color. Settings dialogs show that color in an empty swatch, so a user
clearing a color sees what they will get rather than a meaningless box.

This lives with the dialogs rather than with the shared row widget: which
color applies while none is set is a document question, and the widget
that draws a swatch should not have to know about machines.
"""

from __future__ import annotations

from ...context import get_context
from ...core.color import COLOR_PALETTE


def toolpath_color() -> str:
    """The color the active head draws uncolored toolpaths in.

    Falls back to the palette's first entry when there is no context or
    no machine, which is what the renderer would resolve to as well.
    """
    context = get_context()
    machine = context.machine if context is not None else None
    if machine is not None:
        for head in machine.heads:
            if head.color:
                return head.color
    return COLOR_PALETTE[0]

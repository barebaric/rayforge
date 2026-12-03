"""Row specifications shared by the Parts and Operations trees.

Node classes build a :class:`NodeSpec` from their model item; the
:class:`~rayforge.doceditor.tree.tree.TreeWidget` renders the rows.
Specs are plain frozen data so the builders stay testable without GTK
and survive model changes untouched.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class NodeSpec:
    """One row of a tree.

    ``kind`` selects the row type ("stock", "group", "workpiece",
    "step", "workflow", "part", "target", "workflow_list").
    ``depth`` controls the indent and ``icon`` a symbolic icon;
    ``icon_size`` is the icon's pixel size. ``color`` draws a color
    border on the row's trailing edge (workflow rows use it to carry the
    workflow's color). ``tag`` is a small label shown right after the
    name. ``detail`` is a dimmed summary and
    ``duration`` a right-aligned text column. ``subtitle`` is a dimmed
    second line beneath the label. ``eye`` shows a visibility toggle
    whose state is ``on``. ``active`` marks a setup as the document's
    active setup. ``selectable`` allows a row to be selected at all;
    ``multi_selectable`` additionally allows it to take part in a
    multi-row selection, which is true for items that exist on the
    canvas. ``section`` names the top-level section a section row
    controls, and ``add_tooltip`` labels its add button.
    """

    kind: str
    uid: str
    section: str | None = None
    depth: int = 0
    label: str = ""
    tag: str = ""
    icon: str | None = None
    icon_size: int = 14
    color: str | None = None
    detail: str = ""
    subtitle: str = ""
    duration: str = ""
    eye: bool = False
    on: bool = True
    active: bool = False
    disabled: bool = False
    selectable: bool = True
    multi_selectable: bool = False
    selected: bool = False
    has_children: bool = False
    expanded: bool = False
    add_tooltip: str = ""

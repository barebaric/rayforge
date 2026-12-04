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
    "step", "workflow", "part"). ``depth`` controls the indent,
    ``color`` renders a colored dot and ``icon`` a symbolic icon; at
    most one of the two is shown. ``detail`` is a dimmed summary and
    ``duration`` a right-aligned text column. ``subtitle`` is a dimmed
    second line beneath the label. ``eye`` shows a visibility toggle
    whose state is ``on``. ``active`` marks a setup as the document's
    active setup. ``selectable`` allows a row to be selected at all;
    ``multi_selectable`` additionally allows it to take part in a
    multi-row selection, which is true for items that exist on the
    canvas. ``section`` names the top-level section a section row
    controls, and ``add_tooltip`` labels its add button.

    ``parent_uid`` scopes a row whose ``uid`` is not unique. A part
    appears once under Parts and once under every step that targets it,
    and all of those rows carry the workpiece uid; the step a part row
    hangs off disambiguates them. Rows that are unique leave it
    ``None`` and are identified by ``uid`` alone.
    """

    #: The row kind, filled in from the row class's ``SPEC_KIND``.
    kind: str = ""
    uid: str = ""
    section: str | None = None
    parent_uid: str | None = None

    depth: int = 0
    label: str = ""
    icon: str | None = None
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

    @property
    def key(self) -> tuple[str, str, str | None]:
        """The row's identity across rebuilds.

        ``uid`` alone is not unique: a part appears under Parts and once
        per step that targets it. Pairing it with the row kind and the
        scope it hangs off gives every visible row a stable name that
        survives the model edit that produced the new spec.
        """
        return (self.kind, self.uid, self.parent_uid)

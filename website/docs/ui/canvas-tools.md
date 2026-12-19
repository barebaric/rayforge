---
description:
  "Canvas tools in Rayforge — select, move, resize, and transform workpieces. Master the design
  canvas for laser cutting and engraving projects."
---

# Canvas Tools

The canvas provides tools for manipulating designs and preparing your laser jobs.

## Selection Tool

Select, move, and transform objects on the canvas.

**Usage:**

- Click to select single object
- <kbd>ctrl</kbd> + click to select multiple objects
- Drag to create selection box
- Click and drag selected objects to move

**Modifier Keys During Drag:**

Holding modifier keys while dragging changes the behavior:

- <kbd>ctrl</kbd> while **moving**: Snaps the object to the 5mm grid, making it easy to align
  objects precisely
- <kbd>ctrl</kbd> while **rotating**: Snaps rotation to 5-degree increments for consistent angles
- <kbd>shift</kbd> while **scaling**: Constrains proportions (scales uniformly)
- <kbd>ctrl</kbd> while **scaling**: Scales from the center instead of the opposite edge

**Transform Handles:**

- **Corner handles**: Scale proportionally (hold <kbd>shift</kbd> to scale non-proportionally)
- **Edge handles**: Scale in one direction
- **Rotation handle**: Click once on a selected object to toggle rotation mode, then drag to rotate
  around the center point

**Keyboard Shortcuts:**

- <kbd>arrow-keys</kbd>: Move selected objects by 1 unit
- <kbd>shift+arrow-keys</kbd>: Move by 10 units
- <kbd>ctrl+d</kbd>: Duplicate selection

## Navigation

Navigate the canvas using your mouse and keyboard:

**Pan:**

- Middle-click and drag
- Hold <kbd>space</kbd> with any tool active and drag
- Two-finger drag on a trackpad

**Zoom:**

- <kbd>ctrl+"+"</kbd>: Zoom in
- <kbd>ctrl+"-"</kbd>: Zoom out
- <kbd>ctrl+0</kbd>: Reset zoom (fit to window)
- Mouse wheel: Zoom in/out at cursor position
- Pinch gesture on a trackpad

## Alignment Tools

Align and distribute multiple objects.

**Alignment Options:**

- Align left edges
- Align right edges
- Align top edges
- Align bottom edges
- Align horizontal centers
- Align vertical centers

**Distribution Options:**

- Distribute horizontally
- Distribute vertically
- Equal spacing

**Usage:**

1. Select multiple objects
2. Choose alignment/distribution option from toolbar or Edit menu
3. Objects align/distribute immediately

## Object Transformation

Transform objects numerically for precision.

**Accessible via Properties Panel:**

- **Position (X, Y)**: Exact coordinates
- **Size (W, H)**: Exact dimensions
- **Rotation**: Degrees from horizontal
- **Scale**: Percentage of original size

## Tips for Efficient Canvas Use

1. **Use keyboard shortcuts**: Much faster than toolbar clicks
2. **Master pan and zoom**: Essential for large or detailed designs
3. **Group related objects**: Easier to move and organize (<kbd>ctrl+g</kbd> to group)

A part's or group's dashed outline appears only while you hover over it on the canvas or over its
row in the Parts tree.

## Vector Editing

Double-click an imported workpiece on the canvas to enter vector editing mode. In this mode, you can
select and delete individual vector segments of the workpiece, and edit its nodes.

Click a segment to select it, or drag a frame around several. The nodes of the selected contour
appear as small squares, and the handles of selected curves as round dots:

- **Drag a node** to move it; the curve handles next to it move along. In a closed path the start
  and end node are one node.
- **Drag a handle** to change the shape of a curve.
- Click a node and press <kbd>Delete</kbd> to remove it; the segments on both sides join into one.
  With no node selected, <kbd>Delete</kbd> removes the selected segments.
- Point at a segment and press <kbd>I</kbd> to insert a node there.
- Press <kbd>C</kbd> to turn the selected segments into curves, or back into straight lines when
  they are all curves already.

Every change can be undone. Sketches are edited in the Sketcher instead.

To exit vector editing mode, click outside the workpiece or press <kbd>Escape</kbd>.

To close gaps, join open pieces, delete duplicate paths or break a workpiece apart, use the
[Path Clean-Up](../features/path-cleanup.md) tools.

---

**Next**: [3D View →](3d-preview)

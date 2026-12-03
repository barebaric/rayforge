---
description:
  "Organize a Rayforge document into parts, setups, and workflows. Control the run order, machine
  configuration, and the parts each step operates on."
---

# Workflows and Setups

![Document sidebar](/screenshots/main-standard.webp)

Rayforge organizes a document into three kinds of items:

- **Parts** are the geometry you import or draw. They are document-global and do not belong to a
  setup.
- **Setups** describe one physical machine configuration: the work coordinate system, the rotary
  attachment, the stock material, and the stock items it can process.
- **Workflows** are ordered lists of operation steps. Every workflow references one setup, and every
  step stores the parts it operates on.

The left sidebar lists all of them in one tree. The right panel shows the properties of whatever is
selected in that tree.

## Parts

The **Parts** section lists every workpiece and group in the document. Importing a file adds its
content here. A part's position is independent of its workflow and setup, so you can move it on the
canvas without touching the operation settings.

To run a step on a part, assign the part to the step. Every step keeps its own part list, so one
workflow can engrave one set of parts and cut another:

- Drag a part onto a workflow in the **Operations** section to add it to every step of that
  workflow.
- Drag a part onto a single step to add it only to that step.
- Right-click a part in the tree and choose **Remove from Step** to take it out of the step it is
  listed under, or **Delete** to remove the part from the document.

A step with no parts does not run. The canvas always shows all parts and stock of the document,
regardless of which workflow is selected.

## Setups

A setup is a physical configuration of the machine. Each setup stores:

- **Coordinate System (WCS)** — the work coordinate system origin used by its workflows. When a
  workflow runs, the machine switches to this WCS. Leave it on the default to follow the WCS
  selected in the toolbar.
- **Rotary Attachment** — whether the setup uses a rotary module, which module, and the object
  diameter. This is how you mix flat and cylindrical work in one project.
- **Stock Material** — the material assigned to the setup's stock.
- **Stock** — the stock items this setup can process. The setup references stock items that live in
  the document.

The check button on a setup row makes it the **active setup**. The canvas, framing and the 3D view
follow the active setup's mode and WCS. A setup that is used by a workflow cannot be deleted; delete
or reassign that workflow first.

Setups do not affect the run order. They only choose which machine configuration a workflow uses.

## Workflows

A workflow is an ordered list of steps that runs from top to bottom. It carries:

- **Name and color** — the color identifies its toolpaths on the canvas and in the tree.
- **Setup** — the machine configuration the workflow runs with.
- **Enabled** — whether the workflow is part of the generated job. A disabled workflow is struck
  through in the tree, hidden from the canvas and simulation, and its G-code is discarded.
- **Visibility** — whether its toolpaths are drawn on the canvas. A hidden workflow still runs.
- **Steps** — the operations, in execution order.
- **Post Processing** — transformers applied to the workflow's merged toolpath in machine
  coordinates.

The **Operations** section lists the workflows in global run order. Drag a workflow to move it in
that order, and use the context menu to rename it, open its settings, enable or disable it, or
delete it. The **+** button in the section header adds a workflow with the next palette color; the
color swatch next to it lets you pick a custom color first.

### Workflow Structures

Every workflow has one of four structures. New workflows are stepwise; change the structure in
**Workflow Settings** and confirm the conversion. The tree shows the structure directly.

- **Stepwise** — steps are listed in order, and each step targets its own ordered list of groups or
  parts. This is the general step-oriented structure.
- **Partwise** — targets (groups or parts) are listed in order, and each target owns its own ordered
  list of steps. Every listed step runs for every part in that target.
- **Simple Stepwise** — all targets share one step list. Every part runs through each step before
  the next step starts.
- **Simple Partwise** — all targets share one step list. Each part runs through all steps before the
  next part starts.

In the simple structures a step is not bound to one part: dropping a part on a step adds it to the
workflow's shared part list instead, because every step runs for every part.

A group target means all of its children; they are not listed separately. A step target can also be
a group. Conversion can clone steps and broaden assignments, so review the conversion preview and
the tree afterwards. The current structure is shown as a tag on the workflow row.

### Workflow Settings

Select a workflow and open **Workflow Settings…** from its context menu, or click the settings
button in the Item Properties panel. The dialog has two tabs:

- **Workflow** — name, setup, color, enabled state, structure, and the step list. Add, reorder,
  rename and delete steps here, or open a step's own settings.
- **Post Processing** — the transformers applied to this workflow's merged toolpath.

![Workflow Settings](/screenshots/workflow-settings.webp)

Each step's settings dialog holds the operation type, laser power, speed, air assist, beam width,
and step-level post-processing. Slider values are editable: click a value next to a slider and type
the exact number.

## Import Mapping

When importing a vector file with named layers, the import dialog offers three ways to map the
source layers to the document:

- **Map to Existing** — match the source layers to existing workflows by position. The first source
  layer goes to the first workflow, the second to the second, and so on.
- **New Workflows** — create a workflow for every source layer.
- **Flatten** — import everything into one workflow.

With **Map to Existing** and **New Workflows**, the dialog lists the source layers with a switch for
each one. All parts of one source layer stay in the same workflow. Reusing a workflow keeps its
existing color.

Enable **Group Imported Layers** in the dialog to keep those per-layer workflows and still wrap
every imported part in one group. The group can be moved, scaled, aligned and flipped as a unit, and
ungrouping it leaves each part on its workflow.

## Run Order and Hooks

Workflows run in the order shown in the **Operations** section. A **Layer Start** hook runs before
the first workflow of a contiguous run that shares one setup, and **Layer End** runs after the last
workflow of that run. **Workflow Start** and **Workflow End** run around every workflow. See
[Macros & Hooks](../machine/hooks-macros.md) for the triggers and their variables.

## Migrating Older Projects

Documents saved by an older Rayforge version are converted when you open them. Each old layer
becomes a setup, its workflows move to the document level, and each step keeps the parts of the
layer it came from. The old active layer becomes the active setup. The converted document is saved
in the current schema; a document written by a newer Rayforge version opens with a warning instead
of failing silently.

## Related Pages

- [Main Window](../ui/main-window.md) - The sidebar and the properties panel
- [Operations](./operations/contour.md) - Operation types for workflow steps
- [Macros & Hooks](../machine/hooks-macros.md) - Workflow and layer triggers
- [Rotary](../machine/rotary.md) - Per-setup rotary mode
- [Coordinate Systems](../general-info/coordinate-systems.md) - Per-setup WCS
- [3D Preview](../ui/3d-preview.md) - Visualize the job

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

A workflow's structure decides in which order the machine does its work. **Run order** in Workflow
Settings chooses among four:

- **By Step** — every step runs for the parts it names, before the next step starts. This is the
  default, and it keeps working the way it always has.
- **By Part** — each part is finished before the next part starts, running the steps that name it.
- **By Step, shared parts** — one list of parts for the whole workflow, and every step runs for all
  of them before the next step starts.
- **By Part, shared parts** — one list of parts for the whole workflow, and every part runs through
  all steps before the next part starts.

The two shared structures keep a single list of parts at the workflow, so editing a step's parts
edits the list for every step. The other two let every step name its own parts, so one step can
cover three parts and the next a single one. Choose the structure that matches what you are making:
parts of one drawing that share operations suit a shared list, while parts that each have their own
operations suit per-part targets.

Converting a workflow to another structure keeps its steps, parts, color, setup and identity. The
dialog warns you when the conversion changes what a step runs for, and the conversion is undone in
one step.

### Workflow Settings

Select a workflow and open **Workflow Settings…** from its context menu, or click the settings
button in the Item Properties panel. The dialog has two tabs:

- **Workflow** — name, setup, color, enabled state, and the step list. Add, reorder, rename and
  delete steps here, or open a step's own settings.
- **Post Processing** — the transformers applied to this workflow's merged toolpath.

![Workflow Settings](/screenshots/workflow-settings.webp)

Each step's settings dialog holds the operation type, laser power, speed, air assist, beam width,
and step-level post-processing. Slider values are editable: click a value next to a slider and type
the exact number.

## Import Mapping

When importing a vector file with named layers, the import dialog offers four ways to turn the
source layers into workflows:

- **One workflow** — build a single workflow whose steps are the source layers, one step per layer,
  engraving layers first. This is the default.
- **Match existing workflows** — match the source layers to existing workflows by position. The
  first source layer goes to the first workflow, the second to the second, and so on.
- **One workflow per layer** — create a workflow for every source layer.
- **Flatten** — import everything into one workflow with one part.

With **One workflow**, a **Run order** choice appears next to it: **Layer by layer** runs one layer
across the drawing before the next, and **Part by part** finishes each part through all of its
layers first. Part by part suits a file that groups the layers of each part together, because the
machine then completes a part instead of cutting every part of a layer loose before engraving any of
them.

The other choices list the source layers with a switch for each one. All parts of one source layer
stay in the same workflow. Reusing a workflow keeps its existing color.

Enable **Group Imported Layers** in the dialog to wrap every imported part in one group. The group
can be moved, scaled, aligned and flipped as a unit, and ungrouping it leaves each part on its
workflow. This is separate from the groups a file itself carries, which are kept as nested groups
and matched again when the file is reloaded.

## Changing a Workflow's Structure

**Run order** in Workflow Settings changes how an existing workflow runs its work. Converting asks
first when the conversion changes what a step runs for, and one undo brings the old structure back.
See [Workflows and Setups](#workflows) for the four structures.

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

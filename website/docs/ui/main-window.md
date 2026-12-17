---
description:
  "Explore the Rayforge main window — canvas, toolbar, panels, and controls for designing,
  simulating, and sending jobs to your laser cutter."
---

# Main Window

The Rayforge main window is your primary workspace for creating and managing laser jobs.

## Window Layout

![Main Window](/screenshots/main-standard.webp)

### 1. Menu Bar

Access all Rayforge functions through organized menus:

- **File**: Open, save, import, export, and recent files
- **Edit**: Undo, redo, copy, paste, preferences
- **View**: Zoom, grid, rulers, panels, and view modes
- **Object**: Add, edit, and manage operations
- **Machine**: Select and manage machines; connect, jog, home, start/stop jobs
- **Help**: About, Donate, Save Debug Log

**Help → About** (also <kbd>F1</kbd>) shows the app version, the license, and links to the project.
Its **Session Log Folder** row opens the folder that holds the log files of earlier sessions in your
file browser, which is handy when a maintainer asks for a log from a previous run.

![About dialog](/screenshots/about-dialog.webp)

### 2. Toolbar

Quick access to frequently used controls:

- **Machine dropdown**: Select your machine, view connection status, and see ETA during jobs
- **WCS dropdown**: Select the active Work Coordinate System (G53-G59)
- **Simulation toggle**: Enable/disable job simulation mode
- **Focus laser**: Toggle laser focusing mode
- **Job controls**: Home, Frame, Send, Hold, and Cancel buttons

The machine dropdown shows your machine's connection status and current state (e.g. Idle, Run)
directly in the toolbar. During job execution, it also displays an estimated time remaining.

The WCS dropdown allows you to quickly switch between coordinate systems. See
[Work Coordinate Systems](../general-info/coordinate-systems.md) for more information.

Visibility toggles live in overlay buttons on the canvas itself, so they are always close at hand
while you work. On the 2D canvas these toggle the workpiece base images, holding tabs, the camera
feed (when a camera is enabled), travel moves, and no-go zones. The [3D View](3d-preview) has its
own set of toggles for the workpiece image, machine model, grid, ops underlay, stock, travel moves,
and no-go zones. The no-go zone toggle only appears when your machine has at least one no-go zone
configured.

### 3. Canvas

The main workspace where you:

- Import and arrange designs
- Preview toolpaths
- Position objects relative to machine origin
- Test frame boundaries

**Canvas Controls:**

- **Pan**: Middle-click drag or <kbd>space</kbd> + drag
- **Zoom**: Mouse wheel or <kbd>ctrl+"+"</kbd> / <kbd>ctrl+"-"</kbd>
- **Reset View**: <kbd>ctrl+0</kbd> or View → Reset Zoom

### 4. Document Sidebar

The left sidebar shows one tree for the whole document, with four top-level sections:

- **Stock**: every stock item in the document.
- **Parts**: every part and group in the document. Parts are global and do not belong to a setup.
- **Setups**: machine configurations. Each setup stores its WCS, rotary settings, and the stock it
  can process. Workflows reference one setup; setups do not affect the run order. The check button
  on a setup row makes it the active setup; the canvas and framing follow its mode and WCS.
- **Operations**: every workflow in global run order, with its steps and the parts each step
  operates on.

Each section header shows the number of items it contains and a **+** button that adds that kind of
item directly: stock, imported parts, a setup, or a workflow. Double-click a stock item to edit its
properties, adding a setup opens its settings dialog, and adding a workflow opens its settings
dialog as well. A setup that is used by a workflow cannot be deleted; delete that workflow first.
Empty sections show a short hint instead of child rows. Click a section header to fold or unfold it.
Workflows and their steps start unfolded, so the targets each step operates on are visible right
away; click a workflow or step header to fold or unfold it. Drag a part onto a workflow to add it to
every step in that workflow, or onto a step to add it only there. Dragging a part that already
belongs to a step moves it: dropped on a part of another step it takes that part's position, and
dropped on the step header it is appended. Drop a part on another part in the same list to reorder
the two, or on a group to move it into that group. A line marks where the drop lands, and its indent
shows which list it joins. Groups and workflows can be dragged to reorder them. Right-click a part
to remove it from its step or delete it from the document. Click a part to select it,
<kbd>shift</kbd>-click another row to extend the selection over the rows in between, and
<kbd>ctrl</kbd>-click a row to add or remove it. A <kbd>ctrl</kbd>+<kbd>shift</kbd>-click adds the
range to the current selection. The selection is mirrored on the canvas and in the properties panel,
so several parts can be moved, aligned, distributed, or grouped together. Press <kbd>space</kbd>
while the sidebar has focus to hide or show the selected items. Hiding a part or group removes only
its image from the canvas; the toolpaths of the steps that target it stay visible. Each step stores
its own target list, so a step with no targets runs for no parts. The canvas shows all document
parts and stock.

A step's target may be a group instead of a single part. Dropping a group on a step or a workflow
assigns the group as one target rather than flattening it into its parts, so reorganizing the group
later keeps the assignment intact. The group is listed under the step as a single row with the
number of parts it covers; its parts are not listed there separately, because the assignment is the
group, and removing the row removes the whole group from that step. A target may also be scoped to
one source layer; the row then shows which layer of the group the step runs, such as **block1** with
**Inside**, so a block can be one target for several operations. A part counts as covered when it is
either named by a step or inside a group a step targets, which is what the canvas and the 3D preview
use to decide which workflow colours a part.

Workflows and steps are both coloured, and the colour is drawn as a bar along the row's right edge.
New steps are coloured and new workflows are not: steps carry the colour, so two operations in one
workflow can be told apart without any setup. A step's colour takes precedence for its toolpath;
without one it uses its workflow's colour, and without either the active head's laser colour is
used. Set or clear a colour with the swatch and its clear button in the settings dialog of either a
step or a workflow. While nothing is set, the swatch shows the laser colour, which is what the
toolpath will actually be drawn in. The **Operation Colors** preference decides where colours come
from at all: with laser colours selected, step and workflow colours are both ignored.

### 5. Item Properties Panel

The panel on the right side of the canvas shows the properties of the item selected in the sidebar.
When you select a workflow in the **Operations** section, the panel lists the workflow's steps. Each
step displays its name, a summary (e.g. power and speed), and an **enabled** switch, plus buttons
for settings and deletion. Use the **+** button in the panel title to add a step. Steps can be
reordered by drag-and-drop and run from top to bottom. The workflow settings button opens a tabbed
dialog for the workflow's name, color, setup, enabled state, steps, and workflow post-processing.

#### Hiding versus disabling

The eye button and the enabled switch answer different questions:

- **Eye button (visibility)** hides an item from the canvas and the 3D preview. For a part or group,
  it hides only the part image: the toolpaths of the steps that target it stay on the canvas, so an
  operation can be inspected without the image underneath. The eye button in the canvas overlay
  hides or shows every part image at once and leaves the individual eyes alone. A hidden workflow,
  part, step, or stock item is still processed, and its toolpath still appears in the G-code viewer.
  Use it to inspect one operation at a time without changing what the machine will do.
- **Enabled switch** decides whether an item produces output at all. A disabled step is treated as
  if it were not there: its toolpath leaves the job and the G-code, and it stops being drawn because
  there is nothing left to draw. A disabled workflow is skipped entirely. Right-click a step for the
  same control as **Disable Step**.

A hidden step keeps running; a disabled step does not. Both remove the toolpath from the canvas, so
the sidebar dims a disabled step's name to keep the two states distinguishable.

Stock follows the same rule. Right-click a stock item for **Disable Stock**: a hidden stock item is
still modelled in the job and still bounds the area a cropping step clips to, while a disabled one
is left out of both. Hiding stock is the way to look at the parts without the stock rectangle in the
way.

![Workflow Settings](/screenshots/workflow-settings.webp)

Clicking the settings button on a step opens a dialog where you configure the operation type, laser
power, cut speed, air assist, beam width, and post-processing options. Slider values are editable —
click on a value next to a slider and type the exact number you want.

Selecting a part, stock item, or group shows its own properties instead, such as its name and
position. The panel can be moved out of the way when not needed.

### 6. Bottom Panel

The Bottom Panel provides dockable tabs that can be rearranged by dragging and split into multiple
columns. The available tabs include:

- **Assets**: Lists stock items and sketches in your document.
- **Console**: Interactive terminal for sending G-code and monitoring machine communication.
- **G-code Viewer**: Displays the generated G-code with syntax highlighting.
- **Controls**: Jog controls for manual positioning and WCS management.
- **Laser**: Focus and power controls for the active laser head.

The estimated job time is shown as an overlay in the bottom-right corner of the canvas.

See [Bottom Panel](bottom-panel) for detailed information.

## Window Management

### Panels

Show/hide panels as needed:

- **Bottom Panel**: View → Bottom Panel (<kbd>ctrl+l</kbd>)

### Full Screen Mode

Focus on your work with full screen:

- Enter: <kbd>f11</kbd> or View → Full Screen
- Exit: <kbd>f11</kbd> or <kbd>esc</kbd>

## Customization

Customize the interface in **Edit → Settings**:

- **Theme**: Light, dark, or system
- **Units**: Millimeters or inches
- **Grid**: Show/hide and configure grid spacing
- **Rulers**: Show/hide rulers on canvas

---

**Related Pages:**

- [Work Coordinate Systems](../general-info/coordinate-systems.md) - WCS
- [Canvas Tools](canvas-tools) - Tools for manipulating designs
- [Bottom Panel](bottom-panel) - Manual machine control, status, and logs
- [3D View](3d-preview) - Visualize toolpaths in 3D

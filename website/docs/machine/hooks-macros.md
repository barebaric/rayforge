---
description:
  "Custom hooks and macros in Rayforge — automate repetitive tasks with pre/post job G-code snippets
  and custom button actions."
---

# Macros & Hooks

Rayforge provides two powerful automation features for customizing your workflow: **Macros** and
**Hooks**. Both allow you to inject custom G-code into your jobs, but they serve different purposes.

![Hooks & Macros Settings](/screenshots/machine-settings-hooks-macros.webp)

---

## Overview

| Feature    | Purpose                    | Trigger              | Use Case                                       |
| ---------- | -------------------------- | -------------------- | ---------------------------------------------- |
| **Macros** | Reusable G-code snippets   | Manual execution     | Quick commands, test patterns, custom routines |
| **Hooks**  | Automatic G-code injection | Job lifecycle events | Startup sequences, workflow changes, cleanup   |

---

## Macros

Macros are **named, reusable G-code scripts** that you can execute manually at any time.

### What Are Macros For?

Common macro use cases:

- **Homing the machine** - Send `$H` quickly
- **Setting work offsets** - Store and recall G54/G55 positions
- **Air assist control** - Toggle air assist on/off
- **Focus testing** - Run a quick focus test pattern
- **Custom tool changes** - For multi-laser setups
- **Emergency routines** - Quick shutdown or alarm clear
- **Material probing** - Auto-focus or height measurement

### Creating a Macro

1. **Open Machine Settings:**
   - Navigate to **Settings → Machine → Macros**

2. **Add a new macro:**
   - Click the **"+"** button
   - Enter a descriptive name (e.g., "Home Machine", "Enable Air Assist")

3. **Write your G-code:**
   - Each line is a separate G-code command
   - Comments start with `;` or `(`
   - Variables can be used (see Variable Substitution below)
   - Use the toolbar above the editor to insert a variable placeholder or an `@include(...)`
     reference to another macro

![Macro editor](/screenshots/machine-settings-hooks-macros-editor.webp)

The variable placeholder popover lists all variables available at the current context:

![Variable placeholders](/screenshots/machine-settings-hooks-macros-editor-variables.webp)

4. **Save the macro**

5. **Execute the macro:**
   - From the macros list, click the macro
   - Or assign a keyboard shortcut (if supported)

### Example Macros

#### Simple: Home the Machine

**Name:** Home Machine **Code:**

```gcode
$H
; Waits for homing to complete
```

**Use:** Quickly home the machine before starting work.

---

#### Medium: Set Work Offset

**Name:** Set G54 to Current Position **Code:**

```gcode
G10 L20 P1 X0 Y0
; Sets G54 work coordinate system origin to current position
```

**Use:** Mark the current laser position as the job origin.

---

#### Advanced: Focus Test Grid

**Name:** 9-Point Focus Test **Code:**

```gcode
; 9-point grid for finding optimal focus
G21  ; Millimeters
G90  ; Absolute positioning
G0 X10 Y10
M3 S1000
G4 P0.1
M5
G0 X20 Y10
M3 S1000
G4 P0.1
M5
; ... (repeat for remaining points)
```

**Use:** Quickly test focus at different positions on the bed.

---

## Hooks

Hooks are **automatic G-code injections** triggered by specific events during job execution.

### Hook Triggers

Rayforge supports these hook triggers:

| Trigger             | When It Runs                             | Common Uses                      |
| ------------------- | ---------------------------------------- | -------------------------------- |
| **Layer Start**     | Before the first workflow of a setup run | Tool change, WCS check, comments |
| **Layer End**       | After the last workflow of a setup run   | Progress notification, pause     |
| **Workflow Start**  | Before processing each workflow          | Power adjust, comments           |
| **Workflow End**    | After processing each workflow           | Progress notification, pause     |
| **Workpiece Start** | Before processing each workpiece         | Part numbering, alignment marks  |
| **Workpiece End**   | After processing each workpiece          | Cooldown, inspection pause       |

A **layer** is a contiguous run of workflows that share one setup (stock, workpiece placement, WCS,
rotary). Layer hooks run once around that run; workflow hooks run for every workflow. See
[Workflows and Setups](../features/multi-layer.md) for how setups group workflows.

<!-- prettier-ignore-start -->
:::note[Job-Level G-code]
Job start and end G-code is configured through the dialect's preamble and
postscript settings, not hooks. See [G-code Settings](gcode) for details.
:::
<!-- prettier-ignore-end -->

### Creating a Hook

1. **Open Machine Settings:**
   - Navigate to **Settings → Machine → Hooks**

2. **Select a trigger:**
   - Choose the event when this hook should run

3. **Write your G-code:**
   - Hook code is injected at the trigger point
   - Use variables for dynamic values (see below)

4. **Enable/disable:**
   - Toggle hooks on/off without deleting them

### Example Hooks

#### Layer Start: Add Comment

**Trigger:** Layer Start **Code:**

```gcode
; Starting setup run: {layer.name}
```

**Purpose:** Makes G-code more readable for debugging.

---

#### Workflow Start: Add Comment

**Trigger:** Workflow Start **Code:**

```gcode
; Setup {layer.name}: workflow {workflow.name}
```

**Purpose:** Separates the workflows of one setup run in the G-code.

---

#### Workpiece Start: Part Numbering

**Trigger:** Workpiece Start **Code:**

```gcode
; Part: {workpiece.name}
; Counter: {workpiece.counter}
```

**Purpose:** Track progress and numbered parts in multi-part jobs.

---

### Hook Execution Order

For a job with two setup runs (layers); the first contains two workflows, the second contains one:

```
  [Layer Start Hook] (Layer 1)
    [Workflow Start Hook] (Cutting)
      [Workpiece Start Hook] (Workpiece 1)
        ... workpiece 1 G-code ...
      [Workpiece End Hook] (Workpiece 1)
      [Workpiece Start Hook] (Workpiece 2)
        ... workpiece 2 G-code ...
      [Workpiece End Hook] (Workpiece 2)
    [Workflow End Hook] (Cutting)
    [Workflow Start Hook] (Engraving)
      [Workpiece Start Hook] (Workpiece 1)
        ... workpiece 1 G-code ...
      [Workpiece End Hook] (Workpiece 1)
    [Workflow End Hook] (Engraving)
  [Layer End Hook] (Layer 1)
  [Layer Start Hook] (Layer 2)
    [Workflow Start Hook] (Cutting)
      [Workpiece Start Hook] (Workpiece 3)
        ... workpiece 3 G-code ...
      [Workpiece End Hook] (Workpiece 3)
    [Workflow End Hook] (Cutting)
  [Layer End Hook] (Layer 2)
```

---

## Variable Substitution

Both macros and hooks support **variable substitution** to inject dynamic values.

### Available Variables

Variables use `{name}` syntax with dotted paths and are replaced during G-code generation. Names
that Rayforge does not know are left in the output unchanged, so a typo is visible in the generated
G-code.

**Job-level variables:**

| Variable           | Description                    | Example Value |
| ------------------ | ------------------------------ | ------------- |
| `{doc.name}`       | Name of the current document   | "test-job"    |
| `{counter}`        | Job counter value for this job | 7             |
| `{job.counter}`    | Alias for `{counter}`          | 7             |
| `{job.extents[0]}` | Minimum X of the whole job     | -50.0         |
| `{job.extents[1]}` | Minimum Y of the whole job     | -30.0         |
| `{job.extents[2]}` | Maximum X of the whole job     | 50.0          |
| `{job.extents[3]}` | Maximum Y of the whole job     | 30.0          |

**Setup and workflow variables:**

| Variable          | Description                                    | Example Value  |
| ----------------- | ---------------------------------------------- | -------------- |
| `{layer.name}`    | Name of the setup whose run is being processed | "Rotary setup" |
| `{workflow.name}` | Name of the current workflow                   | "Cutting"      |
| `{wcs_offset[0]}` | X offset of the workflow's effective WCS       | 10.0           |
| `{wcs_offset[1]}` | Y offset of the workflow's effective WCS       | 0.0            |
| `{wcs_offset[2]}` | Z offset of the workflow's effective WCS       | 0.0            |

**Workpiece-level variables:**

| Variable              | Description                          | Example Value |
| --------------------- | ------------------------------------ | ------------- |
| `{workpiece.name}`    | Name of the workpiece                | "Circle 1"    |
| `{workpiece.counter}` | Job counter value for this workpiece | 7             |
| `{workpiece.pos[0]}`  | X position of the workpiece          | 10.0          |
| `{workpiece.pos[1]}`  | Y position of the workpiece          | 20.0          |
| `{workpiece.size[0]}` | Width of the workpiece               | 40.0          |
| `{workpiece.size[1]}` | Height of the workpiece              | 25.0          |

The job counter also accepts a Python format spec, for example `{counter:04d}` for `0007`. See
[Job Counter](../features/job-counter.md) for the counter settings and how copies are numbered.

**Machine variables:**

| Variable                    | Description                   | Example Value |
| --------------------------- | ----------------------------- | ------------- |
| `{machine.name}`            | Name of the machine profile   | "My K40"      |
| `{machine.active_wcs}`      | Active work coordinate system | "G54"         |
| `{machine.axis_extents[0]}` | Work area width (mm)          | 300           |
| `{machine.axis_extents[1]}` | Work area height (mm)         | 200           |

### Example: Progress Notification

**Hook:** Workflow Start **Code:**

```gcode
; ========================================
; Setup {layer.name}: {workflow.name}
; Job: {doc.name}
; ========================================
```

**Result in G-code:**

```gcode
; ========================================
; Setup Cut setup: Cutting
; Job: test-project
; ========================================
```

---

## Advanced Use Cases

### Multi-Tool Setup

For machines with multiple lasers or tools:

**Hook:** Workpiece Start **Code:**

```gcode
; Select tool for workpiece {workpiece.name}
T{tool_number}  ; Tool change command (if supported)
G4 P1           ; Wait for tool change
```

### Conditional Pauses

Add optional pauses for inspection:

**Hook:** Layer End **Code:**

```gcode
; M0  ; Uncomment to pause after each layer for inspection
```

### Air Assist at Workflow Boundaries

Workflow Start and Workflow End run for every workflow, while Layer Start and Layer End run once
around a setup run. Use Workflow Start and Workflow End when air assist should follow each workflow,
for example:

**Hook:** Workflow Start **Code:**

```gcode
M8  ; Air assist ON for this workflow
```

**Hook:** Workflow End **Code:**

```gcode
M9  ; Air assist OFF after this workflow
```

<!-- prettier-ignore-start -->
:::note[One Code Block per Trigger]
A hook trigger has one code block per machine profile, so the same Workflow Start code runs for
every workflow. Use your firmware's conditional G-code, or a separate machine profile, when the
code must differ between workflows.
:::
<!-- prettier-ignore-end -->

---

## Safety Considerations

<!-- prettier-ignore-start -->
:::danger[Test Before Production]
Always test macros and hooks in **simulation mode** or with the
laser **disabled** before running on real jobs. Incorrectly configured G-code can:

- Crash the machine into limits
- Fire the laser unexpectedly
- Damage materials or equipment
:::
<!-- prettier-ignore-end -->

**Safety checklist:**

- [ ] Macros include feedrate limits (`F` parameter)
- [ ] Macros check position bounds
- [ ] Tested in simulation or with laser disabled

---

## Related Pages

- [Device Settings](device) - GRBL command reference
- [G-code Dialects](../reference/gcode-dialects.md) - G-code compatibility
- [General Settings](general) - Machine configuration
- [Workflows and Setups](../features/multi-layer.md) - Using hooks with workflows

---
description:
  "Contour cutting traces vector outlines to cut shapes from material. Configure laser power, speed,
  passes, and kerf compensation for clean cuts."
---

# Contour Cutting

Contour cutting traces the outline of vector shapes to cut them free from material. It's the most
common laser operation for creating parts, signs, and decorative pieces.

## Overview

Contour operations:

- Follow vector paths (lines, curves, shapes)
- Cut along the perimeter of objects
- Support single or multiple passes for thick materials
- Can use inside, outside, or on-line cutting paths
- Work with any closed or open vector shape

## When to Use Contour

Use contour cutting for:

- Cutting parts free from stock material
- Creating outlines and borders
- Cutting shapes from wood, acrylic, cardboard
- Perforating or scoring (with reduced power)
- Creating stencils and templates

**Don't use contour for:**

- Filling areas (use [Engrave](engrave) instead)
- Bitmap images (convert to vectors first)

## Creating a Contour Operation

### Step 1: Select Objects

1. Import or draw vector shapes on the canvas
2. Select the objects you want to cut
3. Ensure shapes are closed paths for complete cuts

### Step 2: Add Contour Operation

- **Menu:** Operations Add Contour
- **Shortcut:** <kbd>ctrl+shift+c</kbd>
- **Right-click:** Context menu Add Operation Contour

### Step 3: Configure Settings

![Contour step settings](/screenshots/step-settings-contour-general.webp)

## Key Settings

The step settings dialog has four tabs: **Step Settings**, **Laser**, **Post Processing**, and
**Workpieces**. Settings are described in tab order below.

### Contour Settings

![Contour step settings](/screenshots/step-settings-contour-general.webp)

The **Contour Settings** group on the _Step Settings_ tab controls how the outline is traced.

#### Cut Side & Path Offset

Controls where the laser cuts relative to the vector path:

| Offset         | Description               | Use For                        |
| -------------- | ------------------------- | ------------------------------ |
| **Centerline** | Cuts directly on the path | Centerline cuts, scoring       |
| **Inside**     | Cuts inside the shape     | Parts that must fit exact size |
| **Outside**    | Cuts outside the shape    | Holes that parts fit into      |

**Offset Distance:**

- **Offset X** and **Offset Y**: how far inside/outside to offset on each axis (mm)
- Both default to half the laser head's spot size on that axis
- Typically set to half your kerf width
- Kerf = width of material removed by laser
- Example: 0.15mm offset for 0.3mm kerf
- Set them independently when the beam spot is not circular

#### Cut Order

Controls the order in which nested paths are processed:

**Inside-Outside:**

- Cuts inside features first, then works outward
- Keeps outer parts of the material intact longest

**Outside-Inside:**

- Cuts the outer perimeter first, then moves inward
- Keeps the workpiece secured to the stock longest

**Recommended:** Inside-Outside (default)

#### Operates on

Choose which contour classes this step traces. The options combine:

- **Outer contours**: outer closed paths, such as part outlines
- **Inner contours**: nested closed paths, such as holes and cutouts
- **Open paths**: paths that are not closed

All three are enabled by default. Disable a class to skip it. For example, use two Contour steps on
the same part: one with only **Outer contours**, another with only **Inner contours**, and place
them in different workflows to control the cut order.

#### Overcut

Extends closed cutting paths past their start point so the laser beam overlaps with the beginning of
the cut:

**Overcut:**

- Distance in machine units to extend the cut beyond the start/end junction
- Set to **0** to disable (default)
- Typical values: 1–5 for most materials
- Maximum: 100

**Why use overcut:**

At the start and end of a closed contour, the laser may not fully penetrate due to acceleration and
deceleration. Overcut ensures the beam overlaps at the junction, creating a clean, fully severed
cut. This is especially useful for:

- Thick materials where full penetration is marginal
- High-speed cutting where acceleration effects are more pronounced
- Parts that must fall free without post-processing

Overcut applies to both outer contours and internal holes.

<!-- prettier-ignore-start -->
:::tip[Lead-In/Out vs Overcut]
[Lead-In/Out](../lead-in-out.md) adds zero-power approach and exit
moves before and after the cut path. Overcut extends the cut path itself past the junction. They can
be used together for optimal cut quality.
:::
<!-- prettier-ignore-end -->

#### Retracing with Custom Threshold

When working with bitmap images that have been converted to vectors, you can control which parts get
traced:

- **Rescan Content**: Enable custom brightness threshold for tracing
- **Tracing Threshold (0.0-1.0)**: Brightness cutoff value when rescanning is enabled
  - Lower values trace darker areas only
  - Higher values include lighter areas

This is useful when the default tracing doesn't capture the detail level you need.

### Laser settings

![Laser settings](/screenshots/step-settings-contour-laser.webp)

Power, speed, and laser head selection live on the **Laser** page of the step settings dialog.

#### Power & Speed

**Power (%):**

- Laser intensity from 0-100%
- Higher power for thicker materials
- Lower power for scoring or marking

**Speed (mm/min):**

- How fast the laser moves
- Slower = more energy = deeper cut
- Faster = less energy = lighter cut

#### Power Mode

The Power Mode setting controls how laser power is emitted during moves:

| Mode              | G-code | Behavior                               |
| ----------------- | ------ | -------------------------------------- |
| **Dynamic (M4)**  | `M4`   | Scales power with head speed (default) |
| **Constant (M3)** | `M3`   | Keeps power fixed regardless of speed  |

Dynamic power ramps power down whenever the head slows down, which protects the material at corners
— but on some machines it leaves corners and tight curves visibly under-burned. Switch to **Constant
(M3)** if corners and curves burn too lightly.

#### Kerf Compensation

Kerf is the width of material removed by the laser beam:

**Why it matters:**

- A circle cut "on line" will be slightly smaller than designed
- The laser removes ~0.2-0.4mm of material (depending on beam width)

**How to compensate:**

1. Measure your kerf on test cuts
2. Use path offset = kerf/2
3. For parts: offset **inside** by kerf/2
4. For holes: offset **outside** by kerf/2

See [Kerf](../kerf.md) for detailed guide.

## Post-Processing

![Contour post-processing settings](/screenshots/step-settings-contour-post.webp)

Contour operations support several post-processing options:

- **[Smooth Path](../smooth.md)** - Reduce jagged edges in cutting paths
- **[Perforation](../perforation.md)** - Cut dashed lines for folds, tear-off lines and stitch holes
- **[Holding Tabs](../holding-tabs.md)** - Keep cut pieces attached to stock material
- **[Crop to Stock](../crop-to-stock.md)** - Limit cuts to material boundary
- **[Path Optimization](../path-optimization.md)** - Reduce travel distance between cuts
- **[Multi-Pass](../multi-pass.md)** - Repeat cuts for thick materials
- **[Lead-In/Out](../lead-in-out.md)** - Add zero-power approach and exit moves for cleaner cut ends

### Multi-Pass Cutting

For materials thicker than a single pass can cut:

**Passes:**

- Number of times to repeat the cut
- Each pass cuts deeper

**Pass Depth (Z-step):**

- How much to lower Z-axis per pass (if supported)
- Requires Z-axis control on your machine
- Creates true 2.5D cutting
- Set to 0 for same-depth multiple passes

<!-- prettier-ignore-start -->
:::warning[Z-Axis Required]
:::
<!-- prettier-ignore-end -->

Pass depth only works if your machine has Z-axis control. For machines without Z-axis, use multiple
passes at the same depth.

## Tips & Best Practices

### Material Testing

**Always test first:**

1. Cut small test shapes on scrap
2. Start with conservative settings (lower power, slower speed)
3. Gradually increase power or decrease speed
4. Record successful settings

### Cutting Order

**Best practices:**

- Engrave before cutting (keeps material secured)
- Cut inside features before outside perimeter
- Use holding tabs for parts that might move
- Cut smallest parts first (less vibration)

## Troubleshooting

### Cuts not going through material

- **Increase:** Power setting
- **Decrease:** Speed setting
- **Add:** More passes
- **Check:** Focus is correct
- **Check:** Beam is clean (dirty lens)

### Excessive charring or burning

- **Decrease:** Power setting
- **Increase:** Speed setting
- **Use:** Air assist
- **Try:** Multiple faster passes instead of one slow
- **Check:** Material is appropriate for laser cutting

### Parts fall out during cutting

- **Add:** [Holding tabs](../holding-tabs.md)
- **Use:** Cutting order optimization
- **Cut:** Inside features before outside
- **Ensure:** Material is flat and secured

### Inconsistent cut depth

- **Check:** Material thickness is uniform
- **Check:** Material is flat (not warped)
- **Check:** Focus distance is consistent
- **Verify:** Laser power is stable

### Missed corners or curves

- **Decrease:** Speed (especially on corners)
- **Check:** Machine acceleration settings
- **Verify:** Belts are tight
- **Reduce:** Path complexity (simplify curves)

## Technical Details

### Coordinate System

Contour operations work in:

- **Units:** Millimeters (mm)
- **Origin:** Depends on machine and job setup
- **Coordinates:** X/Y plane (Z for multi-pass depth)

### Path Generation

Rayforge converts vector shapes to G-code:

1. Offset path (if inside/outside cutting)
2. Optimize path order (minimize travel)
3. Add holding tabs (if configured)
4. Generate G-code commands

### G-code Commands

Typical contour G-code:

```gcode
G0 X10 Y10          ; Rapid move to start
M3 S204             ; Laser on at 80% power
G1 X50 Y10 F500     ; Cut to point at 500 mm/min
G1 X50 Y50 F500     ; Cut to next point
G1 X10 Y50 F500     ; Continue cutting
G1 X10 Y10 F500     ; Complete the square
M5                  ; Laser off
```

## Related Topics

- **[Engrave](engrave)** - Filling areas with engraving patterns
- **[Holding Tabs](../holding-tabs.md)** - Keeping parts secured during cutting
- **[Kerf](../kerf.md)** - Improving cut accuracy
- **[Material Test Grid](material-test-grid)** - Finding optimal power/speed settings

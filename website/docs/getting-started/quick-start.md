---
description:
  "Run your first laser job with Rayforge. Learn to import a design, configure cutting and engraving
  operations, and send G-code to your machine."
---

# Quick Start Guide

Now that Rayforge is installed and your machine is configured, let's run your first laser job! This
guide will walk you through importing a design, configuring operations, and sending G-code to your
machine.

## Step 1: Import a Design

Rayforge supports various file formats including SVG, DXF, CorelDRAW (.cdr), PDF, Ruida (.rd), and
raster images (JPEG, PNG, BMP).

1. **Click** **File → Open** or press <kbd>ctrl+o</kbd>
2. Navigate to your design file and select it
3. The design will appear on the canvas

![Canvas with imported design](/screenshots/main-standard.webp)

<!-- prettier-ignore-start -->
:::tip[Don't have a design yet?]
You can create simple shapes using the sketcher or download free SVG
files from sites like [Flaticon](https://www.flaticon.com/) or [SVG Repo](https://www.svgrepo.com/).
:::
<!-- prettier-ignore-end -->

## Step 2: Position Your Design

Use the canvas tools to position and adjust your design:

- **Pan**: Middle-click and drag, or hold <kbd>space</kbd> and drag
- **Zoom**: Scroll wheel, or <kbd>ctrl+"+"</kbd> / <kbd>ctrl+"-"</kbd>
- **Move**: Click and drag your design
- **Rotate**: Select the design and use the rotation handles
- **Scale**: Select the design and drag the corner handles

## Step 3: Assign an Operation

Operations define how Rayforge will process your design. Common operations include:

- **Contour**: Cut along the outline of shapes
- **Raster Engrave**: Fill shapes with back-and-forth lines (for engraving)
- **Depth Engrave**: Create 3D depth effects from images

### Adding an Operation

1. Select your design on the canvas
2. Click **Operations → Add Operation** or press <kbd>ctrl+shift+a</kbd>
3. Choose the operation type (e.g., "Contour" for cutting)
4. Configure the operation settings:
   - **Power**: Laser power percentage (start low and test!)
   - **Speed**: Movement speed in mm/min
   - **Passes**: Number of times to repeat the operation (useful for cutting thick materials)

![Operation Settings](/screenshots/step-settings-contour-general.webp)

<!-- prettier-ignore-start -->
:::warning[Start with Low Power]
When working with new materials, always start with lower power
settings and run test cuts. Gradually increase power until you achieve the desired result. Use the
[Material Test Grid](../features/operations/material-test-grid.md) feature to systematically find
optimal settings.
:::
<!-- prettier-ignore-end -->

## Step 4: Preview

Before sending to your machine, preview the toolpath in 3D:

1. Click **View → 3D Preview** or press <kbd>F12</kbd>
2. The 3D preview window shows the complete toolpath
3. Use your mouse to rotate and zoom the preview
4. Verify that the path looks correct

![3D Preview](/screenshots/main-3d.webp)

<!-- prettier-ignore-start -->
:::tip[Catch Errors Early]
The 3D preview helps you spot issues like:

- Missing paths
- Incorrect ordering
- Operations applied to the wrong objects
- Paths that exceed your working area
:::
<!-- prettier-ignore-end -->

## Step 5: Send to Machine

<!-- prettier-ignore-start -->
:::danger[Safety First]
- Ensure the work area is clear
- Never leave the machine unattended during operation
- Have fire safety equipment nearby
- Wear appropriate eye protection
:::
<!-- prettier-ignore-end -->

### Preparing Your Material

1. Place your material on the laser bed
2. Focus the laser according to your machine's instructions
3. Position your design using one of the methods in the
   [Workpiece Positioning Guide](../features/workpiece-positioning.md)

### Starting the Job

1. **Position the laser**: Use the jog controls to move the laser to the starting position. Click
   **View → Control Panel** or press <kbd>ctrl+l</kbd>, then use the arrow buttons or keyboard
   arrows to move the laser.

2. **Frame the design**: Run the framing function to verify placement. Click **Machine → Frame** and
   the laser will trace the bounding box of your design at low power. Verify it fits within your
   material.

3. **Start the job**: Click **Machine → Start Job**
4. Monitor the progress in the status bar

### During the Job

The right section of the status bar shows the current progress and total execution time estimate.
Use the Pause and Stop buttons in the control panel to control the job. Note that <kbd>esc</kbd>
exits simulation mode but does not stop an active job.

## Step 6: Finishing Up

Once the job completes:

1. Wait for the exhaust fan to clear any fumes
2. Carefully remove your finished piece
3. Clean the laser bed if necessary

<!-- prettier-ignore-start -->
:::success[Congratulations!]
You've completed your first Rayforge job! Now you can explore more
advanced features.
:::
<!-- prettier-ignore-end -->

## Next Steps

Now that you've completed your first job, explore these features:

- **[Workpiece Positioning](../features/workpiece-positioning.md)**: Master all positioning methods
  (focus mode, framing, WCS, camera)
- **[Workflows and Setups](../features/multi-layer.md)**: Assign different operations and machine
  configurations to workflows
- **[Holding Tabs](../features/holding-tabs.md)**: Keep cut pieces in place during cutting
- **[Camera Integration](../machine/camera.md)**: Use a camera for precise alignment
- **[Hooks & Macros](../machine/hooks-macros.md)**: Automate repetitive tasks

## Tips for Success

1. **Save your work**: Use <kbd>ctrl+s</kbd> to save your project frequently
2. **Test cuts**: Always run a test cut on scrap material first
3. **Material database**: Keep notes on successful power/speed settings for different materials
4. **Maintenance**: Keep your laser lens clean and check belt tension regularly
5. **Air assist**: If your machine has air assist, use it to prevent charring and improve cut
   quality

---

**Need Help?** Check the [Troubleshooting](../troubleshooting/connection.md) section or visit the
[GitHub Issues](https://github.com/rayforge-org/rayforge/issues) page.

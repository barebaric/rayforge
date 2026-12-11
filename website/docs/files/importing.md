---
description:
  "Import SVG, DXF, CorelDRAW, PDF, LightBurn, Ruida, and raster image files into Rayforge.
  Supported formats and import options for laser cutting and engraving projects."
---

# Importing Files

Rayforge supports importing various file formats, both vector and raster. This page explains how to
import files and optimize them for best results.

## Supported File Formats

### Vector Formats

| Format          | Extension         | Import Method                               | Best For                        |
| --------------- | ----------------- | ------------------------------------------- | ------------------------------- |
| **SVG**         | `.svg`, `.svgz`   | Direct vectors or trace                     | Vector graphics, logos, designs |
| **DXF**         | `.dxf`            | Direct vectors                              | CAD drawings, technical designs |
| **CorelDRAW**   | `.cdr`            | Direct vectors                              | CorelDRAW drawings              |
| **PDF**         | `.pdf`            | Direct vectors or trace                     | Documents with vector content   |
| **LightBurn**   | `.lbrn`, `.lbrn2` | Direct vectors                              | LightBurn project files         |
| **Ruida**       | `.rd`             | Direct vectors                              | Ruida controller job files      |
| **Illustrator** | `.ai`             | Direct vectors or trace                     | Logos from Illustrator          |
| **EPS**         | `.eps`, `.ps`     | Direct vectors or trace (needs Ghostscript) | Logos, print artwork            |
| **HPGL**        | `.plt`, `.hpgl`   | Direct vectors                              | Plotter and vinyl cutter files  |
| **G-code**      | `.gcode`, `.nc`   | Direct vectors                              | CAM and laser G-code output     |

### Raster Formats

| Format   | Extension       | Import Method    | Best For                         |
| -------- | --------------- | ---------------- | -------------------------------- |
| **PNG**  | `.png`          | Trace to vectors | Photos, images with transparency |
| **JPEG** | `.jpg`, `.jpeg` | Trace to vectors | Photos, continuous-tone images   |
| **BMP**  | `.bmp`          | Trace to vectors | Simple graphics, screenshots     |
| **GIF**  | `.gif`          | Trace to vectors | Simple graphics, animations      |
| **TIFF** | `.tif`, `.tiff` | Trace to vectors | Scans, print artwork             |
| **WebP** | `.webp`         | Trace to vectors | Web images                       |

<!-- prettier-ignore-start -->
:::note[Raster Import]
All raster images are **traced** to create vector paths that can be used for laser operations. The
quality depends on the tracing configuration.
:::
<!-- prettier-ignore-end -->

---

## Importing Files

### The Import Dialog

Rayforge features a unified import dialog that provides live preview and configuration options for
all supported file types. The dialog allows you to:

- **Preview your import** before adding it to the document
- **Configure tracing settings** for raster images
- **Choose import method** for SVG files (direct vectors or trace)
- **Adjust parameters** like threshold, invert, and auto-threshold

![Import Dialog](/screenshots/import-dialog-svg.webp)

### Import Settings

**Import Mode** offers the ways a format can be read, and only appears when there is more than one:

- **Use Original Vectors** imports the geometry stored in the file.
- **Import Whole Image** brings the image in as one picture.
- **Trace Image** converts a bitmap into vectors, with the trace settings shown below it.

Formats with only one way to be read hide the choice and the group simply holds that way's settings.

### Layer Source

**Layer Source** decides what the import divides the file into, which in turn decides the workflows
and steps. It does not change the groups and parts: those are always the structure the file has.

Every format offers **Flat import**, which puts everything on one workflow. Formats that can express
more also offer the file's own layers, and some offer **Colors**, one unit per colour in the file.
Choosing **Flat import** hides the layer list, because there is nothing to select.

A file with a single layer still lists it. The last remaining layer cannot be switched off, so an
import always brings something in.

### Workflows

**Workflow** decides where the imported parts go. **New Workflow** is the default: the import builds
its own workflow with one step per source layer, so imported content stays separate from what is
already in the document. Each step is named after its operation and layer, such as **Contour
Inside**; a color source names it after the operation and color, such as **Contour #ff0000**.
Choosing an existing workflow instead adds every imported part to it.

**Run order** appears while **New Workflow** is chosen, because it describes the workflow the import
builds; an existing workflow already runs in its own order. It decides whether the layers run one
after another (**Step by Step**) or whether each part is finished through all of its layers before
the next part starts (**Part by Part**). Step by Step suits a file whose layers are stages of one
job, such as cutting and engraving the same drawing. Part by Part suits a file whose groups hold the
layers of each part: the machine then completes one part at a time instead of cutting every part of
a layer loose before engraving any of them.

When a file's groups hold the layers of a part, each layer step targets the group and is scoped to
that layer. The target row under the step shows which layer it runs, such as **block1 · Inside**, so
one block can be the target of several operations while each keeps to its own geometry.

The dialog looks the same for every format. What changes is what a format can express: a vector file
offers its layers, a bitmap offers the trace settings, and a format with no choice of its own hides
the settings group altogether.

![Import dialog for DXF](/screenshots/import-dialog-dxf.webp)

![Import dialog for a bitmap](/screenshots/import-dialog-png.webp)

Files that carry their own groups, such as DXF blocks and LightBurn files, are imported with that
structure: the document tree shows the groups nested the way the file has them, and a part is listed
under the group it belongs to. Moving or scaling a group moves everything inside it. Reloading the
file after an edit keeps the groups and matches each part to its counterpart in the new version.

### Method 1: File Menu

1. **File Import** (or Ctrl+I)
2. **Select your file** from the file picker
3. **Configure import settings** in the import dialog
4. **Preview** the result before importing
5. **Click Import** to add to canvas and document tree

### Method 2: Drag and Drop

1. **Drag file** from your file manager
2. **Drop onto** the Rayforge canvas
3. **Configure import settings** in the import dialog
4. **Preview** the result before importing
5. **Click Import** to add to canvas and document tree

Rayforge also registers its import formats with the operating system, so double-clicking a supported
file or choosing **Open With → Rayforge** opens it in the import dialog.

### Method 3: Command Line

```bash
# Open Rayforge with a file
rayforge myfile.svg

# Multiple files
rayforge file1.svg file2.dxf
```

### Auto-Resize on Import

When importing files that are larger than your machine's work area, Rayforge will automatically:

1. **Scale down** the imported content to fit within the machine boundaries
2. **Preserve aspect ratio** during scaling
3. **Center** the scaled content in the workspace
4. **Show a notification** with the option to undo the resize

The resize notification appears as a toast message:

- ⚠️ "Imported item was larger than the work area and has been scaled down to fit."
- Includes a **"Reset"** button to undo the auto-resize
- The toast remains visible until dismissed or the reset action is taken

This ensures your designs always fit within your machine's capabilities while giving you the
flexibility to restore the original size if needed.

### Keeping Imported Files in Sync

When you import a file, Rayforge keeps a link to it on disk. If the file changes later — for example
after editing and re-saving it in Inkscape or your CAD program — Rayforge offers to reload the
imported content, so your project does not keep outdated geometry.

![The Imported File Changed dialog](/screenshots/source-changed-dialog.webp)

Watching is controlled by the **Watch imported files** option in Settings → General. When it is on
(the default), Rayforge checks the linked files while the project is open — including right after
opening it — and shows a dialog for each file that changed on disk:

- **Reload** replaces the imported content with the new version. Position, size and the settings of
  the affected workpieces are kept, and the whole reload is a single undo step.
- **Ignore** keeps the current content. You will be asked again the next time the file changes.
- Enable **Always reload this file without asking** to reload that file automatically from now on.
  Files marked this way are reloaded without asking.

When several linked files changed at once, the dialog lists them and lets you choose which ones to
reload.

<!-- prettier-ignore-start -->
:::note[Reload Adjusts the Document]
Reloading brings the document back in line with the file: elements that were added to it appear in
the project, elements that are no longer in it are removed, and holding tabs that end up more than
1 mm away from the new outline are dropped. Elements you edited in Rayforge are left unchanged. A
notification summarizes what the reload changed.
:::
<!-- prettier-ignore-end -->

### Manual Reload and Relinking

You can also reload or relink manually at any time via **File → Reload from Disk** and **File →
Relink Source File…**, or through the context menu of the canvas selection, the sidebar, or the
asset browser. **Reload from Disk** re-reads the files behind the selected workpieces. When the
linked file cannot be found, Rayforge suggests relinking it instead.

**Relink Source File…** points an imported source at a different file. This is useful when a file
was moved or renamed, or when a project is opened on another computer and the linked file is
missing. The workpieces keep their position and settings and show the content of the new file.

---

## SVG Import

SVG (Scalable Vector Graphics) is the **recommended format** for vector designs.

<!-- prettier-ignore-start -->
:::tip[Automate Step Assignment]
You can configure
[color rules](../application-settings/color-rules.md) to automatically assign step types (Contour,
Engrave, etc.) based on the colors in your SVG. Until you pick a layer source yourself, the import
dialog defaults to grouping shapes by color when rules exist, so the rules take effect; the layer
source you choose is remembered for future imports.
:::
<!-- prettier-ignore-end -->

### Import Options in the Dialog

When importing SVG, the import dialog provides a toggle switch to choose between two methods:

#### 1. Use Original Vectors (Recommended)

This option is enabled by default in the import dialog.

**How it works:**

- Parses SVG and converts paths directly to Rayforge geometry
- High-fidelity preservation of curves and shapes
- Maintains exact vector data

**Pros:**

- Best quality and precision
- Editable paths
- Small file size

**Cons:**

- Some advanced SVG features not supported
- Complex SVGs may have issues

**Use for:**

- Clean vector designs from Inkscape, Illustrator
- Simple to moderate complexity
- Designs without advanced SVG features

#### 2. Trace Bitmap

Disable "Use Original Vectors" to use this method.

**How it works:**

- Renders SVG to a raster image first
- Traces the rendered image to create vectors
- More compatible but less precise

**Pros:**

- Handles complex SVG features
- Robust fallback method
- Supports effects and filters

**Cons:**

- Quality loss from rasterization
- Larger file sizes
- Not as precise

**Use for:**

- SVGs that fail direct import
- SVGs with effects, filters, gradients
- When direct import produces errors

### Selecting Layers and Ungrouped Geometry

With **Use Original Vectors**, the **Select Layers** list shows one entry per named SVG layer (or
per color when grouping by color). Shapes that lie outside any named layer are offered as an extra
**Ungrouped** layer, enabled by default, so they are imported and cut like any other source layer.
Deselecting a layer excludes its geometry from both the preview and the generated toolpaths.

### Groups

Groups in the drawing arrive as groups in Rayforge, so a unit you arranged in your editor can be
moved, scaled or deleted as one. Groups nested inside other groups arrive nested in the same way, so
the structure you arranged is the structure you edit.

A layer is not a group: it stays a layer, and the groups inside it become groups in the document.
Shapes that lie outside every group stay separate workpieces, or land on the **Ungrouped** layer
when they sit outside every named layer.

### Live Preview

The import dialog shows a live preview of how your SVG will be imported:

- Vector paths are displayed in blue overlay
- For trace mode, the original image is shown with the traced paths
- Preview updates in real-time as you change settings

### SVG Best Practices

**Prepare your SVG for best results:**

1. **Convert text to paths:**
   - Inkscape: `Path → Object to Path`
   - Illustrator: `Type → Create Outlines`

2. **Simplify complex paths:**
   - Inkscape: `Path → Simplify` (Ctrl+L)
   - Remove unnecessary nodes

3. **Ungroup nested groups:**
   - Flatten hierarchy where possible
   - `Object → Ungroup` (Ctrl+Shift+G)

4. **Remove hidden elements:**
   - Delete guides, grids, construction lines
   - Remove invisible/transparent objects

5. **Save as Plain SVG:**
   - Inkscape: "Plain SVG" or "Optimized SVG"
   - Not "Inkscape SVG" (has extra metadata)

6. **Check document units:**
   - Set to mm or inches as appropriate
   - Rayforge uses mm internally

**Common SVG features that may not import:**

- Gradients (convert to solid fills or raster)
- Filters and effects (flatten to paths)
- Masks and clipping paths (expand/flatten)
- Embedded raster images (export separately)
- Text (convert to paths first)

---

## DXF Import

DXF (Drawing Exchange Format) is common for CAD software.

### DXF Versions

Rayforge supports standard DXF formats:

- **R12/LT2** (recommended) - Best compatibility
- **R13, R14** - Good support
- **R2000+** - Generally works, but R12 is safer

**Tip:** Export as R12/LT2 DXF for maximum compatibility.

### Z Flattening

Some CAD exporters write DXF files with geometry at different Z heights — for example a 3D model
exported with the outlines of both the top and the bottom face of a part. Rayforge is a 2D program:
on a machine with a Z axis, such Z values become real Z moves in the job, and the head can plunge
below the material surface and crash.

When a DXF file contains geometry at more than one Z height, the import dialog therefore offers a
**Flatten Z Coordinates** option in the **Geometry** group. It is enabled by default and projects
all imported geometry onto the Z=0 plane. You can turn it off to keep the original Z heights — the
dialog then warns you that the toolpath will move in Z, which is only safe if you know your file
needs it (for example to re-create a specific focus height per shape).

For flat drawings the option is not shown; there is nothing to flatten.

### Repairing Open Outlines

CAD exporters often write one outline as many separate lines and arcs whose ends only almost meet.
Such a file imports as a pile of open fragments, which cannot be offset, split into parts, or cut as
a closed path — the classic symptom is that **Object → Split** appears to do nothing.

Exporters that are prone to this offer a **Repair Open Outlines** option in the import dialog. It is
off by default and appears in the **Import Settings** group. When enabled, Rayforge joins segments
whose ends lie within the **Join Gap** tolerance, closes any contour whose own ends then meet, and
drops outlines that appear twice. Existing points are never moved: each join is bridged with a
straight segment, so a shape grows by at most the tolerance at each joining point.

Leave **Join Gap** at its minimum to have Rayforge pick a tolerance that suits the drawing's size.
Raise it if outlines are still open after import — the import dialog reports how many remained. Set
it too high and unrelated outlines may be joined into one.

### Blocks

CAD files often wrap repeated or logically related parts in blocks and place them with INSERT
entities. Rayforge imports each INSERT as a group, so a part that is used several times arrives as a
group you can move, scale or delete as a unit. Content that is not part of a block stays a separate
workpiece.

All parts of a block stay in one group, even when the block's content is spread across several
source layers: each layer's step targets the group and runs only that layer's geometry, and the
block can still be moved, scaled or deleted as a unit.

### DXF Import Tips

**Before exporting from CAD:**

1. **Simplify the drawing:**
   - Remove unnecessary layers
   - Delete dimensions and annotations
   - Remove 3D objects (use 2D projection)

2. **Check units:**
   - Verify drawing units (mm vs inches)
   - Rayforge assumes mm by default

3. **Flatten layers:**
   - Consider exporting only relevant layers
   - Hide or delete construction layers

4. **Use appropriate precision:**
   - Laser precision is typically 0.1mm
   - Don't over-specify precision

**After import:**

- Check scale (DXF units may need adjustment)
- Verify all paths imported correctly
- Delete any unwanted construction elements

---

## CorelDRAW Import

CorelDRAW (`.cdr`) files are read natively, so CorelDRAW does not need to be installed. Rayforge
reads the drawing files of CorelDRAW 7 through X7, both as plain files and as the ZIP-based packages
of later versions.

**Supported Features:**

- ✓ Curves, paths, arcs, ellipses and rounded rectangles
- ✓ Text imported as outlines
- ✓ Named layers, selectable in the import dialog
- ✓ Object, group and layer transformations
- ✓ Hidden layers and objects left out

**Limitations:**

- ✗ Only the first drawing page is imported; later pages are reported
- ✗ Bitmaps and unsupported object types are reported as warnings and left out
- ✗ Fills, outlines and embedded fonts are ignored; text is drawn with the closest installed font,
  so glyphs may differ from CorelDRAW's own rendering
- ✗ CMX files are recognized but cannot be read

**When to Use:**

- Opening designs that only exist as a CorelDRAW file
- Moving an existing CorelDRAW workflow to Rayforge

---

## PDF Import

PDF files can contain vector graphics, raster images, or both.

### Direct Vector Import

When importing a PDF that contains vector paths, Rayforge can import them directly — just like SVG
or DXF files. This gives you clean, scalable geometry without any quality loss from rasterization.

If the PDF contains layers, Rayforge detects them and lets you pick which ones to import. Each layer
becomes a separate workflow with its parts in your document. This works the same way as SVG layer
import: enable or disable individual layers in the import dialog before importing.

This is especially useful for PDFs exported from design software like Illustrator or Inkscape where
the vector paths are clean and well-organized.

### Text

Text is imported as glyph outlines, so it cuts and engraves like the rest of the drawing. Rayforge
uses the font embedded in the PDF when there is one; otherwise it substitutes the closest system
font. Type3 fonts, vertical writing and fonts that use a non-Identity CMap are skipped. When a glyph
of an embedded font cannot be used, Rayforge says so in the import warnings and draws the system
substitute instead.

### Fallback: Render and Trace

For PDFs that do not contain usable vector data — scanned documents or embedded photos — Rayforge
can fall back to rendering the PDF to an image and tracing it. This works the same way as raster
image import. Password-protected PDFs always take this route, because the vector reader cannot open
them.

### PDF Import Tips

**Best results:**

1. **Use vector PDFs**: PDFs created from vector software (Illustrator, Inkscape) give the cleanest
   results with direct import.

2. **Check for layers**: If your PDF has layers, you will see them listed in the import dialog.
   Select only the layers you need.

3. **For documents with text**: Embedded fonts give the closest outlines. If the text uses a font
   the PDF does not embed, Rayforge substitutes a system font; convert the text to outlines in the
   source application if the exact letterforms matter.

4. **Use the import dialog preview**: Adjust threshold and invert settings when using trace mode.
   The preview shows exactly how the PDF will be traced.

---

## Ruida Import

Ruida (.rd) files are proprietary binary job files used by Ruida controllers in many laser cutting
machines. These files contain both vector geometry and laser settings organized in layers (colors).

**After import:**

- **Check scale** - Verify dimensions match expected size
- **Review workflows** - Ensure all source layers imported correctly
- **Validate paths** - Confirm all cutting paths are present

### Limitations

- **Read-only import** - Ruida files can only be imported, not exported
- **Binary format** - Direct editing of original .rd files not supported
- **Proprietary features** - Some advanced Ruida features may not be fully supported

---

## LightBurn Import

LightBurn (.lbrn / .lbrn2) files are proprietary project files used by LightBurn laser cutter
software. They store vector geometry organized in color-coded layers with configurable laser
settings.

**After import:**

- **Review workflows** — LightBurn layers are mapped to workflows with matching names
- **Check laser settings** — Power, speed, and pass settings from LightBurn layers are preserved
- **Validate paths** — Confirm all cutting paths are present and correctly positioned

### Groups

Groups in the project arrive as groups in Rayforge, so a unit you arranged in LightBurn can be
moved, scaled or deleted as one. A group becomes a group in the document that holds one part for
each layer the group draws on; the layer itself stays a separate object, and each part references
the layer it came from. Each layer's step targets the group and runs only that layer's geometry, so
a group spanning several layers still cuts each layer with its own settings.

Groups nested inside other groups arrive nested in the same way, so the structure you arranged in
LightBurn is the structure you edit in Rayforge. Shapes outside any group stay separate workpieces.

### Limitations

- **Read-only import** — LightBurn files can only be imported, not exported
- **Binary format** — Direct editing of original .lbrn files is not supported
- **Proprietary features** — Some advanced LightBurn-specific features may not be fully supported

---

## G-code Import

G-code (`.gcode`, `.ngc`, `.nc`, `.tap`, `.gc`) is imported as geometry only. Rayforge reads
G0/G1/G2/G3 moves, G20/G21 units and G90/G91 distance modes, including I/J and R arcs. Rapid moves
and feed moves at spindle speed zero are treated as travel, so LightBurn fill passes and overscan do
not become cut lines. Feed, power, spindle and coolant settings are ignored and the file arrives as
a single workflow.

**After import:**

- **Assign operations** — Choose the cut or engrave settings yourself; they are not read from the
  file
- **Check the scale** — Verify the dimensions match the machine's coordinate system
- **Review skipped instructions** — A notification lists any instructions Rayforge could not apply

### Limitations

- **No laser settings** — Speed and power are not imported
- **Travel is excluded** — Only cutting moves become geometry
- **Unsupported instructions** — Canned cycles, cutter compensation, subroutines and non-XY planes
  are skipped

---

## Illustrator and EPS Import

Illustrator files saved with PDF compatibility, the default since Illustrator 9, import exactly like
PDF files, with the same layer selection and tracing options.

EPS, PostScript and older Illustrator files are converted to PDF with Ghostscript first. Install
Ghostscript if the import dialog reports that it is missing. If you cannot install it, export the
design as PDF or SVG from the program that made it.

---

## Raster Image Import (PNG, JPG, BMP, GIF, TIFF, WebP)

Raster images are **traced** to create vector paths using the import dialog.

### Tracing Process in the Dialog

**How it works:**

1. **Image loaded** into the import dialog
2. **Live preview** shows the traced result
3. **Tracing settings** can be adjusted in real-time
4. **Vector paths created** from the traced edges
5. **Paths added** to the document as workpieces when imported

### Tracing Configuration in the Dialog

The import dialog provides these adjustable parameters:

| Parameter          | Description         | Effect                                              |
| ------------------ | ------------------- | --------------------------------------------------- |
| **Auto Threshold** | Automatic detection | When enabled, automatically finds optimal threshold |
| **Threshold**      | Black/white cutoff  | Lower = more detail, higher = simpler               |
| **Invert**         | Reverse colors      | Trace light objects on dark background              |

**Default settings** work well for most images. The dialog shows a live preview that updates as you
adjust these settings, allowing you to fine-tune the trace before importing.

### Preparing Images for Tracing

**For best results:**

1. **High contrast:**
   - Adjust brightness/contrast in image editor
   - Clear distinction between foreground and background

2. **Clean background:**
   - Remove noise and artifacts
   - Solid white or transparent background

3. **Appropriate resolution:**
   - 300-500 DPI for photos
   - Too high = slow tracing, too low = poor quality

4. **Crop to content:**
   - Remove unnecessary borders
   - Focus on the area to be engraved/cut

5. **Convert to black and white:**
   - For cutting: pure B&W
   - For engraving: grayscale is fine

**Image editing tools:**

- GIMP (free)
- Photoshop
- Krita (free)
- Paint.NET (free, Windows)

### Trace Quality

**Good trace candidates:**

- Logos with clear edges
- High-contrast images
- Line art and drawings
- Text (though better as vector)

**Poor trace candidates:**

- Low-resolution images
- Photos with soft edges
- Images with gradients
- Very detailed or complex photos

---

## Related Pages

- [Supported Formats](formats) - Detailed format specifications
- [Color Rules](../application-settings/color-rules.md) - Automate step types from SVG colors
- [Exporting G-code](exporting) - Output options
- [Quick Start](../getting-started/quick-start.md) - First import tutorial

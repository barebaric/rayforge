---
description:
  "Supported file formats in Rayforge — SVG, DXF, CorelDRAW, PDF, LightBurn, Ruida, PNG, JPG, BMP
  and more. Import vector and raster designs for laser cutting and engraving."
---

# Supported File Formats

This page provides detailed information about all file formats supported by Rayforge, including
capabilities, limitations, and recommendations.

## Format Overview

### Quick Reference

| Format               | Type    | Import           | Export          | Recommended Use                |
| -------------------- | ------- | ---------------- | --------------- | ------------------------------ |
| **SVG**              | Vector  | ✓ Direct / Trace | ✓ Object export | Primary design format          |
| **DXF**              | Vector  | ✓ Direct         | ✓ Object export | CAD interchange                |
| **CorelDRAW**        | Vector  | ✓ Direct         | ✓ Object export | CorelDRAW drawings             |
| **PDF**              | Mixed   | ✓ Direct / Trace | –               | Documents with vector content  |
| **Illustrator**      | Vector  | ✓ Direct / Trace | –               | Logos from Illustrator         |
| **EPS**              | Vector  | ✓ Direct / Trace | –               | Logos, print artwork           |
| **LightBurn**        | Vector  | ✓ Direct         | –               | LightBurn project files        |
| **Ruida**            | Vector  | ✓ Direct         | –               | Ruida controller job files     |
| **HPGL**             | Vector  | ✓ Direct         | –               | Plotter and vinyl cutter files |
| **PNG**              | Raster  | ✓ Trace          | –               | Photos, images                 |
| **JPEG**             | Raster  | ✓ Trace          | –               | Photos                         |
| **BMP**              | Raster  | ✓ Trace          | –               | Simple graphics                |
| **GIF**              | Raster  | ✓ Trace          | –               | Simple graphics, animations    |
| **TIFF**             | Raster  | ✓ Trace          | –               | Scans, print artwork           |
| **WebP**             | Raster  | ✓ Trace          | –               | Web images                     |
| **RFS**              | Sketch  | ✓ Direct         | ✓ Object export | Parametric sketches            |
| **G-code**           | Vector  | ✓ Direct         | ✓ Primary       | Machine output and CAM files   |
| **Rayforge Project** | Project | ✓                | ✓               | Save/load projects             |

---

## Vector Formats

### SVG (Scalable Vector Graphics)

**Extension:** `.svg`, `.svgz` **MIME Type:** `image/svg+xml`, `image/svg+xml-compressed`
**Import:** Direct vector parsing or bitmap trace **Export:** Object export (geometry only)

Compressed SVG (`.svgz`, Inkscape's "Compressed SVG") is unpacked on import and then behaves exactly
like a plain SVG file.

**What is SVG?**

SVG is an XML-based vector image format. It's the **preferred format** for importing designs into
Rayforge.

**Supported Features:**

- ✓ Paths (lines, curves, arcs)
- ✓ Basic shapes (rectangles, circles, ellipses, polygons)
- ✓ Groups and transformations
- ✓ Stroke and fill colors
- ✓ Multiple layers
- ✓ Coordinate transformations (translate, rotate, scale)

**Unsupported/Limited Features:**

- ✗ Text (must be converted to paths first)
- ✗ Gradients (simplified or ignored)
- ✗ Filters and effects (ignored)
- ✗ Masks and clipping paths (may not work correctly)
- ✗ Embedded raster images (imported separately if possible)
- ✗ Complex stroke styles (dashes may be simplified)
- ✗ Symbols and use elements (instances may not update)

**Export Notes:**

When exporting a workpiece to SVG, Rayforge exports the geometry as vector paths with:

- Stroke-only rendering (no fill)
- Millimeter units
- Black stroke color

**Best Practices:**

1. **Use Plain SVG format** (not Inkscape SVG or other tool-specific variants)
2. **Convert text to paths** before exporting
3. **Simplify complex paths** to reduce node count
4. **Flatten groups** when possible
5. **Remove unused elements** (guides, grids, hidden layers)
6. **Set document units** to mm (Rayforge's native unit)

**Software Recommendations:**

- **Inkscape** (free) - Excellent SVG support, native format

---

### DXF (Drawing Exchange Format)

**Extension:** `.dxf` **MIME Type:** `application/dxf`, `image/vnd.dxf` **Import:** Direct vector
parsing **Export:** Object export (geometry only)

**What is DXF?**

DXF is an AutoCAD drawing format, widely used for CAD interchange.

**Supported Versions:**

- ✓ **R12/LT2** (recommended - best compatibility)
- ✓ R13, R14
- ✓ R2000 and later (usually works, but R12 is safer)

**Supported Entities:**

- ✓ Lines (LINE)
- ✓ Polylines (LWPOLYLINE, POLYLINE)
- ✓ Arcs (ARC)
- ✓ Circles (CIRCLE)
- ✓ Splines (SPLINE) - converted to polylines
- ✓ Ellipses (ELLIPSE)
- ✓ Blocks and INSERTs (each insertion imports as a group)
- ✓ Text and MTEXT (converted to outlines)
- ✓ Layers

**Unsupported/Limited Features:**

- ✗ 3D entities (use 2D projection)
- ✗ Dimensions and annotations (ignored)
- ✗ Complex line types (simplified to solid)
- ✗ Hatches (may be simplified or ignored)

**Export Notes:**

When exporting a workpiece to DXF, Rayforge exports:

- Lines as LWPOLYLINE entities
- Arcs as ARC entities
- Bezier curves as SPLINE entities
- Millimeter units (INSUNITS = 4)

---

### CorelDRAW (.cdr)

**Extension:** `.cdr` **MIME Type:** `application/vnd.corel-draw` **Import:** Direct vector parsing
**Export:** Object export (geometry only)

CorelDRAW drawings are read natively — CorelDRAW itself is not needed. Rayforge reads the record
format of CorelDRAW 7 through X7, both as plain files and as the ZIP-based packages of later
versions, including their compressed chunk lists.

**Supported Features:**

- ✓ Curves, paths, arcs, ellipses and rounded rectangles
- ✓ Text converted to outlines
- ✓ Named layers, selectable on import
- ✓ Object, group and layer transformations

**Limitations:**

- ✗ Only the first drawing page is imported
- ✗ Bitmaps and unknown object types are reported and skipped
- ✗ Fills, outlines and embedded fonts are ignored; text uses the closest installed font, so glyphs
  may differ from CorelDRAW's own rendering
- ✗ CMX files are recognized but cannot be read

**Export Notes:**

When exporting a workpiece to CorelDRAW, Rayforge writes a version 12 drawing with the geometry as
curves on one layer, a black hairline outline and the page fitted to the geometry.

---

### RFS (Rayforge Sketch)

**Extension:** `.rfs` **MIME Type:** `application/x-rayforge-sketch` **Import:** Direct
(sketch-based workpieces) **Export:** Object export (sketch-based workpieces)

**What is RFS?**

RFS is Rayforge's native parametric sketch format. It preserves all geometric elements and
parametric constraints, allowing you to save and share fully editable sketches.

**Features:**

- ✓ All geometric elements (lines, arcs, circles, rectangles, etc.)
- ✓ All parametric constraints
- ✓ Dimensional values and expressions
- ✓ Fill areas

**When to Use:**

- Save reusable parametric designs
- Share editable sketches with other Rayforge users
- Archive work in progress

---

### LightBurn (.lbrn / .lbrn2)

**Extension:** `.lbrn`, `.lbrn2` **MIME Type:** `application/x-lightburn` **Import:** Direct vector
parsing **Export:** Not supported

**What is LightBurn?**

LightBurn is a proprietary laser cutter software. Its `.lbrn` and `.lbrn2` files contain vector
geometry organized in color-coded layers with laser settings. Rayforge can import these files
directly, providing a migration path for users switching from LightBurn to Rayforge.

**Supported Features:**

- ✓ Vector paths (lines, curves, arcs, text converted to paths)
- ✓ Multiple colored layers with names
- ✓ Layer laser settings (power, speed, passes, cut order)
- ✓ Layer visibility and locked state
- ✓ Layer line colors mapped to workflows
- ✓ Embedded raster images (traced on import)

**Limitations:**

- ✗ **Read-only import** — LightBurn files can only be imported, not exported
- ✗ Variable bit-depth raster images may be simplified
- ✗ Some advanced LightBurn-specific features may not translate

**When to Use:**

- Migrating existing LightBurn projects to Rayforge
- Opening LightBurn files shared by other users
- Reusing existing LightBurn designs

---

### PDF (Portable Document Format)

**Extension:** `.pdf` **MIME Type:** `application/pdf` **Import:** Direct vectors (with layer
support) or render-and-trace **Export:** Not supported

**What is PDF Import?**

PDF files can contain actual vector paths, and Rayforge imports them directly when available —
giving you the same clean geometry you would get from an SVG. Text is converted to its glyph
outlines, using the fonts embedded in the PDF when present. If the PDF has layers, each layer can be
imported as a separate workpiece.

For PDFs without usable vector content (scanned documents, photos), Rayforge falls back to rendering
and tracing.

**Capabilities:**

- ✓ **Direct vector import** for vector-based PDFs
- ✓ **Text converted to outlines** with the embedded font or a system substitute
- ✓ **Layer detection and selection** — pick which layers to import
- ✓ Pages are read as displayed: crop box and rotation are applied, and content outside
  the page is not imported
- ✓ Fallback render-and-trace for raster content

**Limitations:**

- First page only — multi-page PDFs import page 1
- Text in Type3 fonts, vertical writing, or fonts with a non-Identity CMap is skipped
- Text that uses a font the system does not have and the PDF does not embed may use a substitute
  shape
- Dotted lines (dashes of zero length) are not imported
- Password-protected PDFs cannot be imported as vectors; use the render-and-trace fallback

**When to Use:**

- PDFs received from designers that contain vector artwork
- Any PDF with well-organized layers
- When SVG or DXF is not available from the source

---

### Adobe Illustrator (.ai)

**Extension:** `.ai` **MIME Type:** `application/illustrator` **Import:** Direct vectors or
render-and-trace **Export:** Not supported

Since version 9, Illustrator saves its files with an embedded PDF by default (the **Create PDF
Compatible File** option). Rayforge reads that PDF, so these files import just like a PDF, layers
included.

Older Illustrator files, and files saved without PDF compatibility, are PostScript. Rayforge
converts them with Ghostscript when it is installed. Otherwise the import dialog explains how to
save the file again.

---

### EPS and PostScript (.eps / .ps)

**Extension:** `.eps`, `.epsf`, `.ps` **MIME Type:** `image/x-eps`, `application/postscript`
**Import:** Direct vectors or render-and-trace, through Ghostscript **Export:** Not supported

Rayforge converts EPS and PostScript files to PDF with Ghostscript and then imports them like a PDF.
The EPS bounding box becomes the page size, and text is converted to outlines.

**Ghostscript** is an optional dependency. On Linux, install your distribution's `ghostscript`
package. On Windows and macOS, install it from the Ghostscript website. Without Ghostscript, the
import dialog shows a message instead of a preview. The project stores the converted PDF, so a saved
project also opens on a computer without Ghostscript.

---

### HPGL (.plt / .hpgl)

**Extension:** `.plt`, `.hpgl`, `.hpg`, `.hgl` **MIME Type:** `application/vnd.hp-hpgl` **Import:**
Direct vector parsing **Export:** Not supported

HPGL is the plotter language of cutting plotters, vinyl cutters and older CAD programs. Rayforge
reads the common drawing instructions: pen moves (PU, PD, PA, PR), circles and arcs (CI, AA, AR) and
rectangles (EA, ER, RA, RR). Each pen becomes a layer that you can pick in the import dialog.

**Limitations:**

- ✗ Text labels (LB) are skipped; convert text to paths before plotting
- ✗ Scaling (SC) and rotation (RO) are ignored; the import dialog lists any skipped instructions
- Coordinates use the standard 40 plotter units per millimetre

---

### G-code (.gcode / .ngc / .nc / .tap / .gc)

**Extension:** `.gcode`, `.ngc`, `.nc`, `.tap`, `.gc` **MIME Type:** `text/x.gcode` **Import:**
Direct vector parsing **Export:** Primary G-code output

G-code is the language of CNC machines and lasers, and the format LightBurn and CAM programs write.
Rayforge imports the geometry only: the result is a single workflow without feed, power or tool
settings.

**Supported Features:**

- ✓ G0 rapid and G1 linear moves, and G2/G3 arcs in I/J centre-offset or R radius form
- ✓ Absolute and incremental distance modes (G90/G91)
- ✓ Inch and millimetre units (G20/G21), including mid-program changes
- ✓ Absolute or incremental arc centres (G90.1/G91.1)
- ✓ Comments, block delete (`/`), `%` program delimiters and CRLF line endings

**Limitations:**

- ✗ Speed, power, spindle, coolant and tool changes are ignored
- ✗ Rapid moves are travel and are not imported; feed moves at spindle speed zero (LightBurn fill
  passes and overscan) are treated as travel too
- ✗ Canned cycles (G81–G89), cutter compensation (G41/G42), subroutines (O-words) and non-XY planes
  (G18/G19) are skipped; the import reports which instructions were skipped

---

## Raster Formats

All raster formats are **imported by tracing** - converted to vector paths automatically.

### PNG (Portable Network Graphics)

**Extension:** `.png` **MIME Type:** `image/png` **Import:** Trace to vectors **Export:** Not
supported

**Characteristics:**

- **Lossless compression** - No quality loss
- **Transparency support** - Alpha channel preserved
- **Good for:** Logos, line art, screenshots, anything needing transparency

**Tracing Quality:** (Excellent for high-contrast images)

**Best Practices:**

- Use PNG for logos and graphics with sharp edges
- Ensure high contrast between foreground and background
- Transparent background works better than white

---

### JPEG (Joint Photographic Experts Group)

**Extension:** `.jpg`, `.jpeg` **MIME Type:** `image/jpeg` **Import:** Trace to vectors **Export:**
Not supported

**Characteristics:**

- **Lossy compression** - Some quality loss
- **No transparency** - Always has background
- **Good for:** Photos, continuous-tone images

**Tracing Quality:** (Good for photos, but complex)

**Best Practices:**

- Use high-quality JPEG (low compression)
- Increase contrast before importing
- Consider pre-processing in image editor
- Better to convert to PNG first if possible

---

### BMP (Bitmap)

**Extension:** `.bmp` **MIME Type:** `image/bmp` **Import:** Trace to vectors **Export:** Not
supported

**Characteristics:**

- **Uncompressed** - Large file sizes
- **Simple format** - Widely compatible
- **Good for:** Simple graphics, old software output

**Tracing Quality:** (Good, but no better than PNG)

**Best Practices:**

- Convert to PNG for smaller file size (no quality difference)
- Only use if source software can't export PNG/SVG

---

### GIF, TIFF and WebP

**Extension:** `.gif`, `.tif`, `.tiff`, `.webp` **MIME Type:** `image/gif`, `image/tiff`,
`image/webp` **Import:** Trace to vectors **Export:** Not supported

These formats are traced in the same way as PNG.

- **Animated GIFs** and **multi-page TIFFs** import only their first frame or page
- **TIFF** files usually store their print resolution, which sets the physical size
- Images without a resolution are imported at 96 DPI

---

## Related Pages

- [Importing Files](importing) - How to import each format
- [Exporting](exporting) - G-code export options

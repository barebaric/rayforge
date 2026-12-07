# Unterstützte Dateiformate

Diese Seite bietet detaillierte Informationen über alle von Rayforge unterstützten Dateiformate,
einschließlich Fähigkeiten, Einschränkungen und Empfehlungen.

## Format-Übersicht

### Schnellreferenz

| Format               | Typ      | Import             | Export          | Empfohlene Verwendung                |
| -------------------- | -------- | ------------------ | --------------- | ------------------------------------ |
| **SVG**              | Vektor   | ✓ Direkt / Tracing | ✓ Objekt-Export | Primäres Design-Format               |
| **DXF**              | Vektor   | ✓ Direkt           | ✓ Objekt-Export | CAD-Datenaustausch                   |
| **CorelDRAW**        | Vektor   | ✓ Direkt           | ✓ Objekt-Export | CorelDRAW-Zeichnungen                |
| **PDF**              | Gemischt | ✓ Direkt / Tracing | –               | Dokumente mit Vektorinhalt           |
| **Illustrator**      | Vektor   | ✓ Direkt / Tracing | –               | Logos aus Illustrator                |
| **EPS**              | Vektor   | ✓ Direkt / Tracing | –               | Logos, Druckvorlagen                 |
| **LightBurn**        | Vektor   | ✓ Direkt           | –               | LightBurn-Projekte                   |
| **Ruida**            | Vektor   | ✓ Direkt           | –               | Ruida-Aufgabendateien                |
| **HPGL**             | Vektor   | ✓ Direkt           | –               | Plotter- und Schneideplotter-Dateien |
| **PNG**              | Raster   | ✓ Tracing          | –               | Fotos, Bilder                        |
| **JPEG**             | Raster   | ✓ Tracing          | –               | Fotos                                |
| **BMP**              | Raster   | ✓ Tracing          | –               | Einfache Grafiken                    |
| **GIF**              | Raster   | ✓ Tracing          | –               | Einfache Grafiken, Animationen       |
| **TIFF**             | Raster   | ✓ Tracing          | –               | Scans, Druckvorlagen                 |
| **WebP**             | Raster   | ✓ Tracing          | –               | Webbilder                            |
| **RFS**              | Skizze   | ✓ Direkt           | ✓ Objekt-Export | Parametrische Skizzen                |
| **G-Code**           | Vektor   | ✓ Direkt           | ✓ Primär        | Maschinenausgabe und CAM-Dateien     |
| **Rayforge-Projekt** | Projekt  | ✓                  | ✓               | Projekte speichern/laden             |

---

## Vektorformate

### SVG (Scalable Vector Graphics)

**Erweiterung:** `.svg`, `.svgz` **MIME-Typ:** `image/svg+xml`, `image/svg+xml-compressed`
**Import:** Direktes Vektor-Parsing oder Bitmap-Tracing **Export:** Objekt-Export (nur Geometrie)

Komprimiertes SVG (`.svgz`, in Inkscape "Komprimiertes SVG") wird beim Import entpackt und verhält
sich danach genau wie eine normale SVG-Datei.

**Was ist SVG?**

SVG ist ein XML-basiertes Vektorbildformat. Es ist das **bevorzugte Format** für den Import von
Designs in Rayforge.

**Unterstützte Funktionen:**

- ✓ Pfade (Linien, Kurven, Bögen)
- ✓ Grundformen (Rechtecke, Kreise, Ellipsen, Polygone)
- ✓ Gruppen und Transformationen
- ✓ Strich- und Füllfarben
- ✓ Mehrere Ebenen
- ✓ Koordinatentransformationen (verschieben, drehen, skalieren)

**Nicht unterstützte/Eingeschränkte Funktionen:**

- ✗ Text (muss zuerst in Pfade konvertiert werden)
- ✗ Farbverläufe (vereinfacht oder ignoriert)
- ✗ Filter und Effekte (ignoriert)
- ✗ Masken und Beschneidungspfade (funktionieren möglicherweise nicht korrekt)
- ✗ Eingebettete Rasterbilder (separat importiert wenn möglich)
- ✗ Komplexe Strichstile (Strichelungen können vereinfacht werden)
- ✗ Symbole und use-Elemente (Instanzen aktualisieren sich möglicherweise nicht)

**Export-Hinweise:**

Beim Exportieren eines Werkstücks nach SVG exportiert Rayforge die Geometrie als Vektorpfade mit:

- Nur-Strich-Rendering (keine Füllung)
- Millimeter-Einheiten
- Schwarze Strichfarbe

**Best Practices:**

1. **Plain SVG-Format verwenden** (nicht Inkscape SVG oder andere werkzeugspezifische Varianten)
2. **Text in Pfade konvertieren** vor dem Export
3. **Komplexe Pfade vereinfachen** um Knotenanzahl zu reduzieren
4. **Gruppen abflachen** wenn möglich
5. **Unbenutzte Elemente entfernen** (Hilfslinien, Raster, versteckte Ebenen)
6. **Dokumenteneinheiten einstellen** auf mm (Rayforge's native Einheit)

**Software-Empfehlungen:**

- **Inkscape** (kostenlos) - Ausgezeichnete SVG-Unterstützung, natives Format

---

### DXF (Drawing Exchange Format)

**Erweiterung:** `.dxf` **MIME-Typ:** `application/dxf`, `image/vnd.dxf` **Import:** Direktes
Vektor-Parsing **Export:** Objekt-Export (nur Geometrie)

**Was ist DXF?**

DXF ist ein AutoCAD-Zeichnungsformat, weit verbreitet für CAD-Datenaustausch.

**Unterstützte Versionen:**

- ✓ **R12/LT2** (empfohlen - beste Kompatibilität)
- ✓ R13, R14
- ✓ R2000 und später (funktioniert normalerweise, aber R12 ist sicherer)

**Unterstützte Entitäten:**

- ✓ Linien (LINE)
- ✓ Polylinien (LWPOLYLINE, POLYLINE)
- ✓ Bögen (ARC)
- ✓ Kreise (CIRCLE)
- ✓ Splines (SPLINE) - konvertiert zu Polylinien
- ✓ Ellipsen (ELLIPSE)
- ✓ Blöcke und INSERTs (jede Einfügung wird als Gruppe importiert)
- ✓ Text und MTEXT (in Umrisse umgewandelt)
- ✓ Ebenen

**Nicht unterstützte/Eingeschränkte Funktionen:**

- ✗ 3D-Entitäten (2D-Projektion verwenden)
- ✗ Bemaßungen und Anmerkungen (ignoriert)
- ✗ Komplexe Linientypen (vereinfacht zu durchgehend)
- ✗ Schraffuren (können vereinfacht oder ignoriert werden)

**Export-Hinweise:**

Beim Exportieren eines Werkstücks nach DXF exportiert Rayforge:

- Linien als LWPOLYLINE-Entitäten
- Bögen als ARC-Entitäten
- Bezier-Kurven als SPLINE-Entitäten
- Millimeter-Einheiten (INSUNITS = 4)

---

### CorelDRAW (.cdr)

**Erweiterung:** `.cdr` **MIME-Typ:** `application/vnd.corel-draw` **Import:** Direkte Vektoranalyse
**Export:** Objekt-Export (nur Geometrie)

CorelDRAW-Zeichnungen werden nativ gelesen — CorelDRAW selbst ist nicht nötig. Rayforge liest das
Datensatzformat von CorelDRAW 7 bis X7, sowohl als reine Dateien als auch als ZIP-basierte Pakete
späterer Versionen, einschließlich ihrer komprimierten Chunk-Listen.

**Unterstützte Funktionen:**

- ✓ Kurven, Pfade, Bögen, Ellipsen und abgerundete Rechtecke
- ✓ Text in Konturen umgewandelt
- ✓ Benannte Ebenen, beim Import auswählbar
- ✓ Objekt-, Gruppen- und Ebenentransformationen

**Einschränkungen:**

- ✗ Nur die erste Zeichnungsseite wird importiert
- ✗ Bitmaps und unbekannte Objekttypen werden gemeldet und übersprungen
- ✗ Füllungen, Konturen und eingebettete Schriften werden ignoriert; Text verwendet die am besten
  passende installierte Schrift, sodass Glyphen von CorelDRAW abweichen können
- ✗ CMX-Dateien werden erkannt, können aber nicht gelesen werden

**Export-Hinweise:**

Beim Export eines Werkstücks nach CorelDRAW schreibt Rayforge eine Zeichnung der Version 12 mit der
Geometrie als Kurven auf einer Ebene, einer schwarzen Haarlinien-Kontur und der auf die Geometrie
angepassten Seite.

---

### RFS (Rayforge-Skizze)

**Erweiterung:** `.rfs` **MIME-Typ:** `application/x-rayforge-sketch` **Import:** Direkt
(skizzenbasierte Werkstücke) **Export:** Objekt-Export (skizzenbasierte Werkstücke)

**Was ist RFS?**

RFS ist Rayforge's natives parametrisches Skizzenformat. Es bewahrt alle geometrischen Elemente und
parametrischen Bedingungen, sodass du vollständig bearbeitbare Skizzen speichern und teilen kannst.

**Funktionen:**

- ✓ Alle geometrischen Elemente (Linien, Bögen, Kreise, Rechtecke usw.)
- ✓ Alle parametrischen Bedingungen
- ✓ Dimensionswerte und Ausdrücke
- ✓ Füllbereiche

**Wann zu verwenden:**

- Wiederverwendbare parametrische Designs speichern
- Bearbeitbare Skizzen mit anderen Rayforge-Benutzern teilen
- Arbeit in progress archivieren

---

### LightBurn (.lbrn / .lbrn2)

**Erweiterung:** `.lbrn`, `.lbrn2` **MIME-Typ:** `application/x-lightburn` **Import:** Direktes
Vektor-Parsing **Export:** Nicht unterstützt

**Was ist LightBurn?**

LightBurn ist eine proprietäre Laserschneide-Software. Die Dateiformate `.lbrn` und `.lbrn2`
enthalten Vektorgeometrie, die in farbcodierten Ebenen mit Laser-Einstellungen organisiert ist.
Rayforge kann diese Dateien direkt importieren und bietet einen Migrationspfad für Benutzer, die von
LightBurn zu Rayforge wechseln.

**Unterstützte Funktionen:**

- ✓ Vektorpfade (Linien, Kurven, Bögen, in Pfade konvertierter Text)
- ✓ Mehrere farbige Ebenen mit Namen
- ✓ Laser-Einstellungen pro Ebene (Leistung, Geschwindigkeit, Durchgänge, Schnittreihenfolge)
- ✓ Ebenensichtbarkeit und Sperrstatus
- ✓ Ebenenfarben, die auf Workflows abgebildet werden
- ✓ Eingebettete Rasterbilder (werden beim Import getraced)

**Einschränkungen:**

- ✗ **Schreibgeschützter Import** — LightBurn-Dateien können nur importiert, nicht exportiert werden
- ✗ Rasterbilder mit variabler Bittiefe können vereinfacht werden
- ✗ Einige erweiterte LightBurn-spezifische Funktionen werden möglicherweise nicht übertragen

**Wann zu verwenden:**

- Migration bestehender LightBurn-Projekte zu Rayforge
- Öffnen von LightBurn-Dateien, die von anderen Benutzern geteilt wurden
- Wiederverwendung vorhandener LightBurn-Designs

---

### PDF (Portable Document Format)

**Erweiterung:** `.pdf` **MIME-Typ:** `application/pdf` **Import:** Direkte Vektoren (mit
Ebenen-Unterstützung) oder Rendern und Tracing **Export:** Nicht unterstützt

**Was ist PDF-Import?**

PDF-Dateien können echte Vektorpfade enthalten, die Rayforge direkt importiert, wenn verfügbar — und
dir so dieselbe saubere Geometrie liefert wie ein SVG. Text wird in Glyphenkonturen umgewandelt,
wobei die im PDF eingebetteten Schriften verwendet werden, sofern vorhanden. Wenn das PDF Ebenen
hat, kann jede Ebene als separates Werkstück importiert werden.

Für PDFs ohne nutzbaren Vektorinhalt (gescannte Dokumente, Fotos) greift Rayforge auf Rendern und
Tracing zurück.

**Funktionen:**

- ✓ **Direkter Vektor-Import** für vektorbasierte PDFs
- ✓ **Text in Konturen umgewandelt** mit der eingebetteten Schrift oder einem Systemersatz
- ✓ **Ebenen-Erkennung und -Auswahl** — wähle aus, welche Ebenen importiert werden
- ✓ Fallback auf Rendern und Tracing für Rasterinhalte
- ✓ Seiten werden wie angezeigt gelesen: Zuschnittrahmen und Drehung werden angewendet, Inhalte
  außerhalb der Seite werden nicht importiert

**Einschränkungen:**

- Nur erste Seite — mehrseitige PDFs importieren Seite 1
- Text muss möglicherweise in der Quellanwendung in Umrisse konvertiert werden

**Wann zu verwenden:**

- PDFs von Designern, die Vektorgrafiken enthalten
- Jedes PDF mit gut organisierten Ebenen
- Wenn SVG oder DXF aus der Quelle nicht verfügbar ist

---

### Adobe Illustrator (.ai)

**Erweiterung:** `.ai` **MIME-Typ:** `application/illustrator` **Import:** Direkte Vektoren oder
Rendern und Tracing **Export:** Nicht unterstützt

Seit Version 9 speichert Illustrator seine Dateien standardmäßig mit einem eingebetteten PDF (Option
**PDF-kompatible Datei erstellen**). Rayforge liest dieses PDF, solche Dateien werden also genau wie
ein PDF importiert, einschließlich Ebenen.

Ältere Illustrator-Dateien und Dateien, die ohne PDF-Kompatibilität gespeichert wurden, sind
PostScript. Rayforge wandelt sie mit Ghostscript um, wenn es installiert ist. Andernfalls erklärt
der Importdialog, wie du die Datei erneut speichern kannst.

---

### EPS und PostScript (.eps / .ps)

**Erweiterung:** `.eps`, `.epsf`, `.ps` **MIME-Typ:** `image/x-eps`, `application/postscript`
**Import:** Direkte Vektoren oder Rendern und Tracing, über Ghostscript **Export:** Nicht
unterstützt

Rayforge wandelt EPS- und PostScript-Dateien mit Ghostscript in PDF um und importiert sie dann wie
ein PDF. Die EPS-Bounding-Box wird zur Seitengröße, und Text wird in Konturen umgewandelt.

**Ghostscript** ist eine optionale Abhängigkeit. Unter Linux installierst du das Paket `ghostscript`
deiner Distribution, unter Windows und macOS die Version von der Ghostscript-Website. Ohne
Ghostscript zeigt der Importdialog statt einer Vorschau einen Hinweis. Das Projekt speichert das
umgewandelte PDF, daher lässt sich ein gespeichertes Projekt auch auf einem Rechner ohne Ghostscript
öffnen.

---

### HPGL (.plt / .hpgl)

**Erweiterung:** `.plt`, `.hpgl`, `.hpg`, `.hgl` **MIME-Typ:** `application/vnd.hp-hpgl` **Import:**
Direkte Vektoranalyse **Export:** Nicht unterstützt

HPGL ist die Plottersprache von Schneideplottern, Folienplottern und älteren CAD-Programmen.
Rayforge liest die üblichen Zeichenbefehle: Stiftbewegungen (PU, PD, PA, PR), Kreise und Bögen (CI,
AA, AR) sowie Rechtecke (EA, ER, RA, RR). Jeder Stift wird zu einer Ebene, die du im Importdialog
auswählen kannst.

**Einschränkungen:**

- ✗ Textbeschriftungen (LB) werden übersprungen; wandle Text vor dem Plotten in Pfade um
- ✗ Skalierung (SC) und Drehung (RO) werden ignoriert; der Importdialog listet übersprungene Befehle
  auf
- Koordinaten verwenden die üblichen 40 Plottereinheiten pro Millimeter

---

### G-code (.gcode / .ngc / .nc / .tap / .gc)

**Erweiterung:** `.gcode`, `.ngc`, `.nc`, `.tap`, `.gc` **MIME-Typ:** `text/x.gcode` **Import:**
Direkte Vektoranalyse **Export:** Primäre G-code-Ausgabe

G-code ist die Sprache von CNC-Maschinen und Lasern und das Format, das LightBurn und CAM-Programme
schreiben. Rayforge importiert nur die Geometrie: Das Ergebnis ist ein einzelner Workflow ohne
Vorschub-, Leistungs- oder Werkzeugeinstellungen.

**Unterstützte Funktionen:**

- ✓ G0-Eil- und G1-Linearwege sowie G2/G3-Bögen in I/J-Mittelpunkt- oder R-Radiusform
- ✓ Absolute und inkrementelle Entfernungsmodi (G90/G91)
- ✓ Zoll- und Millimeter-Einheiten (G20/G21), auch Wechsel im Programm
- ✓ Absolute oder inkrementelle Bogenmittelpunkte (G90.1/G91.1)
- ✓ Kommentare, Block Delete (`/`), `%`-Programmtrenner und CRLF-Zeilenenden

**Einschränkungen:**

- ✗ Geschwindigkeit, Leistung, Spindel, Kühlmittel und Werkzeugwechsel werden ignoriert
- ✗ Eilgänge sind Verfahrwege und werden nicht importiert; Vorschubbewegungen mit Spindeldrehzahl
  null (LightBurn-Füllungen und Overscan) gelten ebenfalls als Verfahrwege
- ✗ Bohrzyklen (G81–G89), Werkzeugradiuskorrektur (G41/G42), Unterprogramme (O-Wörter) und
  Nicht-XY-Ebenen (G18/G19) werden übersprungen; der Import meldet übersprungene Befehle

---

## Rasterformate

Alle Rasterformate werden **durch Tracing importiert** - automatisch in Vektorpfade konvertiert.

### PNG (Portable Network Graphics)

**Erweiterung:** `.png` **MIME-Typ:** `image/png` **Import:** Tracing zu Vektoren **Export:** Nicht
unterstützt

**Eigenschaften:**

- **Verlustfreie Komprimierung** - Kein Qualitätsverlust
- **Transparenz-Unterstützung** - Alpha-Kanal bewahrt
- **Gut für:** Logos, Strichzeichnungen, Screenshots, alles mit Transparenz

**Tracing-Qualität:** (Ausgezeichnet für hochkontrastige Bilder)

**Best Practices:**

- PNG für Logos und Grafiken mit scharfen Kanten verwenden
- Hohen Kontrast zwischen Vordergrund und Hintergrund sicherstellen
- Transparenter Hintergrund funktioniert besser als weißer

---

### JPEG (Joint Photographic Experts Group)

**Erweiterung:** `.jpg`, `.jpeg` **MIME-Typ:** `image/jpeg` **Import:** Tracing zu Vektoren
**Export:** Nicht unterstützt

**Eigenschaften:**

- **Verlustbehaftete Komprimierung** - Etwas Qualitätsverlust
- **Keine Transparenz** - Hat immer Hintergrund
- **Gut für:** Fotos, Bilder mit kontinuierlichen Tönen

**Tracing-Qualität:** (Gut für Fotos, aber komplex)

**Best Practices:**

- Hochwertiges JPEG verwenden (niedrige Komprimierung)
- Kontrast vor dem Importieren erhöhen
- Vorbearbeitung im Bildeditor erwägen
- Besser zuerst zu PNG konvertieren wenn möglich

---

### BMP (Bitmap)

**Erweiterung:** `.bmp` **MIME-Typ:** `image/bmp` **Import:** Tracing zu Vektoren **Export:** Nicht
unterstützt

**Eigenschaften:**

- **Unkomprimiert** - Große Dateigrößen
- **Einfaches Format** - Weit kompatibel
- **Gut für:** Einfache Grafiken, Ausgabe alter Software

**Tracing-Qualität:** (Gut, aber nicht besser als PNG)

**Best Practices:**

- Zu PNG für kleinere Dateigröße konvertieren (kein Qualitätsunterschied)
- Nur verwenden wenn Quellsoftware kein PNG/SVG exportieren kann

---

### GIF, TIFF und WebP

**Erweiterung:** `.gif`, `.tif`, `.tiff`, `.webp` **MIME-Typ:** `image/gif`, `image/tiff`,
`image/webp` **Import:** Tracing zu Vektoren **Export:** Nicht unterstützt

Diese Formate werden genauso nachgezeichnet wie PNG.

- **Animierte GIFs** und **mehrseitige TIFFs** importieren nur ihr erstes Bild bzw. ihre erste Seite
- **TIFF**-Dateien speichern meist ihre Druckauflösung, die die physische Größe bestimmt
- Bilder ohne Auflösung werden mit 96 DPI importiert

---

## Verwandte Seiten

- [Dateien importieren](importing) - Wie jedes Format importiert wird
- [Exportieren](exporting) - G-Code-Exportoptionen

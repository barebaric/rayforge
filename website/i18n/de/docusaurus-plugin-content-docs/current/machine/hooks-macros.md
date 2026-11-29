# Makros & Hooks

Rayforge bietet zwei leistungsstarke Automatisierungsfunktionen zur Anpassung deines Workflows:
**Makros** und **Hooks**. Beide ermöglichen das Einfügen von benutzerdefiniertem G-Code in deine
Jobs, dienen jedoch unterschiedlichen Zwecken.

![Hooks & Makros Einstellungen](/screenshots/machine-settings-hooks-macros.webp)

---

## Übersicht

| Funktion   | Zweck                             | Auslöser                    | Anwendungsfall                                            |
| ---------- | --------------------------------- | --------------------------- | --------------------------------------------------------- |
| **Makros** | Wiederverwendbare G-Code-Snippets | Manuelle Ausführung         | Schnelle Befehle, Testmuster, benutzerdefinierte Routinen |
| **Hooks**  | Automatische G-Code-Einschleusung | Job-Lebenszyklus-Ereignisse | Startsequenzen, Workflow-Wechsel, Aufräumen               |

---

## Makros

Makros sind **benannte, wiederverwendbare G-Code-Skripte**, die du jederzeit manuell ausführen
kannst.

### Wofür sind Makros?

Häufige Makro-Anwendungsfälle:

- **Maschine referenzieren** - Schnell `$H` senden
- **Arbeits-Offsets setzen** - G54/G55-Positionen speichern und abrufen
- **Luftunterstützung steuern** - Luftunterstützung ein/aus schalten
- **Fokustest** - Ein schnelles Fokustest-Muster ausführen
- **Benutzerdefinierte Werkzeugwechsel** - Für Multi-Laser-Setups
- **Notfall-Routinen** - Schnelles Herunterfahren oder Alarm löschen
- **Material-Tasten** - Autofokus oder Höhenmessung

### Ein Makro erstellen

1. **Maschineneinstellungen öffnen:**
   - Navigiere zu **Einstellungen → Maschine → Makros**

2. **Ein neues Makro hinzufügen:**
   - Klicke auf die **"+"**-Taste
   - Gib einen beschreibenden Namen ein (z.B. "Maschine referenzieren", "Luftunterstützung
     aktivieren")

3. **Schreibe deinen G-Code:**
   - Jede Zeile ist ein separater G-Code-Befehl
   - Kommentare beginnen mit `;` oder `(`
   - Variablen können verwendet werden (siehe Variablensubstitution unten)
   - Benutze die Werkzeugleiste über dem Editor, um einen Variablen-Platzhalter oder eine
     `@include(...)`-Referenz auf ein anderes Makro einzufügen

![Makro-Editor](/screenshots/machine-settings-hooks-macros-editor.webp)

Das Variablen-Platzhalter-Popover listet alle Variablen auf, die im aktuellen Kontext verfügbar
sind:

![Variablen-Platzhalter](/screenshots/machine-settings-hooks-macros-editor-variables.webp)

4. **Speichere das Makro**

5. **Führe das Makro aus:**
   - Klicke in der Makroliste auf das Makro
   - Oder weise eine Tastenkombination zu (falls unterstützt)

### Beispiel-Makros

#### Einfach: Maschine referenzieren

**Name:** Maschine referenzieren **Code:**

```gcode
$H
; Wartet auf Abschluss des Referenzierens
```

**Verwendung:** Die Maschine schnell referenzieren, bevor du mit der Arbeit beginnst.

---

#### Mittel: Arbeits-Offset setzen

**Name:** G54 auf aktuelle Position setzen **Code:**

```gcode
G10 L20 P1 X0 Y0
; Setzt G54 Arbeitskoordinatensystem-Ursprung auf aktuelle Position
```

**Verwendung:** Markiere die aktuelle Laserposition als Job-Ursprung.

---

#### Erweitert: Fokus-Test-Raster

**Name:** 9-Punkt-Fokustest **Code:**

```gcode
; 9-Punkt-Raster zum Finden des optimalen Fokus
G21  ; Millimeter
G90  ; Absolute Positionierung
G0 X10 Y10
M3 S1000
G4 P0.1
M5
G0 X20 Y10
M3 S1000
G4 P0.1
M5
; ... (Wiederholung für verbleibende Punkte)
```

**Verwendung:** Teste schnell den Fokus an verschiedenen Positionen auf dem Bett.

---

## Hooks

Hooks sind **automatische G-Code-Einschleusungen**, die durch bestimmte Ereignisse während der
Jobausführung ausgelöst werden.

### Hook-Auslöser

Rayforge unterstützt diese Hook-Auslöser:

| Auslöser            | Wann es ausgeführt wird                     | Häufige Verwendungen                        |
| ------------------- | ------------------------------------------- | ------------------------------------------- |
| **Ebenen-Start**    | Vor dem ersten Workflow eines Setup-Laufs   | Werkzeugwechsel, WCS prüfen, Kommentare     |
| **Ebenen-Ende**     | Nach dem letzten Workflow eines Setup-Laufs | Fortschrittsbenachrichtigung, Pause         |
| **Workflow-Start**  | Vor der Verarbeitung jedes Workflows        | Leistung anpassen, Kommentare               |
| **Workflow-Ende**   | Nach der Verarbeitung jedes Workflows       | Fortschrittsbenachrichtigung, Pause         |
| **Werkstück-Start** | Vor der Verarbeitung jedes Werkstücks       | Teilenummerierung, Ausrichtungsmarkierungen |
| **Werkstück-Ende**  | Nach der Verarbeitung jedes Werkstücks      | Abkühlen, Inspektionspause                  |

Eine **Ebene** ist ein zusammenhängender Lauf von Workflows, die sich ein Setup teilen (Rohmaterial,
Werkstückplatzierung, WCS, Rotation). Ebenen-Hooks laufen einmal um diesen Lauf herum;
Workflow-Hooks laufen für jeden Workflow. Siehe [Workflows und Setups](../features/multi-layer.md)
für die Gruppierung durch Setups.

<!-- prettier-ignore-start -->
:::note[Job-Level G-Code]
Job-Start und -Ende G-Code wird über die Präambel- und
Postscript-Einstellungen des Dialekts konfiguriert, nicht über Hooks. Siehe
[G-Code-Einstellungen](gcode) für Details.
:::
<!-- prettier-ignore-end -->

### Einen Hook erstellen

1. **Maschineneinstellungen öffnen:**
   - Navigiere zu **Einstellungen → Maschine → Hooks**

2. **Einen Auslöser wählen:**
   - Wähle das Ereignis, bei dem dieser Hook ausgeführt werden soll

3. **Schreibe deinen G-Code:**
   - Hook-Code wird am Auslöserpunkt eingeschoben
   - Verwende Variablen für dynamische Werte (siehe unten)

4. **Aktivieren/Deaktivieren:**
   - Schalte Hooks ein/aus, ohne sie zu löschen

### Beispiel-Hooks

#### Ebenen-Start: Kommentar hinzufügen

**Auslöser:** Ebenen-Start **Code:**

```gcode
; Starte Setup-Lauf: {layer.name}
```

**Zweck:** Macht G-Code besser lesbar zum Debuggen.

---

#### Workflow-Start: Kommentar hinzufügen

**Auslöser:** Workflow-Start **Code:**

```gcode
; Setup {layer.name}: Workflow {workflow.name}
```

**Zweck:** Trennt die Workflows eines Setup-Laufs im G-Code.

---

#### Werkstück-Start: Teilenummerierung

**Auslöser:** Werkstück-Start **Code:**

```gcode
; Teil: {workpiece.name}
; Zähler: {workpiece.counter}
```

**Zweck:** Fortschritt in Multi-Teil-Jobs verfolgen.

---

### Hook-Ausführungsreihenfolge

Für einen Job mit zwei Setup-Läufen (Ebenen); der erste enthält zwei Workflows, der zweite einen:

```
  [Ebenen-Start Hook] (Ebene 1)
    [Workflow-Start Hook] (Schneiden)
      [Werkstück-Start Hook] (Werkstück 1)
         ... Werkstück 1 G-Code ...
      [Werkstück-Ende Hook] (Werkstück 1)
      [Werkstück-Start Hook] (Werkstück 2)
         ... Werkstück 2 G-Code ...
      [Werkstück-Ende Hook] (Werkstück 2)
    [Workflow-Ende Hook] (Schneiden)
    [Workflow-Start Hook] (Gravieren)
      [Werkstück-Start Hook] (Werkstück 1)
         ... Werkstück 1 G-Code ...
      [Werkstück-Ende Hook] (Werkstück 1)
    [Workflow-Ende Hook] (Gravieren)
  [Ebenen-Ende Hook] (Ebene 1)
  [Ebenen-Start Hook] (Ebene 2)
    [Workflow-Start Hook] (Schneiden)
      [Werkstück-Start Hook] (Werkstück 3)
         ... Werkstück 3 G-Code ...
      [Werkstück-Ende Hook] (Werkstück 3)
    [Workflow-Ende Hook] (Schneiden)
  [Ebenen-Ende Hook] (Ebene 2)
```

---

## Variablensubstitution

Sowohl Makros als auch Hooks unterstützen **Variablensubstitution**, um dynamische Werte einzufügen.

### Verfügbare Variablen

Variablen verwenden die `{name}`-Syntax mit Punktpfaden und werden während der G-Code-Generierung
ersetzt. Namen, die Rayforge nicht kennt, bleiben in der Ausgabe unverändert, sodass ein Tippfehler
im erzeugten G-Code sichtbar ist.

**Job-Level-Variablen:**

| Variable           | Beschreibung                          | Beispielwert |
| ------------------ | ------------------------------------- | ------------ |
| `{doc.name}`       | Name des aktuellen Dokuments          | "test-job"   |
| `{counter}`        | Auftragszählerwert für diesen Auftrag | 7            |
| `{job.counter}`    | Alias für `{counter}`                 | 7            |
| `{job.extents[0]}` | Minimales X des gesamten Auftrags     | -50.0        |
| `{job.extents[1]}` | Minimales Y des gesamten Auftrags     | -30.0        |
| `{job.extents[2]}` | Maximales X des gesamten Auftrags     | 50.0         |
| `{job.extents[3]}` | Maximales Y des gesamten Auftrags     | 30.0         |

**Setup- und Workflow-Variablen:**

| Variable          | Beschreibung                                  | Beispielwert      |
| ----------------- | --------------------------------------------- | ----------------- |
| `{layer.name}`    | Name des Setups, dessen Lauf verarbeitet wird | "Rotations-Setup" |
| `{workflow.name}` | Name des aktuellen Workflows                  | "Schneiden"       |
| `{wcs_offset[0]}` | X-Versatz des effektiven WCS des Workflows    | 10.0              |
| `{wcs_offset[1]}` | Y-Versatz des effektiven WCS des Workflows    | 0.0               |
| `{wcs_offset[2]}` | Z-Versatz des effektiven WCS des Workflows    | 0.0               |

**Werkstück-Level-Variablen:**

| Variable              | Beschreibung                            | Beispielwert |
| --------------------- | --------------------------------------- | ------------ |
| `{workpiece.name}`    | Name des Werkstücks                     | "Kreis 1"    |
| `{workpiece.counter}` | Auftragszählerwert für dieses Werkstück | 7            |
| `{workpiece.pos[0]}`  | X-Position des Werkstücks               | 10.0         |
| `{workpiece.pos[1]}`  | Y-Position des Werkstücks               | 20.0         |
| `{workpiece.size[0]}` | Breite des Werkstücks                   | 40.0         |
| `{workpiece.size[1]}` | Höhe des Werkstücks                     | 25.0         |

**Maschinen-Variablen:**

| Variable                    | Beschreibung                     | Beispielwert |
| --------------------------- | -------------------------------- | ------------ |
| `{machine.name}`            | Name des Maschinenprofils        | "Mein K40"   |
| `{machine.active_wcs}`      | Aktives Arbeitskoordinatensystem | "G54"        |
| `{machine.axis_extents[0]}` | Arbeitsbereich Breite (mm)       | 300          |
| `{machine.axis_extents[1]}` | Arbeitsbereich Höhe (mm)         | 200          |

### Beispiel: Fortschrittsbenachrichtigung

**Hook:** Workflow-Start **Code:**

```gcode
; ========================================
; Setup {layer.name}: {workflow.name}
; Job: {doc.name}
; ========================================
```

**Ergebnis im G-Code:**

```gcode
; ========================================
; Setup Schnitt-Setup: Schneiden
; Job: test-projekt
; ========================================
```

---

## Erweiterte Anwendungsfälle

### Multi-Werkzeug-Setup

Für Maschinen mit mehreren Lasern oder Werkzeugen:

**Hook:** Werkstück-Start **Code:**

```gcode
; Werkzeug für Werkstück {workpiece.name} wählen
T{tool_number}  ; Werkzeugwechsel-Befehl (falls unterstützt)
G4 P1           ; Auf Werkzeugwechsel warten
```

### Bedingte Pausen

Optionale Pausen für Inspektion hinzufügen:

**Hook:** Ebenen-Ende **Code:**

```gcode
; M0  ; Auskommentieren, um nach jeder Ebene zur Inspektion zu pausieren
```

### Luftunterstützung an Workflow-Grenzen

Workflow-Start und Workflow-Ende laufen für jeden Workflow, während Ebenen-Start und Ebenen-Ende
einmal um einen Setup-Lauf herum laufen. Verwende Workflow-Start und Workflow-Ende, wenn die
Luftunterstützung jedem Workflow folgen soll, zum Beispiel:

**Hook:** Workflow-Start **Code:**

```gcode
M8  ; Luftunterstützung EIN für diesen Workflow
```

**Hook:** Workflow-Ende **Code:**

```gcode
M9  ; Luftunterstützung AUS nach diesem Workflow
```

<!-- prettier-ignore-start -->
:::note[Ein Codeblock pro Auslöser]
Ein Hook-Auslöser hat einen Codeblock pro Maschinenprofil, daher läuft derselbe Workflow-Start-Code
für jeden Workflow. Verwende bedingten G-Code deiner Firmware oder ein separates Maschinenprofil,
wenn der Code sich zwischen Workflows unterscheiden muss.
:::
<!-- prettier-ignore-end -->

---

## Sicherheitsüberlegungen

<!-- prettier-ignore-start -->
:::danger[Vor Produktion testen]
Teste Makros und Hooks immer im **Simulationsmodus** oder mit
**deaktiviertem Laser**, bevor du echte Jobs ausführst. Falsch konfigurierter G-Code kann:

- Die Maschine gegen Grenzen krachen lassen
- Den Laser unerwartet feuern
- Material oder Ausrüstung beschädigen
:::
<!-- prettier-ignore-end -->

**Sicherheits-Checkliste:**

- [ ] Makros enthalten Vorschub-Grenzen (`F`-Parameter)
- [ ] Makros überprüfen Positionsgrenzen
- [ ] In Simulation oder mit deaktiviertem Laser getestet

---

## Verwandte Seiten

- [Geräteeinstellungen](device) - GRBL-Befehlsreferenz
- [G-Code-Dialekte](../reference/gcode-dialects.md) - G-Code-Kompatibilität
- [Allgemeine Einstellungen](general) - Maschinenkonfiguration
- [Workflows und Setups](../features/multi-layer.md) - Hooks mit Workflows verwenden

## Jobzähler-Variablen

Zusätzlich zu den Variablen oben stehen der Jobzähler und der Zähler des aktuellen Werkstücks zur
Verfügung:

| Variable              | Beschreibung                            | Beispielwert |
| --------------------- | --------------------------------------- | ------------ |
| `{counter}`           | Zählerwert, mit dem der Auftrag beginnt | 7            |
| `{workpiece.counter}` | Zählerwert für das aktuelle Werkstück   | 7            |

Formatangaben funktionieren auch: `{counter:04d}` ergibt `0007`. Siehe
[Jobzähler](../features/job-counter.md).

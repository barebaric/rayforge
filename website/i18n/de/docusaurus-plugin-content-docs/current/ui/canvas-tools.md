# Canvas-Werkzeuge

Die Canvas bietet einen umfassenden Satz von Werkzeugen zum Bearbeiten von Designs, Messen und
Vorbereiten deiner Laseraufträge.

## Auswahlwerkzeug

Objekte auf der Canvas auswählen, bewegen und transformieren.

**Verwendung:**

- Klicken um einzelnes Objekt auszuwählen
- <kbd>Strg</kbd> + Klicken um mehrere Objekte auszuwählen
- Ziehen um Auswahllrechteck zu erstellen
- Ausgewählte Objekte anklicken und ziehen um zu bewegen

**Modifikatortasten beim Ziehen:**

Das Halten von Modifikatortasten während des Ziehens ändert das Verhalten:

- <kbd>Strg</kbd> beim **Bewegen**: Rastet das Objekt am 5mm-Raster ein, was die präzise Ausrichtung
  erleichtert
- <kbd>Strg</kbd> beim **Drehen**: Rastet die Drehung in 5-Grad-Schritten ein für konsistente Winkel
- <kbd>Umschalt</kbd> beim **Skalieren**: Beschränkt die Proportionen (gleichmäßige Skalierung)
- <kbd>Strg</kbd> beim **Skalieren**: Skaliert vom Zentrum statt vom gegenüberliegenden Rand

**Transformations-Griffpunkte:**

- **Eck-Griffpunkte**: Proportional skalieren (<kbd>Umschalt</kbd> gedrückt halten für
  unproportionale Skalierung)
- **Kanten-Griffpunkte**: In eine Richtung skalieren
- **Drehungs-Griffpunkt**: Einmal auf ein ausgewähltes Objekt klicken um in den Drehmodus zu
  wechseln, dann ziehen um um den Mittelpunkt zu drehen

**Tastaturkürzel:**

- <kbd>Pfeiltasten</kbd>: Ausgewählte Objekte um 1 Einheit bewegen
- <kbd>Umschalt+Pfeiltasten</kbd>: Um 10 Einheiten bewegen
- <kbd>Strg+d</kbd>: Auswahl duplizieren

## Verschiebe-Werkzeug

Auf der Canvas navigieren ohne versehentlich Objekte zu bewegen.

**Verwendung:**

- Klicken und ziehen um zu verschieben
- Alternativ: <kbd>Leertaste</kbd> mit aktivem Werkzeug gedrückt halten und ziehen

## Zoom-Werkzeug

Auf bestimmte Bereiche deines Designs vergrößern.

**Verwendung:**

- Klicken um an Punkt zu vergrößern
- <kbd>Alt</kbd> + Klicken um zu verkleinern
- Klicken und ziehen um auf bestimmten Bereich zu vergrößern

**Kürzel:**

- <kbd>Strg+"+"</kbd>: Vergrößern
- <kbd>Strg+"-"</kbd>: Verkleinern
- <kbd>Strg+0</kbd>: Zoom zurücksetzen (an Fenster anpassen)
- Mausrad: An Cursorposition vergrößern/verkleinern

## Messwerkzeug

Distanzen und Winkel auf der Canvas messen.

**Verwendung:**

- Startpunkt anklicken
- Endpunkt anklicken um Messung abzuschließen
- Messung wird in aktuellen Einheiten angezeigt (mm oder Zoll)

**Funktionen:**

- Distanz zwischen zwei Punkten
- Winkel relativ zur Horizontalen
- Echtzeit-Vorschau während des Messens

## Ausrichtungswerkzeuge

Mehrere Objekte ausrichten und verteilen.

**Ausrichtungsoptionen:**

- Linke Kanten ausrichten
- Rechte Kanten ausrichten
- Obere Kanten ausrichten
- Untere Kanten ausrichten
- Horizontale Zentren ausrichten
- Vertikale Zentren ausrichten

**Verteilungsoptionen:**

- Horizontal verteilen
- Vertikal verteilen
- Gleicher Abstand

**Verwendung:**

1. Mehrere Objekte auswählen
2. Ausrichtungs-/Verteilungsoption aus Symbolleiste oder Bearbeiten-Menü wählen
3. Objekte werden sofort ausgerichtet/verteilt

## Raster und Einrasten

Präzise Positionierung mit Raster und Einrasten unterstützen.

**Raster:**

- Umschalten: Ansicht → Raster anzeigen (<kbd>Strg+g</kbd>)
- Abstand in Einstellungen konfigurieren
- Nur visuelle Hilfe (optionales Einrasten)

**Einrasten:**

- **Am Raster einrasten**: Objekte an Rasterpunkten ausrichten
- **An Objekten einrasten**: An Kanten anderer Objekte ausrichten
- **Am Ursprung einrasten**: An Maschinennullpunkt (0,0) ausrichten

Einrasten umschalten: Ansicht → Einrasten (<kbd>Strg+Umschalt+g</kbd>)

## Objekttransformation

Objekte für Präzision numerisch transformieren.

**Zugriff über Eigenschaften-Panel:**

- **Position (X, Y)**: Exakte Koordinaten
- **Größe (B, H)**: Exakte Abmessungen
- **Drehung**: Grad von Horizontaler
- **Skalierung**: Prozent der Originalgröße

## Boolesche Operationen

Formen kombinieren oder subtrahieren:

- **Vereinigung**: Überlappende Formen zusammenführen
- **Differenz**: Eine Form von einer anderen subtrahieren
- **Schnittmenge**: Nur überlappende Bereiche behalten
- **Ausschluss**: Überlappende Bereiche entfernen

**Verwendung:**

1. Zwei oder mehr Vektorobjekte auswählen
2. Boolesche Operation aus Bearbeiten-Menü wählen
3. Ergebnis ersetzt ausgewählte Objekte

## Tipps für effiziente Canvas-Nutzung

1. **Tastaturkürzel verwenden**: Viel schneller als Symbolleisten-Klicks
2. **Verschieben und Zoomen meistern**: Unverzichtbar für große oder detaillierte Designs
3. **Am Raster einrasten**: Beschleunigt Ausrichtung für rechteckige Layouts
4. **Zuerst messen**: Abmessungen verifizieren vor G-Code-Generierung
5. **Verwandte Objekte gruppieren**: Leichter zu bewegen und organisieren (<kbd>Strg+g</kbd> zum
   Gruppieren)

Die gestrichelte Umrandung eines Teils oder einer Gruppe wird nur angezeigt, während Sie mit der
Maus auf dem Objekt auf der Leinwand oder auf seiner Zeile im Baum „Teile“ stehen.

## Vektorbearbeitung

Doppelklicke auf ein importiertes Werkstück auf der Arbeitsfläche, um in den Vektorbearbeitungsmodus
zu wechseln. In diesem Modus kannst du einzelne Vektorsegmente des Werkstücks auswählen und löschen
sowie seine Knoten bearbeiten.

Klicke auf ein Segment, um es auszuwählen, oder ziehe einen Rahmen um mehrere Segmente. Die Knoten
der ausgewählten Kontur erscheinen als kleine Quadrate, die Anfasser ausgewählter Kurven als runde
Punkte:

- **Ziehe einen Knoten**, um ihn zu verschieben; die angrenzenden Kurvenanfasser bewegen sich mit.
  In einem geschlossenen Pfad sind Start- und Endknoten ein einziger Knoten.
- **Ziehe einen Anfasser**, um die Form einer Kurve zu ändern.
- Klicke auf einen Knoten und drücke <kbd>Entf</kbd>, um ihn zu entfernen; die Segmente auf beiden
  Seiten werden zu einem verbunden. Ist kein Knoten ausgewählt, entfernt <kbd>Entf</kbd> die
  ausgewählten Segmente.
- Zeige auf ein Segment und drücke <kbd>I</kbd>, um dort einen Knoten einzufügen.
- Drücke <kbd>C</kbd>, um die ausgewählten Segmente in Kurven umzuwandeln, oder zurück in gerade
  Linien, wenn sie bereits alle Kurven sind.

Jede Änderung lässt sich rückgängig machen. Skizzen werden stattdessen im Sketcher bearbeitet.

Um den Vektorbearbeitungsmodus zu verlassen, klicke außerhalb des Werkstücks oder drücke
<kbd>Escape</kbd>.

Um Lücken zu schließen, offene Teile zu verbinden, doppelte Pfade zu löschen oder ein Werkstück zu
zerlegen, verwende die Werkzeuge unter [Pfade bereinigen](../features/path-cleanup.md).

---

**Weiter**: [3D-Vorschau →](3d-preview)

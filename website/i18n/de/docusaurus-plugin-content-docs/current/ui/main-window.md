# Hauptfenster

Das Rayforge-Hauptfenster ist dein primärer Arbeitsbereich zum Erstellen und Verwalten von
Laseraufträgen.

## Fensterlayout

![Hauptfenster](/screenshots/main-standard.webp)

### 1. Menüleiste

Zugriff auf alle Rayforge-Funktionen durch organisierte Menüs:

- **Datei**: Öffnen, speichern, importieren, exportieren und zuletzt verwendete Dateien
- **Bearbeiten**: Rückgängig, wiederholen, kopieren, einfügen, Einstellungen
- **Ansicht**: Zoom, Raster, Lineale, Panels und Ansichtsmodi
- **Operationen**: Hinzufügen, bearbeiten und Operationen verwalten
- **Maschine**: Maschinen auswählen und verwalten; verbinden, jogen, referenzieren, Aufträge
  starten/stoppen
- **Hilfe**: Über, Spenden, Debug-Protokoll speichern

**Hilfe → Über** (auch <kbd>F1</kbd>) zeigt die App-Version, die Lizenz und Links zum Projekt. Die
Zeile **Sitzungsprotokoll-Ordner** öffnet den Ordner mit den Protokolldateien früherer Sitzungen in
deinem Dateibrowser. Das ist praktisch, wenn dich ein Maintainer nach dem Protokoll eines früheren
Laufs fragt.

![Über-Dialog](/screenshots/about-dialog.webp)

### 2. Symbolleiste

Schneller Zugriff auf häufig verwendete Steuerungen:

- **Maschinen-Dropdown**: Wähle deine Maschine, sieh den Verbindungsstatus und die geschätzte
  verbleibende Zeit während Aufträgen
- **WCS-Dropdown**: Das aktive Werkstückkoordinatensystem auswählen (G53-G59)
- **Simulation umschalten**: Simulationsmodus aktivieren/deaktivieren
- **Laser fokussieren**: Laserfokus-Modus umschalten
- **Auftragssteuerung**: Referenzieren, Einrahmen, Senden, Halten und Abbrechen

Das Maschinen-Dropdown zeigt den Verbindungsstatus und aktuellen Zustand (z.B. Bereit, Ausführung)
deiner Maschine direkt in der Symbolleiste an. Während der Auftragsausführung wird zusätzlich eine
geschätzte verbleibende Zeit angezeigt.

Das WCS-Dropdown ermöglicht dir, schnell zwischen Koordinatensystemen zu wechseln. Siehe
[Werkstückkoordinatensysteme](../general-info/coordinate-systems.md) für weitere Informationen.

Sichtbarkeits-Umschaltungen sind als Overlay-Schaltflächen direkt auf der Canvas verfügbar, sodass
sie immer griffbereit sind, während du arbeitest. Auf der 2D-Canvas schalten diese
Werkstück-Grundbilder, Halterungen, den Kamera-Feed (sofern eine Kamera aktiviert ist), Eilgänge und
No-Go-Zonen um. Die [3D-Ansicht](3d-preview) hat ihre eigenen Umschaltungen für das Werkstückbild,
das Maschinenmodell, das Raster, die Ops-Unterlage, das Material, Eilgänge und No-Go-Zonen. Die
No-Go-Zonen-Umschaltung erscheint nur, wenn für deine Maschine mindestens eine No-Go-Zone
konfiguriert ist.

### 3. Canvas

Der Hauptarbeitsbereich, in dem du:

- Designs importieren und anordnen
- Werkzeugwege voranschauen
- Objekte relativ zum Maschinennullpunkt positionieren
- Rahmen-Grenzen testen

**Canvas-Steuerung:**

- **Verschieben**: Mittelklick ziehen oder <kbd>Leertaste</kbd> + ziehen
- **Zoom**: Mausrad oder <kbd>Strg+"+"</kbd> / <kbd>Strg+"-"</kbd>
- **Ansicht zurücksetzen**: <kbd>Strg+0</kbd> oder Ansicht → Zoom zurücksetzen

### 4. Dokument-Seitenleiste

Die linke Seitenleiste zeigt einen Baum für das gesamte Dokument mit vier obersten Bereichen:

- **Material**: Alle Materialstücke im Dokument.
- **Teile**: Alle Teile und Gruppen im Dokument. Teile sind global und gehören zu keinem Setup.
- **Setups**: Maschinenkonfigurationen. Jedes Setup speichert sein WCS, die Rotations-Einstellungen
  und das Material, das es verarbeiten kann. Workflows verweisen auf ein Setup; Setups beeinflussen
  die Ausführungsreihenfolge nicht. Die Häkchen-Schaltfläche in einer Setup-Zeile macht dieses Setup
  zum aktiven Setup; Canvas und Rahmen folgen dessen Modus und WCS.
- **Operationen**: Alle Workflows in globaler Ausführungsreihenfolge, mit ihren Schritten und den
  Teilen, auf denen jeder Schritt arbeitet.

Jede Bereichsüberschrift zeigt die Anzahl der enthaltenen Elemente und eine **+**-Schaltfläche, die
die passende Art von Element direkt hinzufügt: Material, importierte Teile, ein Setup oder einen
Workflow. Doppelklicke auf ein Materialstück, um seine Eigenschaften zu bearbeiten; das Hinzufügen
eines Setups öffnet dessen Einstellungsdialog, und das Hinzufügen eines Workflows öffnet ebenfalls
dessen Einstellungsdialog. Ein Setup, das von einem Workflow verwendet wird, kann nicht gelöscht
werden; lösche zuerst den Workflow. Leere Bereiche zeigen statt untergeordneter Zeilen einen kurzen
Hinweis. Klicke auf eine Bereichsüberschrift, um sie ein- oder auszuklappen. Workflows und ihre
Schritte sind standardmäßig ausgeklappt, sodass die Teile, auf denen jeder Schritt arbeitet, sofort
sichtbar sind; klicke auf die Überschrift eines Workflows oder Schritts, um ihn ein- oder
auszuklappen. Ziehe ein Teil auf einen Workflow, um es allen Schritten dieses Workflows
hinzuzufügen, oder auf einen Schritt, um es nur dort hinzuzufügen. Ziehst du ein Teil, das bereits
zu einem Schritt gehört, auf einen anderen Schritt, wird es dorthin verschoben: auf ein Teil dieses
Schritts übernimmt es dessen Position, auf die Schrittüberschrift wird es am Ende angehängt. Ziehe
es auf ein anderes Teil derselben Liste, um die beiden umzusortieren, oder auf eine Gruppe, um es in
diese Gruppe zu legen. Eine Linie zeigt an, wo das Teil landet; ihre Einrückung verrät, in welche
Liste es kommt. Gruppen und Workflows lassen sich genauso ziehen, um sie umzusortieren. Klicke mit
der rechten Maustaste auf ein Teil, um es aus seinem Schritt zu entfernen oder aus dem Dokument zu
löschen. Klicke auf ein Teil, um es auszuwählen; mit <kbd>Umschalt</kbd>-Klick auf eine weitere
Zeile erweiterst du die Auswahl auf die Zeilen dazwischen, und mit <kbd>Strg</kbd>-Klick fügst du
eine Zeile hinzu oder entfernst sie. Mit <kbd>Strg</kbd>+<kbd>Umschalt</kbd>-Klick fügst du den
Bereich zur aktuellen Auswahl hinzu. Die Auswahl wird auf der Canvas und im Eigenschaftenbereich
gespiegelt, sodass mehrere Teile gemeinsam verschoben, ausgerichtet, verteilt oder gruppiert werden
können. Drücke <kbd>Leertaste</kbd>, während die Seitenleiste den Fokus hat, um die ausgewählten
Elemente ein- oder auszublenden. Das Ausblenden eines Teils oder einer Gruppe entfernt nur sein Bild
von der Canvas; die Werkzeugbahnen der Schritte, die es als Ziel haben, bleiben sichtbar. Jeder
Schritt speichert seine eigene Teileliste; ein Schritt ohne Teile läuft für keine Teile. Die Canvas
zeigt alle Teile und Materialstücke des Dokuments.

Ein Ziel eines Schritts kann auch eine Gruppe statt eines einzelnen Teils sein. Ziehst du eine
Gruppe auf einen Schritt oder einen Workflow, wird die Gruppe als ein Ziel zugewiesen und nicht in
ihre Teile zerlegt; eine spätere Umsortierung der Gruppe lässt die Zuweisung also bestehen. Die
Gruppe erscheint unter dem Schritt als eine Zeile mit der Anzahl der Teile, die sie umfasst; ihre
Teile werden dort nicht einzeln aufgeführt, denn die Zuweisung ist die Gruppe, und das Entfernen der
Zeile entfernt die ganze Gruppe aus diesem Schritt. Ein Ziel kann außerdem auf eine einzige
Quell-Ebene begrenzt sein; die Zeile zeigt dann, welche Ebene der Gruppe der Schritt ausführt, etwa
**block1** mit **Inside**, sodass ein Block ein Ziel für mehrere Operationen sein kann. Ein Teil
gilt als abgedeckt, wenn ein Schritt es direkt nennt oder wenn es in einer Gruppe liegt, die ein
Schritt als Ziel hat; daran entscheidet sich auf der Canvas und in der 3D-Vorschau, welcher Workflow
ein Teil einfärbt.

Workflows und Schritte sind beide eingefärbt, und die Farbe erscheint als Balken am rechten Rand der
Zeile. Neue Schritte bekommen eine Farbe, neue Workflows nicht: die Schritte tragen die Farbe, damit
sich zwei Operationen in einem Workflow ohne Einrichtung unterscheiden lassen. Die Farbe eines
Schritts hat für seinen Werkzeugweg Vorrang; ohne eigene nimmt er die seines Workflows, und ohne
beide gilt die Laserfarbe des aktiven Kopfs. Farbe setzen oder entfernen kannst du über das Farbfeld
und den Löschknopf in den Einstellungen eines Schritts oder eines Workflows. Solange nichts gesetzt
ist, zeigt das Farbfeld die Laserfarbe, in der der Werkzeugweg tatsächlich gezeichnet wird. Die
Einstellung **Betriebsfarben** entscheidet grundsätzlich, woher die Farben kommen: bei Laserkolben
werden Step- und Workflow-Farben ignoriert.

### 5. Elementeigenschaften

Das Panel auf der rechten Seite der Canvas zeigt die Eigenschaften des in der Seitenleiste
ausgewählten Elements. Wenn du im Bereich **Operationen** einen Workflow auswählst, listet das Panel
dessen Schritte auf. Jeder Schritt zeigt seinen Namen, eine Zusammenfassung (z.B. Leistung und
Geschwindigkeit) und einen **Aktiviert**-Schalter sowie Schaltflächen für Einstellungen und
Löschung. Verwende die **+**-Schaltfläche in der Titelzeile des Panels, um einen Schritt
hinzuzufügen. Schritte können per Drag-and-Drop neu angeordnet werden und werden von oben nach unten
ausgeführt. Die Workflow-Einstellungen-Schaltfläche öffnet einen Dialog mit Tabs für Name, Farbe,
Setup, Aktivierungsstatus, Schritte und Workflow-Nachbearbeitung.

#### Ausblenden und Deaktivieren

Die Augenschaltfläche und der Aktiviert-Schalter beantworten unterschiedliche Fragen:

- **Augenschaltfläche (Sichtbarkeit)** blendet ein Element aus der Canvas und der 3D-Vorschau aus.
  Bei einem Teil oder einer Gruppe wird nur das Teilbild ausgeblendet: Die Werkzeugbahnen der
  Schritte, die es als Ziel haben, bleiben auf der Canvas, sodass sich eine Operation ohne das Bild
  darunter prüfen lässt. Das Auge in der Overlay-Leiste der Canvas blendet alle Teilbilder auf
  einmal ein oder aus und lässt die einzelnen Augen unverändert. Ein ausgeblendeter Workflow, Teil
  oder Schritt wird weiterhin verarbeitet, und seine Werkzeugbahn erscheint weiterhin im
  G-Code-Viewer. Damit lässt sich eine Operation nach der anderen prüfen, ohne zu ändern, was die
  Maschine tut.
- **Aktiviert-Schalter** entscheidet, ob ein Element überhaupt Ausgabe erzeugt. Ein deaktivierter
  Schritt wird behandelt, als wäre er nicht vorhanden: seine Werkzeugbahn verschwindet aus dem Job
  und dem G-Code, und er wird nicht mehr gezeichnet, weil nichts mehr zu zeichnen ist. Ein
  deaktivierter Workflow wird vollständig übersprungen. Klicke mit der rechten Maustaste auf einen
  Schritt, um dieselbe Einstellung als **Schritt deaktivieren** zu erreichen.

Ein ausgeblendeter Schritt läuft weiter, ein deaktivierter nicht. Beides entfernt die Werkzeugbahn
aus der Canvas, daher wird der Name eines deaktivierten Schritts in der Seitenleiste gedimmt
dargestellt.

Für Stock gilt dieselbe Regel. Klicke mit der rechten Maustaste auf einen Stock, um **Stock
deaktivieren** zu wählen: ein ausgeblendeter Stock bleibt im Job modelliert und begrenzt weiterhin
den Bereich, auf den ein Zuschneide-Schritt zuschneidet, während ein deaktivierter in beidem fehlt.
Ausblenden ist der Weg, die Teile ohne das Stock-Rechteck im Weg zu betrachten.

![Workflow-Einstellungen](/screenshots/workflow-settings.webp)

Ein Klick auf die Einstellungen-Schaltfläche eines Schritts öffnet einen Dialog, in dem du den
Operationstyp, Laserleistung, Schnittgeschwindigkeit, Air Assist, Strahlbreite und
Nachbearbeitungsoptionen konfigurierst. Schieberegler-Werte sind bearbeitbar — klicke auf einen Wert
neben einem Schieberegler und gib die genaue Zahl ein, die du möchtest.

Wenn du stattdessen ein Werkstück, Material oder eine Gruppe auswählst, werden deren Eigenschaften
angezeigt, etwa Name und Position. Das Panel kann beiseitegeschoben werden, wenn es nicht benötigt
wird.

### 6. Unteres Panel

Das untere Panel bietet andockbare Tabs, die durch Ziehen neu angeordnet und in mehrere Spalten
aufgeteilt werden können. Die verfügbaren Tabs sind:

- **Assets**: Listet Rohmaterial und Skizzen in deinem Dokument auf.
- **Konsole**: Interaktives Terminal zum Senden von G-code und Überwachen der
  Maschinenkommunikation.
- **G-code-Viewer**: Zeigt den generierten G-code mit Syntaxhervorhebung an.
- **Steuerungen**: Jog-Steuerungen zur manuellen Positionierung und WCS-Verwaltung.
- **Laser**: Fokus- und Leistungssteuerung für den aktiven Laserkopf.

Die geschätzte Auftragszeit wird als Overlay in der unteren rechten Ecke der Canvas angezeigt.

Siehe [Unteres Panel](bottom-panel) für detaillierte Informationen.

## Fensterverwaltung

### Panels

Panels nach Bedarf anzeigen/verbergen:

- **Unteres Panel**: Ansicht → Unteres Panel (<kbd>Strg+l</kbd>)

### Vollbildmodus

Auf deine Arbeit fokussieren mit Vollbild:

- Aktivieren: <kbd>F11</kbd> oder Ansicht → Vollbild
- Beenden: <kbd>F11</kbd> oder <kbd>Esc</kbd>

## Anpassung

Passe die Oberfläche an in **Bearbeiten → Einstellungen**:

- **Design**: Hell, dunkel oder System
- **Einheiten**: Millimeter oder Zoll
- **Raster**: Anzeigen/verbergen und Rasterabstand konfigurieren
- **Lineale**: Lineale auf Canvas anzeigen/verbergen

---

**Verwandte Seiten:**

- [Werkstückkoordinatensysteme](../general-info/coordinate-systems.md) - WCS
- [Canvas-Werkzeuge](canvas-tools) - Werkzeuge zum Bearbeiten von Designs
- [Unteres Panel](bottom-panel) - Manuelle Maschinensteuerung, Status und Protokolle
- [3D-Vorschau](3d-preview) - Werkzeugwege in 3D visualisieren

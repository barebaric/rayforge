# Deinen Job einrahmen

Erfahre, wie du die Rahmen-Funktion verwendest, um deine Job-Grenzen vorauszuschauen und die
korrekte Ausrichtung vor dem Schneiden sicherzustellen.

## Übersicht

Das Einrahmen ermöglicht es dir, die genauen Grenzen deines Laserjobs vorauszuschauen, indem ein
Umriss mit dem Laser bei niedriger Leistung oder mit ausgeschaltetem Laser nachgezeichnet wird. Dies
hilft, die Positionierung zu verifizieren und kostspielige Fehler zu verhindern.

## Wann Einrahmen verwenden

- **Erstmalige Setups**: Material-Platzierung verifizieren
- **Präzises Positionieren**: Sicherstellen, dass Design in Material-Grenzen passt
- **Mehrere Jobs**: Ausrichtung vor jedem Lauf bestätigen
- **Teure Materialien**: Doppelt prüfen, bevor Schnitte gemacht werden

## Wie einrahmen

### Methode 1: Nur Umriss

Den Job-Grenzrahmen nachzeichnen, ohne den Laser einzuschalten:

1. **Dein Design laden** in Rayforge
2. **Material positionieren** auf dem Laserbett
3. **Auf die Rahmen-Taste klicken** in der Symbolleiste
4. **Den Laserkopf beobachten**, wie er das Begrenzungsrechteck nachzeichnet
5. **Positionierung verifizieren** und Material bei Bedarf anpassen

Die Rahmen-Taste ist eine geteilte Schaltfläche: Der Hauptteil wiederholt die zuletzt gewählte
Rahmenvariante, und der Pfeil öffnet ein Menü mit allen vier Varianten. **Rahmen** zeichnet das
Begrenzungsrechteck um den gebrannten Bereich nach. **Rahmen mit Overscan** zeichnet den
vollständigen Maschinenpfad einschließlich der Raster-Overscan-Margen mit null Leistung nach, die
dem Kopf Platz zum Beschleunigen geben. Alle vier Varianten stehen auch im Menü **Maschine** zur
Verfügung.

### Den Umriss einrahmen

**Umriss einrahmen** folgt dem konvexen Umriss des Designs statt seines Begrenzungsrechtecks: die
Form, die ein Gummiband um alles Geschnittene bilden würde. Verwende es für runde Untersetzer,
Baumscheiben und Reststücke, bei denen die Ecken des Rechtecks weit über das Material hinausragen,
lange bevor es das Design selbst tut. **Umriss mit Overscan einrahmen** wendet denselben Umriss auf
den vollständigen Maschinenpfad an.

Der Umriss folgt nur den Schnitten, nicht den Verfahrwegen. Gekrümmte Teile werden als kurze gerade
Strecken nachgezeichnet, die knapp außerhalb des Designs bleiben, sodass das gesamte Design immer
innerhalb des Rahmens liegt. Die Rahmen-Einstellungen unten gelten für alle vier Varianten.

### Methode 2: Niedrigleistungs-Vorschau

Einige Maschinen unterstützen Niederleistungs-Einrahmen mit sichtbarem Strahl:

1. **Niederleistungs-Modus aktivieren** in den Maschineneinstellungen
2. **Rahmen-Leistung einstellen** (typischerweise 1-5%)
3. **Rahmen-Operation ausführen**
4. **Den Umriss beobachten**, der auf der Materialoberfläche nachgezeichnet wird

<!-- prettier-ignore-start -->
:::warning[Überprüfe deine Maschine]
Nicht alle Laser unterstützen sicher das
Niederleistungs-Einrahmen. Konsultiere deine Maschinen-Dokumentation, bevor du diese Funktion
verwendest.
:::
<!-- prettier-ignore-end -->

## Rahmen-Einstellungen

Konfiguriere das Rahmen-Verhalten in den Laserkopf-Einstellungen deiner Maschine:

- **Rahmen-Geschwindigkeit**: Wie schnell sich der Laserkopf während des Einrahmens bewegt. Dies
  wird pro Laserkopf eingestellt, sodass du bei Maschinen mit mehreren Lasern unterschiedliche
  Geschwindigkeiten für jeden verwenden kannst.
- **Rahmen-Leistung**: Laserleistung während des Einrahmens (0 für aus, niedrig % für sichtbare
  Spur). Maschinen, die mit Strahl-aus-Bewegungen einrahmen, etwa Ruida und Epilog, ignorieren diese
  Einstellung.
- **Eck-Verweilzeit**: Eine kurze Pause an jeder Ecke des Rahmen-Umrisses. Dies gibt dir einen
  Moment, genau zu sehen, wo jede Ecke landet — besonders hilfreich bei höheren
  Rahmen-Geschwindigkeiten.
- **Wiederholungsanzahl**: Anzahl der Male, den Umriss nachzuzeichnen. Ein Wert größer als eins kann
  den Rahmen-Pfad leichter visuell verfolgbar machen.

Nicht jeder Treiber kann einrahmen. G-code-Controller zeichnen den Umriss mit der eingestellten
Geschwindigkeit und Leistung nach. Controller, die mit Strahl-aus-Bewegungen einrahmen, etwa Ruida
und Epilog, zeichnen dasselbe Polygon nach, ohne den Laser zu zünden. Treiber ohne
Rahmen-Unterstützung melden einen Fehler.

<!-- prettier-ignore-start -->
:::note[Maschinengesteuertes Einrahmen]
Manche Maschinen können den Job auch dann selbst einrahmen, wenn sie offline laufen (z. B. aus
einer G-code-Datei auf einer Speicherkarte). Rayforge kann die dafür benötigten Job-Maße in den
G-code einbetten. Siehe [G-code-Dialekte](../reference/gcode-dialects.md) für die verfügbaren
Platzhalter.
:::
<!-- prettier-ignore-end -->

## Rahmen-Ergebnisse verwenden

Nach dem Einrahmen kannst du:

- **Material-Position anpassen** falls nötig
- **Neu einrahmen** um neue Position zu verifizieren
- **Mit dem Job fortfahren** sobald zufrieden mit der Platzierung

## Tipps für effektives Einrahmen

- **Ecken markieren**: Kleine Klebebandstücke an Ecken als Referenz platzieren
- **Spielraum überprüfen**: Sicherstellen, dass ausreichend Platz um dein Design ist
- **Ausrichtung verifizieren**: Bestätigen, dass Material richtig orientiert ist
- **Schnittbreite berücksichtigen**: Denke daran, dass Schnitte etwas breiter sein werden als
  Umrisse

## Mit Kamera einrahmen

Wenn deine Maschine Kamera-Unterstützung hat, kannst du:

1. **Kamerabild erfassen** der Material-Platzierung
2. **Design überlagern** auf Kameraansicht
3. **Position virtuell anpassen** vor dem Einrahmen
4. **Einrahmen zur Bestätigung** der physischen Ausrichtung

Siehe [Kamera-Integration](../machine/camera.md) für Details.

## Fehlerbehebung

**Rahmen stimmt nicht mit Design überein**: Job-Ursprung und Koordinatensystem-Einstellungen
überprüfen

**Laser feuert während des Einrahmens**: Rahmen-Leistung deaktivieren oder Maschineneinstellungen
überprüfen

**Rahmen zu schnell zum Sehen**: Rahmen-Geschwindigkeit in Einstellungen reduzieren

**Kopf erreicht Ecken nicht**: Verifiziere, dass Design innerhalb des Maschinen-Arbeitsbereichs ist

## Sicherheitshinweise

- **Maschine niemals unbeaufsichtigt lassen** während des Einrahmens
- **Verifiziere, dass Laser aus ist** bei Verwendung von Nullleistungs-Einrahmen
- **Hände frei halten** vom Laserkopf-Pfad
- **Auf Hindernisse achten**, die die Bewegung beeinträchtigen könnten

## Verwandte Themen

- [Werkstückpositionierung](workpiece-positioning) - Umfassender Positionierungsleitfaden
- [Kamera-Integration](../machine/camera.md)
- [Schnellstart-Anleitung](../getting-started/quick-start.md)

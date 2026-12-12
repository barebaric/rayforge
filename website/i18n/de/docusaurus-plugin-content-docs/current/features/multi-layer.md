---
description:
  "Organisiere ein Rayforge-Dokument in Teile, Setups und Workflows. Steuere die
  Ausführungsreihenfolge, die Maschinenkonfiguration und die Teile, auf denen jeder Schritt
  arbeitet."
---

# Workflows und Setups

![Dokument-Seitenleiste](/screenshots/main-standard.webp)

Rayforge organisiert ein Dokument in drei Arten von Elementen:

- **Teile** sind die Geometrie, die du importierst oder zeichnest. Sie sind dokumentglobal und
  gehören zu keinem Setup.
- **Setups** beschreiben eine physische Maschinenkonfiguration: das Arbeitskoordinatensystem, den
  Rotationsvorsatz, das Material und die Materialstücke, die es verarbeiten kann.
- **Workflows** sind geordnete Listen von Operationsschritten. Jeder Workflow verweist auf ein
  Setup, und jeder Schritt speichert die Teile, auf denen er arbeitet.

Die linke Seitenleiste listet alle in einem Baum auf. Das rechte Panel zeigt die Eigenschaften des
Elements, das in diesem Baum ausgewählt ist.

## Teile

Der Bereich **Teile** listet jedes Werkstück und jede Gruppe im Dokument. Beim Importieren einer
Datei wird deren Inhalt hier hinzugefügt. Die Position eines Teils ist unabhängig von seinem
Workflow und Setup, du kannst es also auf der Canvas verschieben, ohne die Operationseinstellungen
anzufassen.

Damit ein Schritt auf einem Teil läuft, weise das Teil dem Schritt zu. Jeder Schritt behält seine
eigene Teileliste, sodass ein Workflow einen Satz Teile gravieren und einen anderen schneiden kann:

- Ziehe ein Teil im Bereich **Operationen** auf einen Workflow, um es allen Schritten dieses
  Workflows hinzuzufügen.
- Ziehe ein Teil auf einen einzelnen Schritt, um es nur dort hinzuzufügen.
- Klicke mit der rechten Maustaste auf ein Teil im Baum und wähle **Aus Schritt entfernen**, um es
  aus dem Schritt zu nehmen, unter dem es aufgeführt ist, oder **Löschen**, um es aus dem Dokument
  zu entfernen.

Ein Schritt ohne Teile läuft nicht. Die Canvas zeigt immer alle Teile und Materialstücke des
Dokuments, unabhängig davon, welcher Workflow ausgewählt ist.

## Setups

Ein Setup ist eine physische Konfiguration der Maschine. Jedes Setup speichert:

- **Koordinatensystem (WCS)** — den Ursprung des Arbeitskoordinatensystems, den seine Workflows
  verwenden. Wenn ein Workflow läuft, schaltet die Maschine auf dieses WCS um. Lass es auf Standard,
  um dem in der Werkzeugleiste gewählten WCS zu folgen.
- **Rotationsvorsatz** — ob das Setup ein Rotationsmodul verwendet, welches Modul und den
  Objektdurchmesser. So mischst du flache und zylindrische Arbeit in einem Projekt.
- **Material** — das Material, das dem Materialstück des Setups zugewiesen ist.
- **Materialstücke** — die Materialstücke, die dieses Setup verarbeiten kann. Das Setup verweist auf
  Materialstücke, die im Dokument liegen.

Die Häkchen-Schaltfläche in einer Setup-Zeile macht dieses Setup zum **aktiven Setup**. Canvas,
Rahmen und 3D-Ansicht folgen Modus und WCS des aktiven Setups. Ein Setup, das von einem Workflow
verwendet wird, kann nicht gelöscht werden; lösche oder ändere zuerst diesen Workflow.

Setups beeinflussen die Ausführungsreihenfolge nicht. Sie wählen nur die Maschinenkonfiguration, die
ein Workflow verwendet.

## Workflows

Ein Workflow ist eine geordnete Liste von Schritten, die von oben nach unten läuft. Er trägt:

- **Name und Farbe** — die Farbe kennzeichnet seine Werkzeugwege auf der Canvas und im Baum.
- **Setup** — die Maschinenkonfiguration, mit der der Workflow läuft.
- **Aktiviert** — ob der Workflow Teil des erzeugten Auftrags ist. Ein deaktivierter Workflow wird
  im Baum durchgestrichen, von Canvas und Simulation ausgeblendet und sein G-code verworfen.
- **Sichtbarkeit** — ob seine Werkzeugwege auf der Canvas gezeichnet werden. Ein ausgeblendeter
  Workflow läuft trotzdem.
- **Schritte** — die Operationen in Ausführungsreihenfolge.
- **Nachbearbeitung** — Transformatoren, die auf den zusammengeführten Werkzeugweg des Workflows in
  Maschinenkoordinaten angewendet werden.

Der Bereich **Operationen** listet die Workflows in globaler Ausführungsreihenfolge. Ziehe einen
Workflow, um ihn in dieser Reihenfolge zu verschieben, und verwende das Kontextmenü, um ihn
umzubenennen, seine Einstellungen zu öffnen, ihn zu aktivieren oder zu deaktivieren oder ihn zu
löschen. Die **+**-Schaltfläche im Bereichskopf fügt einen Workflow mit der nächsten Farbe der
Palette hinzu; das Farbfeld daneben lässt dich zuerst eine eigene Farbe wählen.

### Workflow-Typen

Der Typ eines Workflows bestimmt, in welcher Reihenfolge die Maschine ihre Arbeit erledigt.
**Ausführungsreihenfolge** in den Workflow-Einstellungen bietet zwei Möglichkeiten:

- **Schritt für Schritt** — jeder Schritt läuft für die Teile, die er nennt, bevor der nächste
  beginnt. Das ist die Standardeinstellung und funktioniert wie bisher.
- **Teil für Teil** — jedes Teil wird fertiggestellt, bevor das nächste beginnt, indem die Schritte
  laufen, die es nennen.

Beide Typen halten die Ziele an den Schritten: jeder Schritt nennt seine eigenen Teile, sodass ein
Schritt drei Teile und der nächste ein einziges abdecken kann. Ein Ziel kann außerdem auf die
Quell-Ebene begrenzt sein, aus der es stammt. Ein Block, der auf mehreren Ebenen zeichnet, ist ein
einziges Ziel, und der Schritt jeder Ebene nennt den Block, führt dabei aber nur die Geometrie
dieser Ebene aus; die Zielzeile zeigt diese Begrenzung an. Die Wahl von „Teil für Teil“ ändert nur
die Reihenfolge, in der die Schritte laufen: Jedes Teil durchläuft jeden Schritt, der es nennt, in
Schrittreihenfolge, bevor das nächste Teil beginnt.

Das Umwandeln eines Workflows in einen anderen Typ behält seine Schritte, Teile, Farbe, Setup und
Identität. Der Dialog warnt, wenn die Umwandlung die Gesamtausführungsreihenfolge ändert, und die
Umwandlung lässt sich in einem Schritt rückgängig machen.

### Workflow-Einstellungen

Wähle einen Workflow und öffne **Workflow-Einstellungen…** im Kontextmenü oder klicke auf die
Einstellungen-Schaltfläche im Panel „Elementeigenschaften“. Der Dialog hat zwei Tabs:

- **Workflow** — Name, Setup, Farbe, Aktivierungsstatus und die Schrittliste. Füge hier Schritte
  hinzu, ordne sie neu an, benenne sie um oder lösche sie, oder öffne die Einstellungen eines
  Schritts.
- **Nachbearbeitung** — die Transformatoren, die auf den zusammengeführten Werkzeugweg dieses
  Workflows angewendet werden.

![Workflow-Einstellungen](/screenshots/workflow-settings.webp)

Der Einstellungsdialog jedes Schritts enthält den Operationstyp, die Laserleistung, die
Geschwindigkeit, Air Assist, die Strahlbreite und die schrittbezogene Nachbearbeitung.
Schieberegler-Werte sind bearbeitbar: Klicke auf einen Wert neben einem Schieberegler und gib die
genaue Zahl ein.

## Import-Zuordnung

Der **Ebenenquelle**-Eintrag im Import-Dialog entscheidet, wonach die Importfunktion die Datei
aufteilt — nach den Ebenen der Datei, nach ihren Farben oder nach gar nichts — und das bestimmt die
Workflows. Die Teile behalten immer die Struktur, die die Datei hat.

Bei einer Ebenen- oder Farbquelle listet der Dialog diese Ebenen mit je einem Schalter auf. Eine
Quell-Ebene wird ein Schritt, sodass alle Teile einer Ebene zusammen laufen. Der Schritt ist nach
seiner Operation und seiner Ebene benannt, etwa **Kontur Inside**; bei einer Farbquelle nach der
Operation und der Farbe, etwa **Kontur #ff0000**. Ein wiederverwendeter Workflow behält seine
vorhandene Farbe.

**Workflow** entscheidet, wohin die Teile gehen: **Neuer Workflow** baut einen Workflow, dessen
Schritte den Quell-Ebenen der Datei folgen, und ein gewählter bestehender Workflow nimmt alle
importierten Teile auf.

Bei **Neuer Workflow** erscheint daneben die **Ausführungsreihenfolge**: **Ebene für Ebene** läuft
eine Ebene über die ganze Zeichnung, bevor die nächste beginnt, und **Teil für Teil** stellt jedes
Teil durch alle seine Ebenen fertig. Teil für Teil passt zu Dateien, die die Ebenen jedes Teils
zusammengruppieren, weil die Maschine dann ein Teil fertigstellt, statt jedes Teil einer Ebene
loszuschneiden, bevor irgendetwas graviert wird. Die Gruppen, die eine Datei selbst mitbringt,
bleiben in beiden Fällen erhalten und werden beim Neuladen wieder zugeordnet.

## Den Typ eines Workflows ändern

**Ausführungsreihenfolge** in den Workflow-Einstellungen ändert, wie ein bestehender Workflow seine
Arbeit ausführt. Die Umwandlung fragt nach, wenn sie die Gesamtausführungsreihenfolge ändert, und
ein Rückgängig stellt den alten Typ wieder her.

## Ausführungsreihenfolge und Hooks

Workflows laufen in der Reihenfolge, die im Bereich **Operationen** angezeigt wird. Ein
**Ebenen-Start**-Hook läuft vor dem ersten Workflow eines zusammenhängenden Laufs, der sich ein
Setup teilt, und **Ebenen-Ende** läuft nach dem letzten Workflow dieses Laufs. **Workflow-Start**
und **Workflow-Ende** laufen um jeden Workflow herum. Siehe
[Makros & Hooks](../machine/hooks-macros.md) für die Auslöser und ihre Variablen.

## Ältere Projekte migrieren

Dokumente, die von einer älteren Rayforge-Version gespeichert wurden, werden beim Öffnen
umgewandelt. Jede alte Ebene wird zu einem Setup, ihre Workflows wandern auf die Dokumentebene, und
jeder Schritt behält die Teile der Ebene, aus der er stammt. Die alte aktive Ebene wird zum aktiven
Setup. Das umgewandelte Dokument wird im aktuellen Schema gespeichert; ein Dokument, das von einer
neueren Rayforge-Version geschrieben wurde, öffnet sich mit einer Warnung statt stillschweigend zu
scheitern.

## Verwandte Seiten

- [Hauptfenster](../ui/main-window.md) - Seitenleiste und Eigenschaftenpanel
- [Operationen](./operations/contour.md) - Operationstypen für Workflow-Schritte
- [Makros & Hooks](../machine/hooks-macros.md) - Workflow- und Ebenen-Auslöser
- [Rotationsmodus](../machine/rotary.md) - Rotation pro Setup
- [Koordinatensysteme](../general-info/coordinate-systems.md) - WCS pro Setup
- [3D-Vorschau](../ui/3d-preview.md) - Den Auftrag visualisieren

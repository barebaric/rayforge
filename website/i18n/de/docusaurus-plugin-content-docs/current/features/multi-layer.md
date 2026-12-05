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

### Workflow-Strukturen

Die Struktur eines Workflows bestimmt, in welcher Reihenfolge die Maschine ihre Arbeit erledigt.
**Ausführungsreihenfolge** in den Workflow-Einstellungen bietet vier Möglichkeiten:

- **Nach Schritt** — jeder Schritt läuft für die Teile, die er nennt, bevor der nächste beginnt. Das
  ist die Standardeinstellung und funktioniert wie bisher.
- **Nach Teil** — jedes Teil wird fertiggestellt, bevor das nächste beginnt, indem die Schritte
  laufen, die es nennen.
- **Nach Schritt, gemeinsame Teile** — eine Teileliste für den ganzen Workflow, und jeder Schritt
  läuft für alle Teile, bevor der nächste beginnt.
- **Nach Teil, gemeinsame Teile** — eine Teileliste für den ganzen Workflow, und jedes Teil läuft
  durch alle Schritte, bevor das nächste beginnt.

Die beiden gemeinsamen Strukturen halten eine einzige Teileliste am Workflow, sodass das Bearbeiten
der Teile eines Schritts die Liste für alle Schritte ändert. Die beiden anderen lassen jeden Schritt
seine eigenen Teile nennen, sodass ein Schritt drei Teile und der nächste ein einziges abdecken
kann. Wähle die Struktur, die zu deiner Arbeit passt: Teile einer Zeichnung mit gemeinsamen
Arbeitsgängen passen zu einer gemeinsamen Liste, Teile mit je eigenen Arbeitsgängen zu Teilen pro
Schritt.

Das Umwandeln eines Workflows in eine andere Struktur behält seine Schritte, Teile, Farbe, Setup und
Identität. Der Dialog warnt, wenn die Umwandlung ändert, wofür ein Schritt läuft, und die Umwandlung
lässt sich in einem Schritt rückgängig machen.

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

Beim Importieren einer Vektordatei mit benannten Ebenen bietet der Import-Dialog vier Wege, die
Quell-Ebenen in Workflows zu überführen:

- **Ein Workflow** — ein einziger Workflow, dessen Schritte die Quell-Ebenen sind, ein Schritt pro
  Ebene, Gravur-Ebenen zuerst. Dies ist die Standardeinstellung.
- **Bestehenden zuordnen** — die Quell-Ebenen nach Position bestehenden Workflows zuordnen. Die
  erste Quell-Ebene geht in den ersten Workflow, die zweite in den zweiten, und so weiter.
- **Ein Workflow pro Ebene** — für jede Quell-Ebene einen Workflow erstellen.
- **Abflachen** — alles in einen Workflow mit einem einzigen Werkstück importieren.

Bei **Ein Workflow** erscheint daneben die **Ausführungsreihenfolge**: **Ebene für Ebene** läuft
eine Ebene über die ganze Zeichnung, bevor die nächste beginnt, und **Teil für Teil** stellt jedes
Teil durch alle seine Ebenen fertig. Teil für Teil passt zu Dateien, die die Ebenen jedes Teils
zusammengruppieren, weil die Maschine dann ein Teil fertigstellt, statt jedes Teil einer Ebene
loszuschneiden, bevor irgendetwas graviert wird.

Die anderen Auswahlmöglichkeiten listen die Quell-Ebenen mit je einem Schalter auf. Alle Teile einer
Quell-Ebene bleiben im selben Workflow. Ein wiederverwendeter Workflow behält seine Farbe.

Aktiviere **Importierte Ebenen gruppieren** im Dialog, um alle importierten Teile in eine Gruppe zu
packen. Die Gruppe lässt sich als Einheit verschieben, skalieren, ausrichten und spiegeln, und beim
Aufheben der Gruppierung bleibt jedes Teil auf seinem Workflow. Das ist unabhängig von den Gruppen,
die eine Datei selbst mitbringt; diese bleiben als verschachtelte Gruppen erhalten und werden beim
Neuladen der Datei wieder zugeordnet.

## Die Struktur eines Workflows ändern

**Ausführungsreihenfolge** in den Workflow-Einstellungen ändert, wie ein bestehender Workflow seine
Arbeit ausführt. Die Umwandlung fragt nach, wenn sie ändert, wofür ein Schritt läuft, und ein
Rückgängig stellt die alte Struktur wieder her.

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

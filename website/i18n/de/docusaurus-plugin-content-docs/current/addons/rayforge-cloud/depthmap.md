---
description:
  "Verwandle ein Foto in eine Graustufen-Tiefenkarte für die Gravur mit variabler Leistung."
---

# Depthmap

Der Depthmap-Dienst verwandelt ein Foto in eine Graustufen-Höhenkarte, die mit variabler
Laserleistung graviert werden kann. Helle und dunkle Bereiche des Ergebnisses steuern, wie tief das
Material graviert wird.

![Der Dialog „Tiefenkarte erzeugen“](/screenshots/addon-cloud-depthmap.webp)

## Vorbereitung

- Aktiviere **Rayforge Cloud** unter **Einstellungen – Addons**.
- Importiere das Foto, das du umwandeln möchtest.
- Wähle genau eine Komponente auf der Zeichenfläche aus.

Eine separate API-Schlüssel-Einrichtung ist nicht nötig: Die erste Umwandlung stellt automatisch
einen kostenlosen Schlüssel aus.

## Foto umwandeln

1. Wähle die Bildkomponente auf der Zeichenfläche aus.
2. Öffne **Werkzeuge – Tiefenkarte erzeugen...**
3. Passe die Umwandlungseinstellungen rechts an.
4. Klicke auf **Vorschau**, um die Umwandlung auszuführen und das Ergebnis zu prüfen.
5. Klicke auf **Zum Dokument hinzufügen**, um das Ergebnis zu behalten.

Bestehende Bildbearbeitungen wie Invertieren oder Anpassen werden auf die Quelle angewendet, bevor
sie an den Dienst gesendet wird. Die neue Komponente behält die physische Größe der Quelle und wird
in einem Undo-Schritt daneben platziert.

## Einstellungen

- **Relief verstärken** hebt Oberflächendetails hervor. Schalte es aus, um den ursprünglichen
  Tiefenbereich des Modells zu behalten; das ist flacher, aber streng originalgetreu.
- **Invertieren** macht helle Bereiche zu den tiefsten Schnitten.
- **Verstärkungsstärke** steuert, wie viel Relief angehoben wird. Höhere Werte heben auch mehr
  Rauschen an.
- **Auflösung** ist die Pixelzahl, mit der das Modell arbeitet. Höhere Werte erhalten feinere
  Details und dauern länger.

## Grenzen und Lizenz

Der Dialog zeigt an, wie viele Umwandlungen heute noch verfügbar sind. Die kostenlose Stufe ist
begrenzt; ein Lizenzschlüssel in den
[Rayforge-Cloud-Anbietereinstellungen](../../application-settings/ai-provider.md) beansprucht die
kostenpflichtige Stufe und erhöht das Limit. Ein kalter Start kann eine Weile dauern, weil der
Server das Tiefenmodell beim ersten Einsatz lädt.

# Änderungen einreichen

Dieser Leitfaden behandelt den Prozess für das Einreichen von Code-Verbesserungen zu Rayforge.

## Einen Feature-Branch erstellen

Erstelle einen beschreibenden Branch für deine Änderungen:

```bash
git checkout -b feature/ihr-feature-name
# oder
git checkout -b fix/issue-nummer-beschreibung
```

## Änderungen vornehmen

- Folge dem bestehenden Code-Stil und Konventionen
- Schreibe saubere, fokussierte Commits mit klaren Nachrichten
- Füge Tests für neue Funktionalität hinzu
- Aktualisiere Dokumentation nach Bedarf

## Änderungen testen

Führe die vollständige Test-Suite aus, um sicherzustellen, dass nichts kaputt ist:

```bash
# Alle Tests und Linting ausführen
pixi run test
pixi run lint
```

## Mit Upstream synchronisieren

Bevor du einen Pull-Request erstellst, synchronisiere mit dem Upstream-Repository:

```bash
# Die neuesten Änderungen abrufen
git fetch upstream

# Deinen Branch auf dem neuesten Main rebasen
git rebase upstream/main
```

## Einen Pull-Request einreichen

1. Pushe deinen Branch zu deinem Fork:

   ```bash
   git push origin feature/ihr-feature-name
   ```

2. Erstelle einen Pull-Request auf GitHub und fülle die Pull-Request-Vorlage aus:
   - Eine klare Überschrift und eine Beschreibung der Änderung und des Problems, das sie löst
   - Warum du deinen konkreten Architektur-Ansatz gewählt hast und welche Alternativen du verworfen
     hast
   - Die genauen Schritte, mit denen du die Änderung lokal getestet hast
   - Referenz auf verwandte Issues
   - Screenshots, wenn die Änderung die UI betrifft
   - Jede Checkbox der Checkliste in der Vorlage angekreuzt

<!-- prettier-ignore-start -->
:::warning[Vorlage wird erzwungen]
Pull-Requests, die die Vorlage nicht ausfüllen, erhalten einen Kommentar von einem Bot mit den
fehlenden Angaben. Wird die Beschreibung nicht innerhalb von 30 Minuten korrigiert, schließt der Bot
den Pull-Request. Sobald die Beschreibung den Vorgaben entspricht, wird der Pull-Request automatisch
wieder geöffnet.
:::
<!-- prettier-ignore-end -->

## Code-Review-Prozess

- Alle Pull-Requests erfordern Review vor dem Mergen
- Gehe zeitnah auf Feedback ein und mache angeforderte Änderungen
- Halte die Diskussion fokussiert und konstruktiv

## Merge-Anforderungen

Pull-Requests werden gemergt, wenn sie:

- [ ] Alle automatisierten Tests bestehen
- [ ] Dem Code-Stil des Projekts folgen
- [ ] Appropriate Tests für neue Funktionalität enthalten
- [ ] Dokumentations-Updates haben, falls erforderlich
- [ ] Von mindestens einem Maintainer genehmigt sind

## KI-unterstützter Code

Wir begrüßen die Nutzung von KI-Werkzeugen beim Schreiben von Code. Du musst nicht jede Sprache
beherrschen, die im Projekt verwendet wird; KI-Werkzeuge können dir helfen, Code zu lesen und zu
prüfen, den du nicht selbst geschrieben hast. Du bleibst jedoch für das verantwortlich, was du
einreichst: Verstehe, was die Änderung bewirkt und warum sie zur Architektur des Projekts passt, und
sei bereit, sie und deine Tests zu erklären.

KI-generierter Code führt oft subtile Bugs, architektonische Diskrepanzen und Sicherheitslücken ein.
Pull-Requests, die wie rohe, unüberprüfte KI-Ausgaben wirken, werden geschlossen, um die Zeit der
Maintainer zu respektieren.

## Zusätzliche Richtlinien

### Commit-Nachrichten

Verwende klare, beschreibende Commit-Nachrichten:

- Beginne mit einem Großbuchstaben
- Halte die erste Zeile unter 50 Zeichen
- Verwende den Imperativ ("Feature hinzufügen" nicht "Feature hinzugefügt")
- Füge bei Bedarf mehr Details im Body hinzu

### Kleine, fokussierte Änderungen

Halte Pull-Requests auf ein einzelnes Feature oder einen Fix fokussiert. Große Änderungen sollten in
kleinere, logische Teile zerlegt werden.

<!-- prettier-ignore-start -->
:::tip[Erst besprechen]
Für größere Änderungen öffne zuerst ein
[Issue](https://github.com/rayforge-org/rayforge/issues), um deinen Ansatz zu besprechen, bevor du
erhebliche Zeit investierst.
:::
<!-- prettier-ignore-end -->

<!-- prettier-ignore-start -->
:::note[Hilfe benötigt?]
Wenn du unsicher über einen Teil des Beitragsprozesses bist, zögere nicht,
in einem Issue oder einer Diskussion um Hilfe zu fragen.
:::
<!-- prettier-ignore-end -->

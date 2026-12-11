---
description: "Stelle Fragen zu Rayforge – gestützt auf Quellcode und Dokumentation."
---

# Assistent

Der Assistent beantwortet Fragen zu Rayforge anhand des Quellcodes und der Websitedokumentation. Er
zeigt die Quellen jeder Antwort an und kann den Code vor der Antwort recherchieren.

![Der Ask-Rayforge-Assistent im unteren Bereich](/screenshots/addon-cloud-assistant.webp)

## Vorbereitung

- Aktiviere **Rayforge Cloud** unter **Einstellungen – Addons**.
- Die erste Frage stellt automatisch einen kostenlosen API-Schlüssel aus.
- Ein Lizenzschlüssel auf der
  [Rayforge-Cloud-Einstellungsseite](../../application-settings/addons.md) erhöht das serverseitige
  Limit.

## Frage stellen

1. Öffne **Werkzeuge – Ask Rayforge...** oder wähle **Assistent** im unteren Bereich.
2. Gib deine Frage ein und drücke **Senden**.
3. Lies die Antwort und klicke auf einen Quellenlink, um die zitierte Datei zu öffnen.
4. Mit der Löschen-Schaltfläche oben rechts beginnst du ein neues Gespräch.

Der Assistent kennt Rayforge selbst, nicht den Inhalt deines aktuellen Dokuments oder deiner
Auswahl. Er antwortet aus dem synchronisierten Haupt-Quellcode und zeigt den Quell-Commit in der
Transkript-Fußzeile an.

## Grenzen

Die kostenlose Stufe ist begrenzt. Die Transkript-Fußzeile zeigt die heutige Nutzung; ein
Lizenzschlüssel auf der Rayforge-Cloud-Einstellungsseite erhöht das Limit.

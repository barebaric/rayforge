---
description: "Verbinde Rayforge mit den gehosteten Diensten von Rayforge Cloud."
---

# Rayforge Cloud

Rayforge Cloud verbindet Rayforge mit gehosteten Diensten. Das Addon ist ein generischer Konnektor:
Jeder Dienst ist eigenständig, und weitere Dienste erscheinen hier, sobald sie verfügbar sind.

## Dienste

- [Depthmap](depthmap.md) – verwandelt ein Foto in eine Graustufen-Höhenkarte für die Gravur mit
  variabler Leistung.
- [Assistent](assistant.md) – beantwortet Fragen zu Rayforge-Funktionen, Einstellungen und
  Arbeitsabläufen.
- [Fehlerberichte](issues.md) – sendet einen Fehlerbericht und optional ein Debug-Paket. Geplant.
- [Datenschutz](privacy.md) – welche Daten Rayforge Cloud erhält und wie sie verwendet werden.

## Einrichtung

Aktiviere **Rayforge Cloud** unter **Einstellungen – Addons**. Ein Konto ist nicht nötig: Die erste
Dienstanfrage richtet Rayforge Cloud automatisch ein und stellt einen kostenlosen API-Schlüssel aus.

Ein Lizenzschlüssel in den [Rayforge-Cloud-Einstellungen](../../application-settings/addons.md)
beansprucht die kostenpflichtige Stufe und erhöht die serverseitigen Limits. Der Server prüft den
Schlüssel; Rayforge speichert ihn nur in der nur für den Besitzer lesbaren Einstellungsdatei des
Addons.

## Server

Standardmäßig verwendet das Addon den Rayforge-Cloud-Server unter `https://ai.barebaric.com`. Eine
selbst gehostete Instanz lässt sich über die Umgebungsvariable `RAYFORGE_CLOUD_URL` oder die
Server-URL konfigurieren.

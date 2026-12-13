---
description: "Welche Daten Rayforge Cloud erhält und wie sie verwendet werden."
---

# Datenschutzerklärung

Rayforge Cloud wird für das Rayforge-Projekt von Samuel Abels betrieben.

## Welche Daten Rayforge Cloud erhält

### Assistent

Wenn du dem Assistenten eine Frage stellst, sendet Rayforge:

- deine Nachricht und die letzten Nachrichten des aktuellen Gesprächs
- deine Rayforge-Version
- deine Anwendungskonfiguration und das aktuelle Maschinenprofil
- die letzten 100 Protokollmeldungen

Rayforge entfernt bekannte API-Schlüssel, Lizenzschlüssel, Passwörter, Tokens und ähnliche
Geheimnisse vor dem Senden. Das Entfernen kann nicht garantieren, dass jeder vertrauliche Wert
gefunden wird. Protokollmeldungen und Konfiguration können dennoch Dateinamen, Gerätedetails oder
andere Informationen über deine Einrichtung enthalten. Schreibe keine persönlichen oder
vertraulichen Informationen in eine Nachricht.

Der Assistent erhält weder dein aktuelles Projekt noch den Inhalt deiner Zeichnung. Der Server
speichert keinen Gesprächsverlauf; er verwendet die Nachrichten der jeweiligen Anfrage für die
Antwort und zählt nur die Anfragen für dein Tageslimit.

Der Server kann außerdem abgeleitete Informationen zu einer Anfrage speichern, etwa ob die Frage auf
einen Fehler oder eine Lücke in der Dokumentation hinweist. Abgeleitete Informationen können auch
dann aufbewahrt werden, wenn die ursprüngliche Nachricht nicht gespeichert wird.

### Depthmap

Wenn du eine Depthmap erzeugst, sendet Rayforge das ausgewählte Bild an den Server. Der Server
liefert die erzeugte Höhenkarte zurück und zählt die Anfrage für dein Tageslimit.

### Fehlerberichte

Wenn du einen Fehler meldest, sendet Rayforge die eingegebene Beschreibung, eine optionale
E-Mail-Adresse, deine Rayforge-Version und den im Dialog angezeigten Debug-Dump. Der Debug-Dump
enthält die Anwendungskonfiguration, Maschinenprofile, System- und Abhängigkeitsinformationen, das
Protokoll der aktuellen Sitzung und Informationen zur Geräteerkennung. Standardmäßig ist das
aktuelle Projekt nicht enthalten; wenn du **Aktuelles Projekt einschließen** aktivierst, wird die
Projektdatei hinzugefügt.

Der Debug-Archiv wird auf dem Rayforge-Cloud-Server gespeichert und im Issue verlinkt.

Fehlerberichte werden als GitHub-Issues im
[Rayforge-Repository](https://github.com/rayforge-org/rayforge/issues) veröffentlicht. Alles, was du in
die Beschreibung oder den Debug-Dump aufnimmst, wird damit öffentlich.

## Wie die Daten verwendet werden

Die Daten werden verwendet, um deine Frage zu beantworten, das angeforderte Bild zu erzeugen, den
gewünschten Fehlerbericht zu erstellen, Nutzungslimits durchzusetzen und Probleme zu untersuchen.
Assistentennachrichten und Fehlerberichte können – auch mit KI-Werkzeugen – ausgewertet werden, um
künftige Rayforge-Versionen zu verbessern.

## Dienstleister

Der öffentliche Rayforge-Cloud-Dienst läuft auf einer für das Rayforge-Projekt betriebenen
Infrastruktur. Fehlerberichte werden von GitHub gespeichert und öffentlich veröffentlicht. Rayforge
Cloud verkauft keine personenbezogenen Daten und verwendet sie nicht für Werbung.

## Deine Möglichkeiten

Du kannst die Dienste jederzeit nicht mehr verwenden und das Addon unter **Einstellungen – Addons**
deaktivieren. Ein deaktiviertes Addon stellt keine Anfragen mehr. Die Löschung eines Fehlerberichts
kannst du über das [Rayforge-Repository](https://github.com/rayforge-org/rayforge/issues) anfragen.

## Änderungen

Diese Erklärung kann bei Änderungen der Dienste aktualisiert werden. Die aktuelle Fassung steht
immer auf dieser Seite.

Diese Übersetzung dient nur der Information; maßgeblich ist die englische Fassung.

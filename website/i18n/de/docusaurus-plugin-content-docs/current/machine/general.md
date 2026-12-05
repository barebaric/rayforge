---
description:
  "Allgemeine Maschineneinstellungen in Rayforge konfigurieren — Maschinennamen festlegen, Treiber
  auswählen und Geschwindigkeiten sowie Beschleunigung einstellen."
---

# Allgemeine Einstellungen

Die Seite „Allgemein" in den Maschineneinstellungen enthält den Maschinennamen, die Treiberauswahl
und Verbindungseinstellungen sowie die Geschwindigkeitsparameter.

![Allgemeine Einstellungen](/screenshots/machine-settings-general.webp)

## Maschinenname

Gib deiner Maschine einen beschreibenden Namen. Das hilft, die Maschine im Auswahldropdown zu
erkennen, wenn du mehrere Maschinen konfiguriert hast.

## Treiber

Wähle den Treiber aus, der zum Controller deiner Maschine passt. Der Treiber übernimmt die
Kommunikation zwischen Rayforge und der Hardware.

GRBL-Geräte können über USB/Serial oder über das Netzwerk verbunden werden:

- **GRBL (USB/Serial)** — Pufferzählender Treiber mit Deadlock-Erkennung und
  Stall-Wiederherstellung. Sein GRBL-Protokollstack läuft in Rust. Für die meisten GRBL-Geräte
  empfohlen
- **GRBL (USB/Serial — compatibility mode)** — Ping-Pong-Protokoll-Treiber. Sendet eine Zeile,
  wartet auf "ok", sendet die nächste. Keine Pufferverwaltung, keine Deadlock-Erkennung. Nur nötig,
  wenn der Standardtreiber falsche Alarme oder Kommunikationsfehler auslöst
- **GRBL (Bluetooth)** — Bluetooth-Classic-SPP/RFCOMM-Verbindung für im Betriebssystem gekoppelte
  Controller
- **grblHAL (Telnet)** — Raw-TCP/Telnet-Verbindung für vernetzte grblHAL-Controller und für die
  Telnet-Bridge von ESP3D
- **FluidNC / ESP3D (Web API)** — HTTP/WebSocket-Treiber für FluidNC- und ESP3D-v3-Controller, mit
  Datei-Upload und Unterstützung für Geräteeinstellungen

xTool-Maschinen im WLAN nutzen eigene experimentelle Treiber; siehe [xTool über WLAN](xtool) für
D1/D1 Pro und M2.

Ruida-basierte Controller werden vom Treiber **Ruida RPA** unterstützt, der sich direkt über USB
oder UDP verbindet oder per TUI-RPC über den Ruida Protocol Analyzer. Sein USB-Feld bietet eine
Auswahl verbundener Geräte mit VID:PID-Abgleich, und er beachtet die Power-Mode-Einstellung jedes
Schritts — Dynamic aktiviert die Leistungsskalierung des Controllers, Constant deaktiviert sie. Das
Leistungsverhalten wird über die Treiberoptionen **Power Scaling**, **VECTOR power floor** und
**IMAGE power bias** abgestimmt: Power Scaling erhöht die ausgegebene Mindestleistung, wenn die
Schnittgeschwindigkeit des Workflows sinkt, der Vector Power Floor gleicht Nachbrennen an den Enden
von Linien aus, und der Image Bias gleicht CO2-Röhren aus, die bei sehr geringer Leistung nicht
zünden.

### Epilog

Epilog-Laser mit Ethernet-Anschluss (Zing 16, Zing 24/6030, Helix 18 und Helix 24) verwenden den
Treiber **Epilog Zing** oder **Epilog Helix**. Aufträge werden als Epilog-Druckaufträge kodiert und
in die Druckwarteschlange der Maschine übertragen; gestartet werden sie in der Auftragsliste des
Lasers. Der Treiber fragt die IP-Adresse, den Druckport (standardmäßig 515), den Namen der
Druckwarteschlange (standardmäßig leer; nur setzen, wenn Ihr Druckserver einen Namen verlangt), ein
optionales Präfix für den Auftragsnamen, eine Autofokus-Option, die Rasterauflösung (Zing: 100–1000
DPI; Helix: 75–1200 DPI) und die Vektorfrequenz (10–5000 Hz) ab.

Das Druckprotokoll bietet keine Fernsteuerung, daher kann Rayforge diese Maschinen nicht
referenzieren, verfahren, ihren Status abfragen oder den Kopf bewegen; Fokus und Luftunterstützung
werden am Laser eingestellt. Der Hardware-Autofokus kann in den Treiberoptionen aktiviert werden.
Die Auftragssprache adressiert stets eine Seite mit Ursprung oben links, daher ist der
Koordinatenursprung fest auf **Oben links** gesetzt. **Senden** überträgt den Auftrag, **Rahmen**
überträgt einen Rahmenauftrag mit ausgeschaltetem Strahl, den Sie genauso starten. Die Maschine
meldet während des Empfangs nichts, daher zeigt der Maschinenstatus in der Kopfzeile beim Hochladen
**Auftrag wird übertragen…** an, und eine Benachrichtigung bestätigt, sobald der Laser den Auftrag
angenommen hat – starten Sie ihn in dessen Auftragsliste. Die Geschwindigkeit wird in die
prozentuale Skala der Maschine umgerechnet: Rayforge verwendet 6000 mm/min als 100-%-Referenz, 600
mm/min entsprechen also 10 %. Gravierungen per Dithering und Schwellenwert werden als native
1-Bit-Rasterzeilen gesendet; leistungsmodulierte (Graustufen-)Gravierungen nutzen den
Punktleistungsmodus der Maschine. Rundaufträge werden nicht unterstützt.

### Serieller Port binden

Statt eines Gerätepfads (z. B. `/dev/ttyUSB0` oder `COM3`) akzeptiert das Feld für den seriellen
Port auch eine USB-`VID:PID`-Kennung wie `0403:6001`. Wenn eine Maschine per VID:PID gebunden ist,
folgt die automatische Wiederverbindung ihrem neuen Port, nachdem das Betriebssystem die USB-Geräte
neu aufzählt — z. B. nach einem Neustart oder beim Ab- und Wiederanstecken. Die VID:PID eines Geräts
findest du in der Ausgabe von `lsusb` (Linux) oder im Geräte-Manager unter Hardware-IDs (Windows).

Nach der Auswahl eines Treibers werden verbindungsspezifische Einstellungen unter der Auswahl
angezeigt (z. B. serieller Port, Baudrate). Diese variieren je nach gewähltem Treiber.

### Eigene Baudraten

Die Baudraten-Auswahl listet gängige Werte auf, akzeptiert aber jeden Wert zwischen 300 und 4000000
Bit pro Sekunde. Wähle **Benutzerdefiniert...** am Ende der Liste und gib die Rate deiner Firmware
ein — zum Beispiel `500000`. Eine konfigurierte eigene Rate bleibt in der Auswahl sichtbar.

<!-- prettier-ignore-start -->
:::tip
Ein Fehlerbanner oben auf der Seite warnt dich, wenn der Treiber nicht konfiguriert ist oder
ein Problem auftritt.
:::
<!-- prettier-ignore-end -->

## Geschwindigkeiten & Beschleunigung

Diese Einstellungen steuern die maximalen Geschwindigkeiten und die Beschleunigung. Sie werden für
die Arbeitszeit­schätzung und die Pfadoptimierung verwendet.

### Maximale Eilganggeschwindigkeit

Die maximale Geschwindigkeit für schnelle (nicht schneidende) Bewegungen, wenn der Laser aus ist und
der Kopf zu einer neuen Position fährt.

- **Typischer Bereich**: 2000–5000 mm/min
- **Hinweis**: Die tatsächliche Geschwindigkeit wird auch durch deine Firmware-Einstellungen
  begrenzt. Dieses Feld ist deaktiviert, wenn der gewählte G-Code-Dialekt keine Angabe der
  Eilganggeschwindigkeit unterstützt.

### Maximale Schnittgeschwindigkeit

Die maximale Geschwindigkeit, die beim Schneiden oder Gravieren erlaubt ist.

- **Typischer Bereich**: 500–2000 mm/min
- **Hinweis**: Einzelne Operationen können niedrigere Geschwindigkeiten verwenden

### Beschleunigung

Die Rate, mit der die Maschine beschleunigt und abbremst. Wird für Zeitschätzungen und zur
Berechnung des Standard-Overscan-Abstands verwendet.

- **Typischer Bereich**: 500–2000 mm/s²
- **Hinweis**: Muss mit den Firmware-Beschleunigungseinstellungen übereinstimmen oder niedriger sein

<!-- prettier-ignore-start -->
:::tip
Beginne mit konservativen Geschwindigkeitswerten und steigere sie schrittweise. Beobachte
deine Maschine auf Zahnriemensprünge, Motorblockaden oder Positionsverlust.
:::
<!-- prettier-ignore-end -->

## Maschinenprofil exportieren

Klicke auf das Teilen-Symbol in der Kopfzeile des Einstellungsdialogs, um die aktuelle
Maschinenkonfiguration zu exportieren. Wähle einen Ordner zum Speichern. Es wird eine ZIP-Datei
erstellt, die die Maschineneinstellungen und den G-Code-Dialekt enthält. Diese kann mit anderen
Nutzern geteilt oder auf einem anderen System importiert werden.

## Siehe auch

- [Ersteinrichtung](../getting-started/first-time-setup.md) – Eine Maschine Schritt für Schritt mit
  dem Konfigurations-Assistenten erstellen
- [Hardware-Einstellungen](hardware) – Arbeitsflächenabmessungen und Achsenkonfiguration
- [Geräte-Einstellungen](device) – Firmware-Einstellungen auf dem Controller lesen und schreiben

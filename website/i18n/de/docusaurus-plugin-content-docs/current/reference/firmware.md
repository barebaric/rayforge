# Firmware-Kompatibilität

Diese Seite dokumentiert die Firmware-Kompatibilität für Laser-Controller, die mit Rayforge
verwendet werden.

## Übersicht

Rayforge ist primär für **GRBL-basierte Controller** konzipiert, bietet aber auch Unterstützung für
Marlin, Smoothieware und andere Firmware-Typen.

### Kompatibilitätsmatrix

| Firmware         | Version | Status                  | Treiber                                  | Hinweise                        |
| ---------------- | ------- | ----------------------- | ---------------------------------------- | ------------------------------- |
| **GRBL**         | 1.1+    | Vollständig unterstützt | GRBL (USB/Serial) (+ compatibility mode) | Empfohlen                       |
| **GRBL**         | 1.1+    | Experimentell           | GRBL (Bluetooth)                         | Gekoppelte Bluetooth-SPP-Geräte |
| **grblHAL**      | 2023+   | Kompatibel              | GRBL (USB/Serial) / grblHAL (Telnet)     | Moderner GRBL-Fork              |
| **GRBL**         | 0.9     | Eingeschränkt           | GRBL (USB/Serial)                        | Älter, kann Probleme haben      |
| **FluidNC**      | Alle    | Kompatibel              | FluidNC / ESP3D (Web API)                | ESP32-basiert                   |
| **Smoothieware** | Alle    | Kompatibel              | SmoothieDriver (Telnet)                  | Netzwerkbasiert                 |
| **Marlin**       | 2.0+    | Kompatibel              | Marlin Serial                            | Laser-Modus erforderlich        |
| **ESP3D**        | Alle    | Kompatibel              | grblHAL (Telnet) / Web API               | v2: Telnet, v3: Web API         |
| **OctoPrint**    | Alle    | Kompatibel              | OctoPrint                                | Siehe Hinweise unten            |
| **ForgeFIRM**    | Alle    | Experimentell           | ForgeFIRM (Job-Upload)                   | Glowforge; HTTPS-API            |
| **Epilog**       | Alle    | Kompatibel              | Epilog Zing / Epilog Helix               | Ethernet-Druckwarteschlange     |
| **Andere**       | -       | Nicht unterstützt       | -                                        | Support anfordern               |

---

## GRBL-Firmware

**Status:** Vollständig unterstützt **Versionen:** 1.1+ **Treiber:** GRBL (USB/Serial) (+
compatibility mode)

### GRBL 1.1 (Empfohlen)

**Was ist GRBL 1.1?**

GRBL 1.1 ist die häufigste Firmware für Hobby-CNC- und Lasermaschinen. Veröffentlicht 2017, ist sie
stabil, gut dokumentiert und weit verbreitet.

**Von Rayforge unterstützte Funktionen:**

- Serielle Kommunikation (USB)
- Echtzeit-Statusberichte
- Laser-Modus (M4 konstante Leistung)
- Einstellungen lesen/schreiben ($$, $X=Wert)
- Referenzfahrten ($H)
- Werkstückkoordinatensysteme (G54)
- Jogging-Befehle ($J=)
- Vorschub-Override
- Software-Endschalter
- Hardware-Endschalter (Endschalter)

**Bekannte Einschränkungen:**

- Leistungsbereich: 0-1000 (S-Parameter)
- Keine Netzwerkverbindung (nur USB)
- Begrenzter Onboard-Speicher (kleiner G-Code-Puffer)

### GRBL-Version überprüfen

**Version abfragen:**

Verbinde sich mit deinem Controller und sende:

```
$I
```

**Beispielantworten:**

```
[VER:1.1h.20190825:]
[OPT:V,15,128]
```

- `1.1h` = GRBL-Version 1.1h
- Datum zeigt den Build an

### GRBL 0.9 (Älter)

**Status:** Eingeschränkte Unterstützung

GRBL 0.9 ist eine ältere Version mit einigen Kompatibilitätsproblemen:

**Unterschiede:**

- Anderes Statusbericht-Format
- Kein Laser-Modus (M4) – verwendet nur M3
- Weniger Einstellungen
- Andere Jogging-Syntax

**Wenn du GRBL 0.9 haben:**

1. **Upgrade auf GRBL 1.1** wenn möglich (empfohlen)
2. **M3 statt M4 verwenden** (weniger vorhersagbare Leistung)
3. **Gründlich testen** – einige Funktionen funktionieren möglicherweise nicht

**Upgrade-Anleitung:** Siehe [GRBL Wiki](https://github.com/gnea/grbl/wiki)

### GRBL (USB/Serial — compatibility mode) Treiber

Rayforge enthält einen zweiten seriellen GRBL-Treiber für Geräte, bei denen der standardmäßige
pufferzählende Treiber falsche Alarme oder Kommunikationsfehler verursacht.

**Funktionsweise:**

- Verwendet ein Ping-Pong-Protokoll: sende eine Zeile, warte auf "ok", sende die nächste
- Keine zeichenzählende Pufferverwaltung
- Keine Deadlock-Erkennung oder Stall-Wiederherstellung
- Einfacher und vorhersagbarer auf manchen Geräten

**Verwendung:**

- Dein Gerät erhält falsche Puffer-Stall-Alarme mit dem Standardtreiber
- Kommunikationsfehler treten zeitweise mit dem Standardtreiber auf
- Du hast ein Gerät mit ungewöhnlichem Puffer-Verhalten

**Nicht verwenden wenn:**

- Der standardmäßige GRBL (USB/Serial) Treiber bei dir zuverlässig funktioniert
- Der Simple Treiber hat keine Deadlock-Wiederherstellung und Jobs können bei verlorenen
  "ok"-Antworten ohne automatische Wiederherstellung stoppen

---

## GRBL (Bluetooth)-Treiber

**Status:** Experimentell **Firmware:** GRBL **Treiber:** GRBL (Bluetooth)

Der GRBL (Bluetooth)-Treiber verbindet Controller über das Bluetooth-Classic-Serial-Port-Profil
(SPP/RFCOMM), wie es viele ESP32-basierte Lasercontroller anbieten. Die Verbindung stellt das
Betriebssystem direkt her; eine `/dev/rfcomm*`-Brücke oder ein ausgehender COM-Port ist nicht nötig.

**GRBL (Bluetooth) verwenden:**

1. **Controller koppeln** in den Bluetooth-Einstellungen des Betriebssystems
2. **"GRBL (Bluetooth)"** in den Maschineneinstellungen auswählen
3. **Gerät auswählen** oder die Adresse manuell eingeben
4. **RFCOMM-Kanal 1 beibehalten**, sofern das Gerät keinen anderen Kanal verwendet

Linux, macOS und Windows werden unterstützt. Bluetooth Low Energy (BLE) wird nicht unterstützt.

## grblHAL

**Status:** Kompatibel **Versionen:** 2023+ **Treiber:** GRBL (USB/Serial), grblHAL (Telnet)

### Was ist grblHAL?

grblHAL ist ein moderner Fork von GRBL mit erweiterten Funktionen:

- Unterstützung für mehrere Controller-Hardware (STM32, ESP32 usw.)
- Ethernet/WiFi-Netzwerk
- SD-Karten-Unterstützung
- Mehr I/O-Pins
- Erweiterter Laser-Support

**Kompatibilität mit Rayforge:**

- **Vollständig kompatibel** – grblHAL behält das GRBL 1.1-Protokoll bei
- Alle GRBL-Funktionen funktionieren
- Netzwerk wird über den Treiber grblHAL (Telnet) unterstützt
- Statusberichte identisch zu GRBL

**Verwendung von grblHAL:**

1. Wähle "GRBL (USB/Serial)"-Treiber in Rayforge
2. Verbinde über USB-Seriell (genau wie GRBL)
3. Alle Funktionen funktionieren wie für GRBL dokumentiert

Für eine Netzwerkverbindung statt USB verwende den unten beschriebenen Treiber grblHAL (Telnet).

---

## grblHAL (Telnet)-Treiber

**Status:** Unterstützt **Firmware:** grblHAL, ESP3D und andere GRBL-Netzwerk-Controller
**Treiber:** grblHAL (Telnet)

### Über den grblHAL (Telnet)-Treiber

Der grblHAL (Telnet)-Treiber verbindet sich über eine Telnet-Schnittstelle über das Netzwerk mit
GRBL-basierten Controllern. Ideal für Platinen mit integriertem WiFi oder Ethernet — kein USB-Kabel
erforderlich.

grblHAL-Builds mit LWIP mDNS kündigen `_telnet._tcp` an, daher findet der Assistent sie sofort und
bestätigt jedes Board mit dem `$I`-Build-Info-Befehl, bevor es aufgelistet wird. Boards, deren
Firmware sich nicht per mDNS ankündigt, werden durch einen schmalen Subnetz-Scan (nur Telnet-Port,
begrenzte Parallelität und Timeout pro Host) mit derselben Bestätigung gefunden.

**Funktionen:**

- Netzwerkverbindung (Ethernet/WiFi)
- Kompatibel mit grblHAL- und ESP3D-basierten Platinen
- Gleiches GRBL-Protokoll wie der serielle Treiber

**Verwendung des grblHAL (Telnet)-Treibers:**

1. **Netzwerk konfigurieren** auf deinem Controller (WiFi oder Ethernet)
2. **"grblHAL (Telnet)"-Treiber auswählen** in den Maschineneinstellungen
3. **Hostnamen oder IP-Adresse und Port** deines Controllers eingeben
4. **Verbinden** — der Treiber kommuniziert über Telnet

**Voraussetzungen:**

- Netzwerkfähiger GRBL-kompatibler Controller (grblHAL, ESP3D usw.)
- Controller und Computer im selben Netzwerk
- Telnet-Schnittstelle auf dem Controller aktiviert

---

## FluidNC / ESP3D (Web API)-Treiber

**Status:** Unterstützt **Firmware:** FluidNC, ESP3D v3 **Treiber:** FluidNC / ESP3D (Web API)

### Über den Web-API-Treiber

Der Treiber FluidNC / ESP3D (Web API) spricht die HTTP/WebSocket-Schnittstelle des Controllers an —
dieselbe, die auch seine Weboberfläche nutzt. Gegenüber dem Telnet-Treiber bietet er zusätzlich
Datei-Upload sowie das Lesen und Schreiben von Geräteeinstellungen, und Rayforge erkennt FluidNC-
und ESP3D-v3-Geräte automatisch per mDNS.

**Verwendung des Web-API-Treibers:**

1. **Netzwerk konfigurieren** auf deinem Controller (WiFi oder Ethernet)
2. **"FluidNC / ESP3D (Web API)"-Treiber auswählen** in den Maschineneinstellungen
3. **Hostnamen oder IP-Adresse** und die HTTP/WebSocket-Ports eingeben (bei FluidNC sind beide
   normalerweise 80)
4. **Verbinden**

**Voraussetzungen:**

- FluidNC- oder ESP3D-v3-Firmware
- Controller und Computer im selben Netzwerk

---

## Smoothieware

**Treiber:** GRBL (USB/Serial) (Kompatibilitätsmodus)

### Kompatibilitätshinweise

Smoothieware verwendet eine andere G-Code-Syntax:

**Wichtige Unterschiede:**

| Funktion             | GRBL           | Smoothieware    |
| -------------------- | -------------- | --------------- |
| **Laser ein**        | `M4 S<Wert>`   | `M3 S<Wert>`    |
| **Leistungsbereich** | 0-1000         | 0.0-1.0 (Float) |
| **Status**           | `<...>`-Format | Anderes Format  |

**Smoothieware mit Rayforge verwenden:**

1. **Smoothieware-Dialekt auswählen** in Maschineneinstellungen > G-Code > Dialekt
2. **Mit geringer Leistung testen** zuerst
3. **Leistungsbereich überprüfen** entspricht deiner Konfiguration
4. **Kein Echtzeit-Status** – eingeschränktes Feedback

**Einschränkungen:**

- Statusberichte nicht vollständig kompatibel Leistungsskalierung kann abweichen
- Einstellungen ($$-Befehle) nicht unterstützt
- Ungetestet auf echter Hardware

**Empfehlung:** Verwende wenn möglich GRBL-kompatible Firmware.

---

## Marlin

**Versionen:** 2.0+ mit Laser-Unterstützung **Treiber:** Marlin Serial

### Marlin Serial Treiber

Rayforge enthält einen dedizierten MarlinSerialDriver, der über serielle (USB) Verbindung mit
Marlin-Firmware kommuniziert. Marlin 2.0+ kann Laser steuern, wenn richtig konfiguriert.

**Funktionen:**

- Serielle Kommunikation (USB)
- Marlin-Handshake-Protokoll (wartet auf "start"-Nachricht)
- G-code Streaming Zeile für Zeile mit `ok`-Bestätigung
- M114 Positionsabfrage
- Job-Ausführung mit granularer Fortschrittsberichterstattung
- Referenzieren (G28), Joggen, Bewegen, Werkzeugwechsel (T)
- WCS-Offset-Einstellung (G10 L2 P)
- Laserleistungssteuerung über den Marlin G-code-Dialekt
- Abbruch via M410 (Quick Stop)
- Auto-Konfiguration (Abfragen von M115, M211, M503)

**Anforderungen:**

1. **Marlin 2.0 oder später** Firmware
2. **Laser-Funktionen aktiviert:**
   ```cpp
   #define LASER_FEATURE
   #define LASER_POWER_INLINE
   ```
3. **Korrekter Leistungsbereich** konfiguriert:
   ```cpp
   #define SPEED_POWER_MAX 1000
   ```

**Marlin mit Rayforge verwenden:**

1. **"Marlin (Serial)"-Treiber** in den Maschineneinstellungen auswählen
2. **Serielle Schnittstelle** und Baudrate einstellen (typischerweise 115200)
3. **Marlin-Dialekt** in Maschineneinstellungen > G-Code > Dialekt auswählen
4. **Marlin** für den Laserbetrieb konfigurieren
5. **Leistungsbereich testen** (0-1000 oder 0-255)

**Einschränkungen:**

- Lesen/Schreiben von Einstellungen (wie GRBLs `$$`) nicht unterstützt
- Keine Netzwerkverbindung (nur USB)

---

## Firmware-Upgrade-Leitfaden

### Upgrade auf GRBL 1.1

**Warum upgraden?**

- Laser-Modus (M4) für konstante Leistung
- Bessere Statusberichte
- Zuverlässiger
- Bessere Rayforge-Unterstützung

**Wie man upgradet:**

1. **Identifiziere dein Controller-Board:**
   - Arduino Nano/Uno (ATmega328P)
   - Arduino Mega (ATmega2560)
   - Custom-Board

2. **GRBL 1.1 herunterladen:**
   - [GRBL Releases](https://github.com/gnea/grbl/releases)
   - Neueste 1.1-Version (1.1h empfohlen)

3. **Firmware flashen:**

   **Mit Arduino IDE:**

   ```
   1. Arduino IDE installieren
   2. GRBL-Sketch öffnen (grbl.ino)
   3. Korrektes Board und Port auswählen
   4. Hochladen
   ```

   **Mit avrdude:**

   ```bash
   avrdude -c arduino -p m328p -P /dev/ttyUSB0 \
           -U flash:w:grbl.hex:i
   ```

4. **GRBL konfigurieren:**
   - Über Seriell verbinden
   - `$$` senden um Einstellungen anzuzeigen
   - Für deine Maschine konfigurieren

### Backup vor Upgrade

**Einstellungen speichern:**

1. Mit Controller verbinden
2. `$$`-Befehl senden
3. Gesamte Einstellungsausgabe kopieren
4. In Datei speichern

**Nach dem Upgrade:**

- Einstellungen einzeln wiederherstellen: `$0=10`, `$1=25` usw.
- Oder Standards verwenden und neu konfigurieren

---

## Controller-Hardware

### Gängige Controller

| Board                   | Typische Firmware | Rayforge-Support |
| ----------------------- | ----------------- | ---------------- |
| **Arduino CNC Shield**  | GRBL 1.1          | Ausgezeichnet    |
| **MKS DLC32**           | grblHAL           | Ausgezeichnet    |
| **Ruida**               | Proprietär        | Experimentell    |
| **Epilog Zing / Helix** | Proprietär        | Stabil           |
| **OctoPrint (Pi)**      | Diverse           | Gut              |

### Empfohlene Controller

Für beste Rayforge-Kompatibilität:

1. **Arduino Nano + CNC Shield** (GRBL 1.1)
   - Günstig (~$10-20)
   - Einfach zu flashen
   - Gut dokumentiert

2. **MKS DLC32** (grblHAL)
   - Modern (ESP32-basiert)
   - WiFi-fähig
   - Aktive Entwicklung

3. **Custom GRBL-Boards**
   - Viele auf Marktplätzen verfügbar
   - Auf GRBL 1.1+-Support prüfen

---

## Firmware-Konfiguration

### GRBL-Einstellungen für Laser

**Wesentliche Einstellungen:**

```
$30=1000    ; Max. Spindel/Laser-Leistung (1000 = 100%)
$31=0       ; Min. Spindel/Laser-Leistung
$32=1       ; Laser-Modus aktiviert (1 = ein)
```

**Maschineneinstellungen:**

```
$100=80     ; X Schritte/mm (für deine Maschine kalibrieren)
$101=80     ; Y Schritte/mm
$110=3000   ; X max. Rate (mm/min)
$111=3000   ; Y max. Rate
$120=100    ; X Beschleunigung (mm/sek)
$121=100    ; Y Beschleunigung
$130=300    ; X max. Verfahrweg (mm)
$131=200    ; Y max. Verfahrweg (mm)
```

**Sicherheitseinstellungen:**

```
$20=1       ; Software-Endschalter aktiviert
$21=1       ; Hardware-Endschalter aktiviert (wenn du Endschalter haben)
$22=1       ; Referenzfahrt aktiviert
```

### Firmware testen

**Grundlegende Testsequenz:**

1. **Verbindungstest:**

   ```
   Senden: ?
   Erwartet: <Idle|...>
   ```

2. **Versionsprüfung:**

   ```
   Senden: $I
   Erwartet: [VER:1.1...]
   ```

3. **Einstellungsprüfung:**

   ```
   Senden: $$
   Erwartet: $0=..., $1=..., usw.
   ```

4. **Bewegungstest:**

   ```
   Senden: G91 G0 X10
   Erwartet: Maschine bewegt sich 10mm in X
   ```

5. **Lasertest (sehr geringe Leistung):**
   ```
   Senden: M4 S10
   Erwartet: Laser schaltet ein (dim)
   Senden: M5
   Erwartet: Laser schaltet aus
   ```

---

## Fehlerbehebung bei Firmware-Problemen

### Firmware antwortet nicht

**Symptome:**

- Keine Antwort auf Befehle
- Verbindung fehlgeschlagen
- Status wird nicht gemeldet

**Diagnose:**

1. **Baudrate prüfen:**
   - GRBL 1.1 Standard: 115200
   - GRBL 0.9: 9600
   - Beide versuchen

2. **USB-Kabel prüfen:**
   - Datenkabel, nicht nur Ladekabel
   - Mit bekannt funktionierendem Kabel ersetzen

3. **Port prüfen:**
   - Linux: `/dev/ttyUSB0` oder `/dev/ttyACM0`
   - Windows: COM3, COM4 usw.
   - Korrekter Port in Rayforge ausgewählt

4. **Mit Terminal testen:**
   - screen, minicom oder PuTTY verwenden
   - `?` senden und schauen, ob Sie eine Antwort erhalten

### Firmware-Abstürze

**Symptome:**

- Controller friert während des Auftrags ein
- Zufällige Verbindungsabbrüche
- Inkonsistentes Verhalten

**Mögliche Ursachen:**

1. **Pufferüberlauf** – G-Code-Datei zu komplex
2. **Elektrische Störungen** – Schlechte Erdung oder EMI
3. **Firmware-Bug** – Auf neueste Version upgraden
4. **Hardware-Problem** – Defekter Controller

**Lösungen:**

- Firmware auf neueste stabile Version upgraden
- G-Code vereinfachen (Präzision reduzieren, weniger Segmente)
- Ferritkerne am USB-Kabel anbringen
- Erdung und Kabelverlegung verbessern

### Falsche Firmware

**Symptome:**

- Befehle abgelehnt
- Unerwartetes Verhalten
- Fehlermeldungen

**Lösung:**

1. Firmware-Version abfragen: `$I`
2. Mit Rayforge-Erwartungen vergleichen
3. Upgrade durchführen oder korrekten Dialekt auswählen

---

## Ruida-Controller

Rayforge verbindet sich mit Ruida-basierten Controllern (z. B. RDC6442, RDC6445, Ruida R5) über den
Treiber **Ruida RPA**, der das native Protokoll des Controllers über USB oder UDP spricht oder per
TUI-RPC über den Ruida Protocol Analyzer. Die Geräteprofile Generic Ruida RPA und Monport MP-570 60W
CO2 bieten Ausgangspunkte für neue Maschinen.

**Funktionen:**

- USB- und UDP-Verbindung; sind beide konfiguriert, wechselt Rayforge automatisch zwischen ihnen,
  wenn Kabel angeschlossen oder getrennt werden
- Auftragsversand mit Positionsreporting, Jogging, Homing und Move to Position
- Framing fährt den Umriss des Jobs mit strahllosen absoluten Bewegungen ab und funktioniert so,
  ohne den Laser auszulösen
- Beachtet die Power-Mode-Einstellung jedes Schritts: Dynamic aktiviert die Leistungsskalierung des
  Controllers, Constant deaktiviert sie
- Serielle Ports lassen sich über eine USB-Geräteauswahl mit VID:PID-Abgleich binden, sodass die
  automatische Wiederverbindung der Maschine folgt, nachdem das Betriebssystem die USB-Geräte neu
  aufzählt

**Leistungsabstimmung:**

- **Power Scaling** — erhöht die ausgegebene Mindestleistung, wenn die Schnittgeschwindigkeit des
  Workflows sinkt
- **VECTOR power floor** — Mindestleistung für die Vektorschnitt-Kompensation während Beschleunigung
  und Verzögerung, reduziert Nachbrennen an den Enden von Linien
- **IMAGE power bias** — Leistung, die Raster-Scanzeilen hinzugerechnet wird, da CO2-Röhren bei sehr
  geringer Leistung nicht zünden

**Einschränkungen:**

- Experimentell — bisher an einem RDC6442S-Controller (Monport MP570 CO2) getestet
- Keine G-Code-Generierung; Ruida verwendet ein eigenes proprietäres Protokoll
- Rotary-Modus wird noch nicht unterstützt

---

## Epilog-Laser

Epilog-Laser mit einer Ethernet-Druckwarteschlange (Zing 16, Zing 24/6030, Helix 18 und Helix 24)
werden über den Treiber **Epilog Zing** oder **Epilog Helix** angebunden. Aufträge werden als
Epilog-Druckaufträge kodiert und über das LPD-Protokoll in die Druckwarteschlange der Maschine
hochgeladen; gestartet werden sie am Bedienfeld des Lasers. Rayforge kann diese Maschinen nicht
homen, joggen, ihren Status abfragen oder den Kopf bewegen; Fokus und Luftunterstützung werden am
Laser eingestellt.

Das Umranden lädt einen Auftrag mit einer Strahl-aus-Kontur hoch. Die Treiberoptionen umfassen die
Adresse und den Druckport der Maschine, einen optionalen Namen der Druckwarteschlange, ein
Auftragspräfix, den Hardware-Autofokus, die Rasterauflösung (Zing 100–1000 DPI, Helix 75–1200 DPI)
und die Vektorfrequenz. Siehe [Allgemeine Einstellungen](../machine/general.md#epilog) für die
Einzelheiten.

---

## OctoPrint

Rayforge enthält einen OctoPrint-Treiber, der G-Code direkt an einen OctoPrint-Server über das
Netzwerk sendet. Dies ist nützlich, wenn dein Laser mit einem Raspberry Pi oder einem anderen
Rechner mit OctoPrint verbunden ist.

**Funktionen:**

- WebSocket-Verbindung für Echtzeit-Statusaktualisierungen
- REST-Polling als Fallback, wenn WebSocket nicht verfügbar ist
- Automatische Wiederverbindung bei Verbindungsabbruch
- Job-Übermittlung mit automatischem Druckstart
- Jogging, Referenzfahrt und Pause/Fortsetzen-Steuerung
- „Zugang anfragen"-Flow für OctoPrint-Anwendungsschlüssel

**Verwendung des OctoPrint-Treibers:**

1. Wähle den Treiber „OctoPrint" in den Maschineneinstellungen
2. Gib den Hostnamen oder die IP-Adresse deines OctoPrint-Servers ein
3. Setze den Port (Standard: 80)
4. Klicke auf „Zugang anfragen", um einen API-Schlüssel über das Anwendungsschlüssel-System von
   OctoPrint zu erhalten
5. Verbinde — Rayforge stellt eine WebSocket-Verbindung her

**Einschränkungen:**

- Firmware-Einstellungen können nicht über OctoPrint gelesen oder geschrieben werden
- Messergebnisse werden von OctoPrint nicht gemeldet
- WCS-Versatz-Lesezugriff wird nicht unterstützt

---

## ForgeFIRM (Glowforge)

[ForgeFIRM](https://docs.forgefirm.org/) ist eine offene Firmware für Glowforge-Laser. Der Treiber
**ForgeFIRM (Job-Upload)** lädt jeden Auftrag vollständig über HTTPS in den Job-Runner der Maschine,
statt G-Code Zeile für Zeile zu streamen, sodass ein langsames Netzwerk einen Schnitt nicht
unterbrechen kann. Der Fortschritt wird gemeldet, sobald die Steuerung jede Zeile bestätigt.

**ForgeFIRM-Treiber verwenden:**

1. Am Bedienfeld der Maschine unter **System → API tokens** ein API-Token mit Lesen, Ereignissen,
   Aufträgen und Verfahren anlegen
2. Eine Maschine aus dem Profil **Glowforge (ForgeFIRM)** hinzufügen oder in den
   Maschineneinstellungen den Treiber „ForgeFIRM (Job-Upload)" wählen
3. Hostnamen oder IP-Adresse der Maschine und das Token eingeben
4. Optional den Zertifikats-Fingerabdruck von der Setup-Karte eintragen. Leer gelassen, wird er beim
   ersten Verbinden von der Maschine gelesen und gespeichert
5. Jeden Auftrag mit der Taste an der Maschine starten

**Einschränkungen:**

- Referenzfahrt, Alarme quittieren sowie Pause und Fortsetzen erfolgen an der Maschine (Bedienfeld
  und Taste); die API bietet sie nicht an
- Programme sind auf 16 MiB begrenzt; `$`-Befehle werden nicht angenommen, auch nicht in der Konsole
- Firmware-Einstellungen können nicht gelesen oder geschrieben werden

---

### Weitere angeforderte Funktionen

Benutzer haben Unterstützung angefordert für:

- **Trocen/AWC** – Kommerzielle Laser-Controller
- **ESP32 WiFi** – Netzwerkverbindung für grblHAL
- **Laser-API** – Direkte Maschinen-API (kein G-Code)

**Status:** Derzeit nicht unterstützt. Funktionsanfragen auf GitHub willkommen.

## Mitwirken

Um Firmware-Support hinzuzufügen:

1. Treiber implementieren in `rayforge/machine/driver/`
2. G-Code-Dialekt definieren in `rayforge/machine/models/dialect.py`
3. Gründlich auf echter Hardware testen
4. Pull-Request mit Dokumentation einreichen

---

## Verwandte Seiten

- [G-Code-Dialekte](gcode-dialects) - Dialekt-Details
- [Geräteeinstellungen](../machine/device.md) - GRBL-Konfiguration
- [Verbindungsprobleme](../troubleshooting/connection.md) - Verbindungs-Fehlerbehebung
- [Allgemeine Einstellungen](../machine/general.md) - Maschineneinrichtung

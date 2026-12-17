---
description:
  "Lass einen KI-Assistenten oder einen beliebigen MCP-Client das geöffnete Rayforge-Dokument
  bearbeiten. Der integrierte MCP-Server läuft lokal, macht jede Änderung rückgängig-fähig und kann
  die Maschine weder bewegen noch starten."
---

# MCP-Server

Das MCP-Server-Addon ermöglicht einem [MCP](https://modelcontextprotocol.io)-Client wie Claude Code,
Claude Desktop oder Cursor, das in Rayforge geöffnete Dokument zu lesen und zu bearbeiten. Du
beschreibst, was du willst, der Assistent importiert Grafiken, positioniert sie und legt Leistung,
Geschwindigkeit und Durchgänge fest. Du prüfst das Ergebnis in Rayforge und startest den Auftrag
selbst.

Das Addon ist eingebaut, es muss also nichts installiert werden und es gibt kein
Drittanbieter-Addon, das mit neuen Rayforge-Versionen kompatibel gehalten werden muss. Es ist
standardmäßig deaktiviert; aktiviere es unter **Einstellungen → Erweiterungen**, wenn du einen
MCP-Client verwenden möchtest.

## Einen Client verbinden

Der Server lauscht auf `http://127.0.0.1:9877/mcp` über den Streamable-HTTP-Transport. Verwende
diese URL als Remote-MCP-Server. Für Claude Code:

```sh
claude mcp add --transport http rayforge http://127.0.0.1:9877/mcp
```

Die meisten Clients akzeptieren dieselbe URL in ihrer MCP-Konfiguration:

```json
{
  "mcpServers": {
    "rayforge": {
      "type": "http",
      "url": "http://127.0.0.1:9877/mcp"
    }
  }
}
```

Rayforge muss laufen, bevor sich der Client verbindet. Standardmäßig akzeptiert der Server nur
Verbindungen vom selben Computer. Um eine andere Adresse oder einen anderen Port zu verwenden, öffne
**Einstellungen → MCP-Server**, ändere **Bind-Adresse** oder **Port** und klicke auf **Speichern**.
Der Endpunkt startet sofort neu, passe die URL in deinem MCP-Client also entsprechend an.

![Die Einstellungsseite des MCP-Servers](/screenshots/app-settings-mcp.webp)

Für skriptgesteuerte oder paketierte Setups überschreiben `RAYFORGE_MCP_HOST` und
`RAYFORGE_MCP_PORT` die gespeicherten Einstellungen:

```sh
RAYFORGE_MCP_PORT=9999 rayforge
```

## Werkzeuge

| Werkzeug                       | Was es tut                                                                                                                  |
| ------------------------------ | --------------------------------------------------------------------------------------------------------------------------- |
| `get_document`                 | Maschine und Arbeitsbereich, Setups, Teile und Gruppen mit Position und Größe, Workflows und ihre Schritte                  |
| `import_file`                  | SVG, DXF, PDF, PNG, JPG und andere unterstützte Dateien importieren, optional an einer Position oder in einer Größe         |
| `transform_items`              | Teile und Gruppen verschieben, skalieren oder drehen                                                                        |
| `delete_items`                 | Teile und Gruppen löschen                                                                                                   |
| `add_workflow`, `set_workflow` | Workflows erstellen, ihre Laufreihenfolge wählen, sie umbenennen, aktivieren oder deaktivieren, ihre Farbe festlegen        |
| `list_workflow_types`          | Die Laufreihenfolgen auflisten, die ein Workflow verwenden kann: Schritt für Schritt oder Teil für Teil                     |
| `list_step_types`              | Die Operationstypen auflisten, die ein Schritt verwenden kann                                                               |
| `add_step`, `remove_step`      | Operationen in einem Workflow hinzufügen und entfernen                                                                      |
| `describe_step`, `set_step`    | Schritteinstellungen wie Leistung, Geschwindigkeit, Ziele (mit Begrenzung auf Quell-Ebenen) und Durchgänge lesen und ändern |
| `list_recipes`, `apply_recipe` | Die gespeicherten Materialrezepte lesen und eines auf einen Schritt anwenden                                                |
| `preview`                      | Die sichtbare Zeichenfläche als PNG rendern                                                                                 |
| `save_project`                 | Das Dokument als `.ryp`-Projekt speichern                                                                                   |
| `undo`, `redo`                 | Durch die Dokumenthistorie gehen                                                                                            |

Positionen sind Maschinenkoordinaten in Millimetern, dieselben Werte, die das Eigenschaften-Panel
anzeigt. Die Leistung ist ein Bruchteil von 0,0 bis 1,0 und Geschwindigkeiten werden in Millimetern
pro Minute angegeben.

Jede Änderung läuft über die Befehle von Rayforge selbst, erscheint also im Undo-Verlauf und verhält
sich genau wie eine von Hand gemachte Änderung. Die Werkzeuge können bewusst nicht umranden, homen,
joggen oder einen Auftrag starten: Der Assistent bereitet das Dokument vor, und du startest es.

## Sicherheit

Der Endpunkt bindet standardmäßig an `127.0.0.1`, ist also nicht aus dem Netzwerk erreichbar. Jeder
lokale Prozess kann sich jedoch weiterhin verbinden und das geöffnete Dokument bearbeiten, verbinde
also nur Clients, denen du vertraust. Eine andere Bind-Adresse macht den Endpunkt für jeden
erreichbar, der diese Adresse erreichen kann; ändere sie nur in einem Netzwerk, das du
kontrollierst. Deaktiviere das Addon unter **Einstellungen → Erweiterungen**, um den Server zu
stoppen; der Port wird auch nur geöffnet, solange das Addon aktiviert ist.

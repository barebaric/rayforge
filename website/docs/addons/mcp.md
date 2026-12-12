---
description:
  "Let an AI assistant or any MCP client edit the open Rayforge document. The built-in MCP server
  runs locally, keeps every change undoable, and cannot move or start the machine."
---

# MCP Server

The MCP Server addon lets an [MCP](https://modelcontextprotocol.io) client such as Claude Code,
Claude Desktop or Cursor read and edit the document that is open in Rayforge. You describe what you
want, the assistant imports artwork, positions it, and sets power, speed and passes. You check the
result in Rayforge and start the job yourself.

The addon is built in, so there is nothing to install and no third-party addon to keep compatible
with new Rayforge releases. It is disabled by default; enable it under **Settings - Addons** when
you want to use an MCP client.

## Connecting a Client

The server listens on `http://127.0.0.1:9877/mcp` using the Streamable HTTP transport. Use that URL
as a remote MCP server. For Claude Code:

```sh
claude mcp add --transport http rayforge http://127.0.0.1:9877/mcp
```

Most clients accept the same URL in their MCP configuration:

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

Rayforge must be running before the client connects. By default the server only accepts connections
from the same computer. To listen on another address or port, open **Settings - MCP Server**, change
**Bind Address** or **Port**, and click **Save**. The endpoint restarts immediately, so update the
URL in your MCP client to match.

![The MCP Server settings page](/screenshots/app-settings-mcp.webp)

For scripted or packaged setups, `RAYFORGE_MCP_HOST` and `RAYFORGE_MCP_PORT` override the saved
settings:

```sh
RAYFORGE_MCP_PORT=9999 rayforge
```

## Tools

| Tool                           | What it does                                                                                      |
| ------------------------------ | ------------------------------------------------------------------------------------------------- |
| `get_document`                 | Machine and work area, setups, parts and groups with position and size, workflows and their steps |
| `import_file`                  | Import SVG, DXF, PDF, PNG, JPG and other supported files, optionally at a position or size        |
| `transform_items`              | Move, resize or rotate parts and groups                                                           |
| `delete_items`                 | Delete parts and groups                                                                           |
| `add_workflow`, `set_workflow` | Create workflows, choose their run order, rename them, enable or disable them, set their color    |
| `list_workflow_types`          | List the run orders a workflow can use: step by step or part by part                              |
| `list_step_types`              | List the operation types a step can use                                                           |
| `add_step`, `remove_step`      | Add and remove operations in a workflow                                                           |
| `describe_step`, `set_step`    | Read and change step settings such as power, speed, targets and passes                            |
| `list_recipes`, `apply_recipe` | Read the saved material recipes and apply one to a step                                           |
| `preview`                      | Render the visible canvas to a PNG                                                                |
| `save_project`                 | Save the document as a `.ryp` project                                                             |
| `undo`, `redo`                 | Step through the document history                                                                 |

Positions are machine coordinates in millimeters, the same values the properties panel shows. Power
is a fraction from 0.0 to 1.0 and speeds are in millimeters per minute.

Every edit goes through Rayforge's own commands, so it appears in the undo history and behaves
exactly like an edit made by hand. The tools deliberately cannot frame, home, jog, or start a job:
the assistant prepares the document, and you run it.

## Security

The endpoint binds to `127.0.0.1` by default, so it is not reachable from the network. Any local
process can still connect to it and edit the open document, so only connect clients you trust.
Changing the bind address exposes the endpoint to every computer that can reach that address; only
do that on a network you control. Disable the addon in **Settings - Addons** to stop the server; the
port is also only opened while the addon is enabled.

---
description:
  "Deja que un asistente de IA o cualquier cliente MCP edite el documento abierto de Rayforge. El
  servidor MCP integrado se ejecuta localmente, mantiene cada cambio deshacible y no puede mover ni
  iniciar la máquina."
---

# Servidor MCP

El complemento Servidor MCP permite que un cliente [MCP](https://modelcontextprotocol.io) como
Claude Code, Claude Desktop o Cursor lea y edite el documento abierto en Rayforge. Describes lo que
quieres, el asistente importa el dibujo, lo posiciona y ajusta la potencia, la velocidad y las
pasadas. Tú revisas el resultado en Rayforge e inicias el trabajo.

El complemento está integrado, así que no hay nada que instalar ni un complemento de terceros que
mantener compatible con las nuevas versiones de Rayforge. Está desactivado por defecto; actívalo en
**Ajustes → Complementos** cuando quieras usar un cliente MCP.

## Conectar un cliente

El servidor escucha en `http://127.0.0.1:9877/mcp` con el transporte Streamable HTTP. Usa esa URL
como servidor MCP remoto. Para Claude Code:

```sh
claude mcp add --transport http rayforge http://127.0.0.1:9877/mcp
```

La mayoría de los clientes aceptan la misma URL en su configuración MCP:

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

Rayforge debe estar en ejecución antes de que se conecte el cliente. Por defecto, el servidor solo
acepta conexiones desde el mismo ordenador. Para escuchar en otra dirección o puerto, abre **Ajustes
→ Servidor MCP**, cambia **Dirección de enlace** o **Puerto** y haz clic en **Guardar**. El endpoint
se reinicia de inmediato, así que actualiza la URL en tu cliente MCP.

![La página de ajustes del Servidor MCP](/screenshots/app-settings-mcp.webp)

En entornos automatizados o empaquetados, `RAYFORGE_MCP_HOST` y `RAYFORGE_MCP_PORT` sustituyen los
valores guardados:

```sh
RAYFORGE_MCP_PORT=9999 rayforge
```

## Herramientas

| Herramienta                    | Qué hace                                                                                                         |
| ------------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| `get_document`                 | Máquina y área de trabajo, configuraciones, piezas y grupos con posición y tamaño, flujos de trabajo y sus pasos |
| `import_file`                  | Importa SVG, DXF, PDF, PNG, JPG y otros archivos compatibles, opcionalmente en una posición o tamaño             |
| `transform_items`              | Mueve, redimensiona o gira piezas y grupos                                                                       |
| `delete_items`                 | Elimina piezas y grupos                                                                                          |
| `add_workflow`, `set_workflow` | Crea flujos de trabajo, elige su orden de ejecución, los renombra, los activa o desactiva y define su color      |
| `list_workflow_types`          | Lista los órdenes de ejecución que puede usar un flujo de trabajo: paso a paso o pieza por pieza                 |
| `list_step_types`              | Lista los tipos de operación que puede usar un paso                                                              |
| `add_step`, `remove_step`      | Añade y elimina operaciones en un flujo de trabajo                                                               |
| `describe_step`, `set_step`    | Lee y cambia ajustes del paso como potencia, velocidad, destinos y pasadas                                       |
| `list_recipes`, `apply_recipe` | Lee las recetas de material guardadas y aplica una a un paso                                                     |
| `preview`                      | Renderiza el lienzo visible como PNG                                                                             |
| `save_project`                 | Guarda el documento como proyecto `.ryp`                                                                         |
| `undo`, `redo`                 | Recorre el historial del documento                                                                               |

Las posiciones son coordenadas de máquina en milímetros, los mismos valores que muestra el panel de
propiedades. La potencia es una fracción de 0,0 a 1,0 y las velocidades están en milímetros por
minuto.

Cada cambio pasa por los propios comandos de Rayforge, así que aparece en el historial de deshacer y
se comporta exactamente como un cambio hecho a mano. Las herramientas no pueden encuadrar, hacer
home, hacer jog ni iniciar un trabajo a propósito: el asistente prepara el documento y tú lo
ejecutas.

## Seguridad

El endpoint se enlaza a `127.0.0.1` por defecto, así que no es accesible desde la red. Cualquier
proceso local puede conectarse y editar el documento abierto, así que conecta solo clientes de
confianza. Cambiar la dirección de enlace expone el endpoint a todos los ordenadores que puedan
alcanzar esa dirección; hazlo solo en una red que controles. Desactiva el complemento en **Ajustes →
Complementos** para detener el servidor; el puerto también solo se abre mientras el complemento está
activado.

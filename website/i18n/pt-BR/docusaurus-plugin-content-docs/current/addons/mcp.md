---
description:
  "Deixe um assistente de IA ou qualquer cliente MCP editar o documento aberto do Rayforge. O
  servidor MCP integrado é executado localmente, mantém cada alteração desfazível e não pode mover
  nem iniciar a máquina."
---

# Servidor MCP

O complemento Servidor MCP permite que um cliente [MCP](https://modelcontextprotocol.io) como Claude
Code, Claude Desktop ou Cursor leia e edite o documento aberto no Rayforge. Você descreve o que
quer, o assistente importa o desenho, posiciona-o e define potência, velocidade e passagens. Você
confere o resultado no Rayforge e inicia o trabalho por conta própria.

O complemento é integrado, então não há nada para instalar nem um complemento de terceiros para
manter compatível com as novas versões do Rayforge. Ele vem desativado por padrão; ative-o em
**Configurações → Extensões** quando quiser usar um cliente MCP.

## Conectar um cliente

O servidor escuta em `http://127.0.0.1:9877/mcp` usando o transporte Streamable HTTP. Use essa URL
como servidor MCP remoto. Para o Claude Code:

```sh
claude mcp add --transport http rayforge http://127.0.0.1:9877/mcp
```

A maioria dos clientes aceita a mesma URL na sua configuração MCP:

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

O Rayforge precisa estar em execução antes de o cliente se conectar. Por padrão, o servidor só
aceita conexões do mesmo computador. Para escutar em outro endereço ou porta, abra **Configurações →
Servidor MCP**, altere **Endereço de escuta** ou **Porta** e clique em **Salvar**. O endpoint
reinicia imediatamente, então atualize a URL no seu cliente MCP.

![A página de configurações do Servidor MCP](/screenshots/app-settings-mcp.webp)

Para configurações com scripts ou empacotadas, `RAYFORGE_MCP_HOST` e `RAYFORGE_MCP_PORT` substituem
os valores salvos:

```sh
RAYFORGE_MCP_PORT=9999 rayforge
```

## Ferramentas

| Ferramenta                     | O que faz                                                                                                         |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| `get_document`                 | Máquina e área de trabalho, configurações, peças e grupos com posição e tamanho, fluxos de trabalho e seus passos |
| `import_file`                  | Importa SVG, DXF, PDF, PNG, JPG e outros arquivos compatíveis, opcionalmente em uma posição ou tamanho            |
| `transform_items`              | Move, redimensiona ou gira peças e grupos                                                                         |
| `delete_items`                 | Exclui peças e grupos                                                                                             |
| `add_workflow`, `set_workflow` | Cria fluxos de trabalho, escolhe sua ordem de execução, renomeia, ativa ou desativa e define a cor                |
| `list_workflow_types`          | Lista as ordens de execução que um fluxo de trabalho pode usar: passo a passo ou peça a peça                      |
| `list_step_types`              | Lista os tipos de operação que um passo pode usar                                                                 |
| `add_step`, `remove_step`      | Adiciona e remove operações em um fluxo de trabalho                                                               |
| `describe_step`, `set_step`    | Lê e altera ajustes do passo, como potência, velocidade, destinos e passagens                                     |
| `list_recipes`, `apply_recipe` | Lê as receitas de material salvas e aplica uma a um passo                                                         |
| `preview`                      | Renderiza a tela visível como PNG                                                                                 |
| `save_project`                 | Salva o documento como projeto `.ryp`                                                                             |
| `undo`, `redo`                 | Percorre o histórico do documento                                                                                 |

As posições são coordenadas de máquina em milímetros, os mesmos valores mostrados pelo painel de
propriedades. A potência é uma fração de 0,0 a 1,0 e as velocidades estão em milímetros por minuto.

Cada alteração passa pelos próprios comandos do Rayforge, então aparece no histórico de desfazer e
se comporta exatamente como uma alteração feita à mão. As ferramentas deliberadamente não podem
enquadrar, fazer home, fazer jog ou iniciar um trabalho: o assistente prepara o documento e você o
executa.

## Segurança

O endpoint fica vinculado a `127.0.0.1` por padrão, portanto não é acessível pela rede. Qualquer
processo local ainda pode se conectar e editar o documento aberto, então conecte apenas clientes
confiáveis. Alterar o endereço de escuta expõe o endpoint a todo computador que consiga alcançar
esse endereço; faça isso apenas em uma rede que você controla. Desative o complemento em
**Configurações → Extensões** para parar o servidor; a porta também só é aberta enquanto o
complemento está ativado.

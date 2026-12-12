---
description:
  "让 AI 助手或任何 MCP 客户端编辑打开的 Rayforge 文档。内置 MCP 服务器在本地运行，所有更改均可
  撤销，并且无法移动或启动机器。"
---

# MCP 服务器

MCP 服务器插件让 [MCP](https://modelcontextprotocol.io) 客户端（例如 Claude Code、Claude
Desktop 或 Cursor）读取和编辑在 Rayforge 中打开的文档。您描述想要的效果，助手会导入图形、摆放
位置，并设置功率、速度和遍数。您在 Rayforge 中检查结果，然后自行启动任务。

该插件是内置的，因此无需安装，也没有需要跟随新版 Rayforge 保持兼容的第三方插件。它默认处于
禁用状态；当您想使用 MCP 客户端时，在**设置 → 插件**中启用它。

## 连接客户端

服务器通过 Streamable HTTP 传输在 `http://127.0.0.1:9877/mcp` 上监听。将该 URL 用作远程 MCP
服务器。对于 Claude Code：

```sh
claude mcp add --transport http rayforge http://127.0.0.1:9877/mcp
```

大多数客户端在其 MCP 配置中接受相同的 URL：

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

客户端连接前 Rayforge 必须正在运行。默认情况下，服务器只接受来自同一台计算机的连接。要监听其他
地址或端口，请打开**设置 → MCP 服务器**，修改**绑定地址**或**端口**，然后单击**保存**。端点会
立即重启，因此请同步更新 MCP 客户端中的 URL。

![MCP 服务器设置页面](/screenshots/app-settings-mcp.webp)

对于脚本化或打包安装，`RAYFORGE_MCP_HOST` 和 `RAYFORGE_MCP_PORT` 会覆盖已保存的值：

```sh
RAYFORGE_MCP_PORT=9999 rayforge
```

## 工具

| 工具                           | 作用                                                                |
| ------------------------------ | ------------------------------------------------------------------- |
| `get_document`                 | 机器和工作区域、设置、零件和组的位置与大小、工作流及其步骤          |
| `import_file`                  | 导入 SVG、DXF、PDF、PNG、JPG 和其他支持的文件，可选择指定位置或大小 |
| `transform_items`              | 移动、缩放或旋转零件和组                                            |
| `delete_items`                 | 删除零件和组                                                        |
| `add_workflow`, `set_workflow` | 创建工作流、选择运行顺序、重命名、启用或禁用它们、设置其颜色        |
| `list_workflow_types`          | 列出工作流可用的运行顺序：逐步或逐个零件                            |
| `list_step_types`              | 列出步骤可用的操作类型                                              |
| `add_step`, `remove_step`      | 在工作流中添加和移除操作                                            |
| `describe_step`, `set_step`    | 读取和更改步骤设置，例如功率、速度、目标和遍数                      |
| `list_recipes`, `apply_recipe` | 读取已保存的材料配方并将其应用到步骤                                |
| `preview`                      | 将可见画布渲染为 PNG                                                |
| `save_project`                 | 将文档保存为 `.ryp` 项目                                            |
| `undo`, `redo`                 | 在文档历史中前后移动                                                |

位置是以毫米为单位的机器坐标，与属性面板显示的值相同。功率是 0.0 到 1.0 之间的分数，速度以
毫米/分钟为单位。

每次更改都通过 Rayforge 自身的命令执行，因此会出现在撤销历史中，行为与手动编辑完全一致。这些
工具故意不能走边框、回零、点动或启动任务：助手准备文档，由您来运行。

## 安全性

端点默认绑定到 `127.0.0.1`，因此无法从网络访问。任何本地进程仍然可以连接并编辑打开的文档，因此
只连接您信任的客户端。更改绑定地址会使端点暴露给所有能访问该地址的计算机；请仅在您控制的网络上
这样做。在**设置 → 插件**中禁用该插件即可停止服务器；端口也仅在插件启用时打开。

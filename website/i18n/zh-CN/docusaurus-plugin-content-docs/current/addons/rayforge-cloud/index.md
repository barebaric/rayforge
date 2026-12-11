---
description: "将 Rayforge 连接到 Rayforge Cloud 的托管服务。"
---

# Rayforge Cloud

Rayforge Cloud 将 Rayforge 连接到托管服务。该插件是一个通用连接器：
每项服务都相互独立，后续会有更多服务出现在这里。

## 服务

- [深度图](depthmap.md) - 将照片转换为灰度高度图，用于可变功率雕刻。
- [助手](assistant.md) - 回答有关 Rayforge 功能、设置和工作流的问题。
- [问题反馈](issues.md) - 使用您的版本和调试转储打开 GitHub 问题。
- [隐私](privacy.md) - Rayforge Cloud 接收哪些数据以及如何使用这些数据。

## 设置

在 **设置 - 插件** 中启用 **Rayforge Cloud**。无需账户：首次请求服务时
会自动设置 Rayforge Cloud 并签发免费 API 密钥。

在 [Rayforge Cloud 设置](../../application-settings/addons.md)
中填写许可证密钥即可领取付费层级并提高服务器端限制。服务器会验证该
密钥，Rayforge 只将其保存在插件仅所有者可读的设置文件中。

## 服务器

默认情况下，插件使用位于 `https://ai.barebaric.com` 的 Rayforge Cloud
服务器。可以通过 `RAYFORGE_CLOUD_URL` 环境变量或修改服务器的 base URL
来配置自托管实例。

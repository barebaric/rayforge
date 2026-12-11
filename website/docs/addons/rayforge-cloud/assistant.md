---
description: "Ask questions about Rayforge features, settings, and workflows."
---

# Assistant

The Assistant service answers questions about Rayforge using its documentation and application
behavior. It can research the material before replying.

![The Ask Rayforge assistant in the bottom panel](/screenshots/addon-cloud-assistant.webp)

## Before you start

- Enable **Rayforge Cloud** under **Settings - Addons**.
- The first question issues a free API key automatically.
- A licence key on the [Rayforge Cloud settings page](../../application-settings/addons.md) raises
  the server-side limit.

## Ask a question

1. Open **Tools - Ask Rayforge...**, or select **Assistant** in the bottom panel.
2. Type your question and press Enter, or click the magic-sparkle button.
3. Read the answer. Expand **Thinking** to see the research steps.
4. Use the clear button at the top right to start a fresh conversation.
5. While an answer is running, press **Escape** or the stop button to cancel it.

The assistant knows about Rayforge itself, not the contents of your current document or selection.
It answers from Rayforge's documentation and application behavior. To answer accurately, it also
receives your Rayforge version, current configuration, and the last 100 log messages with each
question. API keys and licence keys are removed before sending.

## Limits

The free tier is limited. The transcript footer shows today's usage, and a licence key on the
Rayforge Cloud settings page raises the limit.

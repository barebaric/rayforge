---
description: "Ask questions about Rayforge, grounded in its source code and documentation."
---

# Assistant

The Assistant service answers questions about Rayforge using the application's source code and
website documentation. It shows the sources behind each answer and can research the code before
replying.

![The Ask Rayforge assistant in the bottom panel](/screenshots/addon-cloud-assistant.webp)

## Before you start

- Enable **Rayforge Cloud** under **Settings - Addons**.
- The first question issues a free API key automatically.
- A licence key on the [Rayforge Cloud settings page](../../application-settings/addons.md) raises
  the server-side limit.

## Ask a question

1. Open **Tools - Ask Rayforge...**, or select **Assistant** in the bottom panel.
2. Type your question and press **Send**.
3. Read the answer and click a source link to open the cited file.
4. Use the clear button at the top right to start a fresh conversation.

The assistant knows about Rayforge itself, not the contents of your current document or selection.
It answers from the synced main source checkout and shows the source commit in the transcript
footer.

## Limits

The free tier is limited. The transcript footer shows today's usage, and a licence key on the
Rayforge Cloud settings page raises the limit.

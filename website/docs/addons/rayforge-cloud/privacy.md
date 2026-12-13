---
description: "What Rayforge Cloud receives and how it is used."
---

# Privacy Policy

Rayforge Cloud is operated for the Rayforge project by Samuel Abels.

## What Rayforge Cloud receives

### Assistant

When you ask the assistant a question, Rayforge sends:

- your message and the recent messages in the current conversation
- your Rayforge version
- your application configuration and current machine profile
- the last 100 log messages

Rayforge removes known API keys, licence keys, passwords, tokens, and similar secrets before sending
a request. Redaction cannot guarantee that every sensitive value is found. Log messages and
configuration can still contain file names, device details, or other information about your setup.
Do not include personal or confidential information in a message.

The assistant does not receive your current project or the contents of your design. The server does
not keep a conversation history; it uses the messages in each request to produce the answer and
records the request count for your daily limit. It may also record derived information about a
request, such as whether the question revealed a bug or a gap in the documentation. Derived
information can be kept even when the original message is not.

### Depth Map

When you generate a depth map, Rayforge sends the selected image to the server. The server returns
the generated height map and records the request against your daily limit.

### Issue Reports

When you report an issue, Rayforge sends the description you enter, an optional email address, your
Rayforge version, and the debug dump that is shown in the dialog. The debug dump contains the
application configuration, machine profiles, system and dependency information, the current session
log, and device identification information. By default it does not contain the current project; if
you enable **Include current project**, the project file is added to the dump.

The debug archive is stored by the Rayforge Cloud server and linked from the issue.

Issue reports are published as GitHub issues in the
[Rayforge repository](https://github.com/rayforge-org/rayforge/issues), so anything you include in the
description or debug dump becomes public.

## How the data is used

The data is used to answer your question, generate the requested image, create the issue you
requested, enforce usage limits, and diagnose problems. Assistant messages and issue reports may be
analyzed, including with AI tools, to improve future releases of Rayforge.

## Service providers

The public Rayforge Cloud service runs on infrastructure operated for the Rayforge project. Issue
reports are stored by GitHub and published publicly. Rayforge Cloud does not sell personal data and
does not use it for advertising.

## Your choices

You can stop using the services at any time and disable the addon under **Settings - Addons**.
Disabling the addon stops all requests. You can request deletion of an issue report by contacting
the project through the [Rayforge repository](https://github.com/rayforge-org/rayforge/issues).

## Changes

This policy may be updated when the services change. The current version is always published on this
page.

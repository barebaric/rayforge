---
description: "Connect Rayforge to the hosted services in Rayforge Cloud."
---

# Rayforge Cloud

Rayforge Cloud connects Rayforge to hosted services. The addon is a generic connector: every service
is self-contained, and more services will appear here as they become available.

## Services

- [Depthmap](depthmap.md) - turn a photo into a grayscale height map for variable-power engraving.
- [Assistant](assistant.md) - ask questions about Rayforge, with answers grounded in the source code
  and documentation. Planned.
- [Issues](issues.md) - upload an issue report and an optional debug bundle. Planned.

## Setup

Enable **Rayforge Cloud** under **Settings - Addons**. No account is needed to start: the first
service request creates a Rayforge Cloud provider and issues a free API key automatically.

A licence key in the [Rayforge Cloud provider settings](../../application-settings/ai-provider.md)
claims the paid tier and raises the server-side limits. The server verifies the key, and Rayforge
keeps it only in the addon's owner-only settings file.

## Server

By default the addon talks to the Rayforge Cloud server at `https://ai.barebaric.com`. A self-hosted
instance can be configured with the `RAYFORGE_CLOUD_URL` environment variable or by editing the
provider's base URL.

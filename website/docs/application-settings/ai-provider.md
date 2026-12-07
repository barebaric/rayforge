---
description:
  "Configure AI provider settings in Rayforge. Connect to OpenAI-compatible services for AI-powered
  workpiece generation."
---

# AI Provider

![AI Provider Settings](/screenshots/app-settings-ai.webp)

Configure AI providers that addons can use to add intelligent features to Rayforge.

## How It Works

Addons can leverage configured AI providers without needing their own API keys. This centralizes
your AI configuration and lets you control which providers are available to addons.

## Adding a Provider

1. Click **Add Provider** to create a new provider configuration
2. Enter a **Name** to identify this provider
3. Set the **Base URL** to your AI service's API endpoint
4. Enter your **API Key** for authentication
5. Specify a **Default Model** to use with this provider
6. Click **Test** to verify your configuration works

## Provider Kinds

The **Type** dropdown lists the registered provider kinds. Addons can register additional kinds, so
the list grows with the addons you install.

### OpenAI Compatible

This kind works with any service that uses the OpenAI API format. This includes various cloud
providers and self-hosted solutions.

The default base URL is set to OpenAI's API, but you can change it to point to any compatible
service.

## Managing Providers

- **Enable/Disable**: Toggle a provider on or off without deleting it
- **Set as Default**: Click the check icon to make a provider the default
- **Delete**: Remove a provider you no longer need

<!-- prettier-ignore-start -->
:::warning
Your API keys are stored locally on your computer and are never shared with third
parties.
:::
<!-- prettier-ignore-end -->

## Related Topics

- [Addons](addons) - Install and manage addons
- [Machines](machines) - Machine configuration
- [Materials](materials) - Material libraries

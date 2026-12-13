---
description:
  "Enable debug logging in Rayforge to diagnose issues. Collect logs and system information for bug
  reports and troubleshooting."
---

# Troubleshooting & Reporting Issues

If you're experiencing problems with Rayforge, especially with connecting to or controlling your
machine, we're here to help. The best way to get support is by providing a detailed debug report.
Rayforge has a built-in tool that makes this easy.

## How to Create a Debug Report

Follow these simple steps to generate and share a report:

#### 1. Save the Report

Go to **Help → Save Debug Log** in the menu bar. This will package all the necessary diagnostic
information into a single `.zip` file. Save this file to a memorable location, like your Desktop.

![Save Debug Log dialog with the session log folder link](/screenshots/debug-log-dialog.webp)

The report only contains the log of the current session. To attach the log of an earlier session
instead, click the **Open the session log folder** link in the dialog. It opens the folder that
holds the logs of your previous sessions in your file browser, so you can pick the log of the
session that had the problem.

#### 2. Create a GitHub Issue

Go to our [GitHub Issues page](https://github.com/rayforge-org/rayforge/issues/new/choose) and create a
new issue. Please provide a clear title and a detailed description of the problem:

- **What did you do?** (e.g., "I tried to connect to my laser after starting the app.")
- **What did you expect to happen?** (e.g., "I expected it to connect successfully.")
- **What actually happened?** (e.g., "It stayed disconnected and the log showed timeout errors.")

#### 3. Attach the Report

**Drag and drop the `.zip` file** you saved into the description box of the GitHub issue. This will
upload and attach it to your report.

## What's in the Debug Report?

The generated `.zip` file contains technical information that helps us diagnose the problem quickly.
It includes:

- **Machine & Application Settings:** Your saved machine configurations and application preferences,
  which helps us reproduce your setup.
- **Custom Dialects:** Any custom G-code dialects you've created or modified.
- **Addon Configuration:** The list of enabled/disabled addons.
- **Communication Logs:** A detailed record of the data sent between Rayforge and your laser.
- **System Information:** Your operating system and the versions of Rayforge and key libraries
  installed.
- **Application State:** Other internal information that can help pinpoint the source of an error.
- **Current Project (optional):** Your project file, which contains your design, if you leave the
  **Include current project** option enabled when saving the report.

> **Privacy Note:** If the **Include current project** option is enabled (it is by default), the
> report **does** include your project file, which contains your design. Apart from that, it
> contains no personal operating system data — only information directly related to the Rayforge
> application and its connection to your laser.

Thank you for helping us improve Rayforge

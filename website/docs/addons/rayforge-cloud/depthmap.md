---
description: "Turn a photo into a grayscale depth map for variable-power engraving."
---

# Depthmap

The Depthmap service turns a photograph into a grayscale height map that can be engraved with
variable laser power. Bright and dark areas of the result control how deeply the material is
engraved.

![The Generate Depth Map dialog](/screenshots/addon-cloud-depthmap.webp)

## Before you start

- Enable **Rayforge Cloud** under **Settings - Addons**.
- Import the photo you want to convert.
- Select exactly one part on the canvas.

There is no separate API key setup: the first conversion issues a free key automatically.

## Convert a photo

1. Select the image part on the canvas.
2. Open **Tools - Generate Depth Map...**
3. Adjust the conversion settings on the right.
4. Click **Preview** to run the conversion and inspect the result.
5. Click **Add to Document** to keep the result.

Existing image edits, such as Invert or Adjust, are applied to the source before it is sent to the
service. The new part keeps the source's physical size and is placed beside it in one undo step.

## Settings

- **Enhance Relief** brings out surface detail. Turn it off to keep the model's own depth range,
  which is flatter but strictly faithful.
- **Invert** makes bright areas the deepest cuts.
- **Enhancement Strength** controls how much relief is lifted. Higher values also lift more noise.
- **Resolution** is the number of pixels the model works at. Higher values keep finer detail and
  take longer.

## Limits and licence

The dialog shows how many conversions are left today. The free tier is limited; a licence key in the
[Rayforge Cloud provider settings](../../application-settings/ai-provider.md) claims the paid tier
and raises the limit. A cold start can take a while because the server loads the depth model on
first use.

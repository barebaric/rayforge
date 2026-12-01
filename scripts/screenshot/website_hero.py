"""
Screenshot: The website hero image.

Captures the standard main-window scene and composites it into the
laptop screen of the hero photo, writing the result over the WebP
variant. The photo itself is only read; it stays untouched.

Usage: pixi run screenshot website:hero
"""

import io
import logging
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pyvips
from PIL import Image
from scenes import stage_standard_window
from utils import (
    _images_visually_equal,
    capture_window_content,
    clear_window_subtitle,
    park_mouse_pointer,
    restore_config,
    restore_panel_states,
)

from rayforge.uiscript import app, win

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent
HERO_PHOTO = PROJECT_ROOT / "website" / "static" / "images" / "hero.png"
HERO_WEBP = HERO_PHOTO.with_suffix(".webp")

# The corners of the laptop screen in the hero photo, clockwise
# starting at the top left.
SCREEN_CORNERS = (
    (944, 270),
    (1453, 267),
    (1417, 619),
    (899, 586),
)

# Same settings as scripts/optimize_images.py, which generates the
# WebP variants of the website images.
WEBP_QUALITY = 90
WEBP_EFFORT = 6

# The lossy WebP encoding blurs sharp edges, so comparing a capture
# against the previous output tolerates larger per-pixel differences
# than the lossless screenshot comparison does.
COMPARE_THRESHOLD = 20

# Tolerated fraction of differing pixels inside the screen area. The
# screen is a small part of the photo, so the limit is applied to the
# screen area alone rather than to the whole image; otherwise small
# UI changes would drown in the photo's pixel count.
SCREEN_MAX_DIFFERENT = 0.002

# Tolerated fraction of differing pixels in the photo area. It is only
# meant to catch a changed input photo, not to fine-compare the photo
# against its own lossy encoding.
PHOTO_MAX_DIFFERENT = 0.01


def _distance(start: tuple[int, int], end: tuple[int, int]) -> float:
    """The length in pixels of the edge between two corners."""
    return math.hypot(end[0] - start[0], end[1] - start[1])


def _warp_to_screen(
    screen: Image.Image, size: tuple[int, int]
) -> tuple[Image.Image, Image.Image]:
    """Warp the screen capture into the photo's laptop screen quad.

    Returns the warped capture and the mask of the covered area. The
    capture is scaled down to the quad's size first, so the
    perspective warp does not alias the much larger window.
    """
    top_left, top_right, bottom_right, bottom_left = SCREEN_CORNERS
    width = round(
        (_distance(top_left, top_right) + _distance(bottom_left, bottom_right))
        / 2.0
    )
    height = round(
        (_distance(top_left, bottom_left) + _distance(top_right, bottom_right))
        / 2.0
    )
    scaled = screen.resize((width, height), Image.LANCZOS)
    source = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    matrix = cv2.getPerspectiveTransform(source, np.float32(SCREEN_CORNERS))
    warped = cv2.warpPerspective(
        np.asarray(scaled), matrix, size, borderMode=cv2.BORDER_REPLICATE
    )
    mask = cv2.warpPerspective(
        np.full((height, width), 255, np.uint8), matrix, size
    )
    return Image.fromarray(warped), Image.fromarray(mask)


def _composite_hero(screen: Image.Image) -> Image.Image:
    """Paste the warped screen capture onto the hero photo."""
    photo = Image.open(HERO_PHOTO).convert("RGB")
    warped, mask = _warp_to_screen(screen, photo.size)
    photo.paste(warped, (0, 0), mask)
    return photo


def _encode_webp(image: Image.Image) -> bytes:
    """Encode the image as WebP like scripts/optimize_images.py does."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=9)
    vips_image = pyvips.Image.new_from_buffer(buffer.getvalue(), "")
    vips_image = vips_image.colourspace("srgb")
    return vips_image.webpsave_buffer(Q=WEBP_QUALITY, effort=WEBP_EFFORT)


def _screen_region() -> tuple[int, int, int, int]:
    """The bounding box of the laptop screen in the photo."""
    xs = [x for x, _ in SCREEN_CORNERS]
    ys = [y for _, y in SCREEN_CORNERS]
    return min(xs), min(ys), max(xs) + 1, max(ys) + 1


def _shows_same_scene(previous: Image.Image, image: Image.Image) -> bool:
    """True if the previous output shows the same scene as the image."""
    screen = _screen_region()
    return _images_visually_equal(
        previous.crop(screen),
        image.crop(screen),
        threshold=COMPARE_THRESHOLD,
        max_different=SCREEN_MAX_DIFFERENT,
    ) and _images_visually_equal(
        previous,
        image,
        threshold=COMPARE_THRESHOLD,
        max_different=PHOTO_MAX_DIFFERENT,
    )


def _save_webp(image: Image.Image) -> None:
    """Write the WebP unless the existing one shows the same scene."""
    if HERO_WEBP.exists():
        try:
            previous = Image.open(HERO_WEBP)
            if previous.size == image.size and _shows_same_scene(
                previous, image
            ):
                logger.info(f"Image unchanged: {HERO_WEBP}")
                return
        except (OSError, ValueError) as e:
            logger.debug(f"Comparison failed: {e}")
    HERO_WEBP.write_bytes(_encode_webp(image))
    logger.info(f"Image saved to {HERO_WEBP}")


@restore_config
def main():
    saved_states = stage_standard_window()
    if saved_states is None:
        app.quit_idle()
        return

    clear_window_subtitle(win)
    park_mouse_pointer()
    time.sleep(0.5)
    screen = capture_window_content()
    restore_panel_states(win, saved_states)
    if screen is None:
        logger.error("Failed to capture the main window")
        app.quit_idle()
        return

    _save_webp(_composite_hero(screen))

    time.sleep(0.25)
    app.quit_idle()


main()

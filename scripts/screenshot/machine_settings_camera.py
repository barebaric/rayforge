"""Screenshot: Machine settings - Camera page and dialogs."""

import logging
import subprocess
import time

import cv2
import numpy as np
from gi.repository import GLib, Gtk
from utils import (
    align_mock_camera,
    get_target,
    inject_mock_image,
    open_machine_settings,
    restore_config,
    run_on_main_thread,
    take_screenshot,
)

from rayforge.camera.calibration.result import CalibrationResult
from rayforge.camera.models.camera import Camera
from rayforge.context import get_context
from rayforge.ui_gtk.camera.alignment_dialog import CameraAlignmentDialog
from rayforge.ui_gtk.camera.image_settings_dialog import (
    CameraImageSettingsDialog,
)
from rayforge.ui_gtk.camera.lens_calibration_dialog import (
    LensCalibrationDialog,
)
from rayforge.ui_gtk.camera.wizard.wizard import CameraWizard
from rayforge.uiscript import app, win

logger = logging.getLogger(__name__)

PAGE = "camera"
TARGET = get_target(f"machine-settings:{PAGE}")

WIZARD_PAGES = ("card", "capture")

DIALOGS = {
    "image-settings": {"dialog_cls": CameraImageSettingsDialog},
    "lens-calibration": {"dialog_cls": LensCalibrationDialog},
    "image-alignment": {"dialog_cls": CameraAlignmentDialog},
}

FISHEYE_SIZE = (1024, 768)
FISHEYE_CAMERA_MATRIX = np.array(
    [
        [780.0, 0.0, FISHEYE_SIZE[0] / 2],
        [0.0, 780.0, FISHEYE_SIZE[1] / 2],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
FISHEYE_DISTORTION = np.array([-0.38, 0.14, 0.0, 0.0, -0.02], dtype=np.float64)
FISHEYE_PADDING = 260
FISHEYE_BACKGROUND = (44, 42, 38)


def _build_fisheye_scene() -> np.ndarray:
    """A rectilinear view of a bed that fills the camera frame.

    The bed extends past the frame, so a correction that keeps the
    calibrated focal length crops its edges and origin, while a
    content-preserving correction keeps all of them visible.
    """
    width, height = FISHEYE_SIZE
    pad = FISHEYE_PADDING
    scene = np.full(
        (height + 2 * pad, width + 2 * pad, 3),
        FISHEYE_BACKGROUND,
        dtype=np.uint8,
    )
    noise = np.random.default_rng(7).integers(
        -5, 6, scene.shape[:2] + (1,), dtype=np.int16
    )
    scene = np.clip(scene.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    x0, y0 = -45 + pad, -30 + pad
    x1, y1 = width + 45 + pad, height + 30 + pad
    bed_color = (198, 196, 188)
    grid_color = (184, 182, 174)
    cv2.rectangle(scene, (x0, y0), (x1, y1), bed_color, -1)
    for x in range(x0 + 40, x1, 40):
        cv2.line(scene, (x, y0), (x, y1), grid_color, 1)
    for y in range(y0 + 40, y1, 40):
        cv2.line(scene, (x0, y), (x1, y), grid_color, 1)
    cv2.rectangle(scene, (x0, y0), (x1, y1), (32, 32, 32), 6)

    sheet_x0, sheet_y0 = 384 + pad, 272 + pad
    sheet_x1, sheet_y1 = 640 + pad, 480 + pad
    cv2.rectangle(
        scene, (sheet_x0, sheet_y0), (sheet_x1, sheet_y1), (150, 110, 68), -1
    )
    cv2.rectangle(
        scene, (sheet_x0, sheet_y0), (sheet_x1, sheet_y1), (92, 64, 38), 4
    )
    center = (
        (sheet_x0 + sheet_x1) // 2,
        (sheet_y0 + sheet_y1) // 2,
    )
    cv2.circle(scene, center, 56, (70, 60, 190), 5)
    cv2.circle(scene, center, 8, (70, 60, 190), -1)

    corner_colors = [
        (80, 200, 80),
        (220, 140, 60),
        (60, 160, 240),
        (200, 80, 200),
    ]
    for (cx, cy), color, sx, sy in [
        ((x0, y1), corner_colors[0], 1, -1),
        ((x1, y1), corner_colors[1], -1, -1),
        ((x1, y0), corner_colors[2], -1, 1),
        ((x0, y0), corner_colors[3], 1, 1),
    ]:
        cv2.line(scene, (cx, cy), (cx + sx * 110, cy), color, 9)
        cv2.line(scene, (cx, cy), (cx, cy + sy * 110), color, 9)

    origin = (x0, y1)
    origin_color = (40, 40, 230)
    cv2.drawMarker(scene, origin, origin_color, cv2.MARKER_CROSS, 44, 4)
    cv2.circle(scene, origin, 22, origin_color, 3)
    cv2.putText(
        scene,
        "0,0",
        (origin[0] - 12, origin[1] - 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        origin_color,
        2,
        cv2.LINE_AA,
    )
    for index, x in enumerate(range(x0, x1 + 1, 40)):
        length = 20 if index % 5 == 0 else 10
        cv2.line(scene, (x, y0 + 6), (x, y0 + 6 + length), (235, 235, 235), 2)
    return scene


def _ideal_coordinates() -> tuple[np.ndarray, np.ndarray]:
    """The rectilinear scene pixel for every sensor pixel.

    Inverts the radial lens model with Newton iterations so the
    corrected frame reproduces the rectilinear scene exactly. The
    synthetic lens only uses radial terms.
    """
    width, height = FISHEYE_SIZE
    fx = FISHEYE_CAMERA_MATRIX[0, 0]
    fy = FISHEYE_CAMERA_MATRIX[1, 1]
    cx = FISHEYE_CAMERA_MATRIX[0, 2]
    cy = FISHEYE_CAMERA_MATRIX[1, 2]
    k1, k2, _p1, _p2, k3 = FISHEYE_DISTORTION
    cols, rows = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
    )
    x = (cols - cx) / fx
    y = (rows - cy) / fy
    radius = np.hypot(x, y)
    ideal_radius = radius.copy()
    for _ in range(30):
        r2 = ideal_radius * ideal_radius
        radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        slope = 1 + 3 * k1 * r2 + 5 * k2 * r2**2 + 7 * k3 * r2**3
        ideal_radius -= (ideal_radius * radial - radius) / np.maximum(
            slope, 1e-9
        )
    safe_radius = np.maximum(radius, 1e-12)
    scale = np.where(radius > 1e-12, ideal_radius / safe_radius, 1.0)
    map_x = fx * x * scale + cx + FISHEYE_PADDING
    map_y = fy * y * scale + cy + FISHEYE_PADDING
    return map_x, map_y


def _distort_scene(scene: np.ndarray) -> np.ndarray:
    """The sensor view of a rectilinear scene through the wide lens."""
    map_x, map_y = _ideal_coordinates()
    return cv2.remap(
        scene,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=FISHEYE_BACKGROUND,
    )


def parse_target(target: str) -> dict | None:
    """Parse target into a handler config, or None for the settings page."""
    parts = target.split(":")
    # machine-settings:camera -> None (page screenshot)
    # machine-settings:camera:image-settings -> dialog
    # machine-settings:camera:calibration-wizard:card -> wizard
    if len(parts) <= 2:
        return None
    sub = ":".join(parts[2:])
    if sub.startswith("lens-calibration:wizard-"):
        wizard_page = sub.split(":wizard-")[1] if ":wizard-" in sub else ""
        if wizard_page not in WIZARD_PAGES:
            logger.error(f"Unknown wizard page: {wizard_page}")
            return None
        return {"type": "wizard", "page": wizard_page}
    if sub == "fisheye-compensation":
        return {"type": "fisheye"}
    if sub in DIALOGS:
        return {"type": "dialog", "key": sub}
    logger.error(f"Unknown target: {target}")
    return None


def take_fisheye_screenshot(parent_dialog):
    """The alignment view of a wide-angle camera with lens correction.

    The mock frame is a bed that fills the sensor image. Before the
    content-preserving correction, the live view cropped the bed edges
    and origin; the screenshot is the manual regression check that they
    stay visible.
    """
    camera, controller = add_mock_camera(parent_dialog)
    if not controller:
        logger.error("Failed to create mock camera controller")
        return

    result = CalibrationResult(
        camera_matrix=FISHEYE_CAMERA_MATRIX,
        distortion_coeffs=FISHEYE_DISTORTION,
        rms_error=0.42,
        image_size=FISHEYE_SIZE,
        num_frames_used=12,
    )
    scene = _build_fisheye_scene()
    raw = _distort_scene(scene)

    def _apply():
        camera.set_calibration_result(result)
        processed = controller._process_frame(raw)
        with controller._frame_lock:
            controller._raw_image_data = raw
            controller._image_data = processed
        controller._running = True
        controller.image_captured.send(controller)

    run_on_main_thread(_apply)
    time.sleep(0.5)

    dialog = None

    def _open():
        nonlocal dialog
        dialog = CameraAlignmentDialog(parent_dialog, controller)
        dialog.present()
        return dialog

    dialog = run_on_main_thread(_open)
    time.sleep(1.0)

    def _hide_info():
        dialog._widget.info_box.hide()

    run_on_main_thread(_hide_info)
    time.sleep(0.25)

    try:
        subprocess.run(
            [
                "xdotool",
                "search",
                "--name",
                "Image Alignment",
                "windowactivate",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        time.sleep(0.25)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        logger.warning("xdotool not available, relying on window focus")

    take_screenshot()

    def _close():
        dialog.close()

    run_on_main_thread(_close)
    time.sleep(0.25)


def add_mock_camera(dialog):
    """Add a mock camera, select it in the list, and inject mock image."""
    machine = dialog.machine

    def _add():
        camera = Camera(
            "Test Camera", "mock-device-0", camera_id="mock-device-0"
        )
        camera.enabled = True
        machine.add_camera(camera)
        return camera

    camera = run_on_main_thread(_add)
    time.sleep(0.5)

    camera_page = dialog.camera_page
    list_box = camera_page.camera_list_editor.list_box

    def _select():
        row = list_box.get_row_at_index(0)
        if row:
            list_box.select_row(row)

    run_on_main_thread(_select)
    time.sleep(0.25)

    controller = get_context().camera_mgr.get_controller("mock-device-0")
    if controller:
        inject_mock_image(controller)
    return camera, controller


def setup_camera_page(dialog):
    """Ensure a mock camera exists and is selected on the camera page."""
    machine = dialog.machine

    def _has_camera():
        return len(machine.cameras) > 0

    if not run_on_main_thread(_has_camera):
        return add_mock_camera(dialog)

    controller = get_context().camera_mgr.get_controller("mock-device-0")
    if controller:
        inject_mock_image(controller)
    return None, controller


def _iter_descendants(widget):
    """Yield widget and all of its descendants, depth-first."""
    child = widget.get_first_child()
    while child:
        yield child
        yield from _iter_descendants(child)
        child = child.get_next_sibling()


def _scroll_camera_page_to_bottom(dialog):
    """Scroll the camera page so its bottommost group is visible.

    The value is pinned repeatedly rather than set once, because the
    page scrolls smoothly and a single set is only captured in-flight.
    """

    def _find_adjustment():
        for widget in _iter_descendants(dialog.camera_page):
            if isinstance(widget, Gtk.ScrolledWindow):
                adjustment = widget.get_vadjustment()
                if adjustment.get_upper() > adjustment.get_page_size():
                    return adjustment
        return None

    def _scroll():
        adjustment = _find_adjustment()
        if adjustment is None:
            logger.warning("No scroll adjustment found for the camera page")
            return
        remaining = [30]

        def _pin():
            adjustment.set_value(adjustment.get_upper())
            remaining[0] -= 1
            return remaining[0] > 0

        GLib.timeout_add(50, _pin)

    run_on_main_thread(_scroll)


def take_wizard_screenshot(parent_dialog, wizard_page: str):
    """Open the lens calibration wizard directly and take a screenshot."""

    _camera, controller = add_mock_camera(parent_dialog)
    if not controller:
        logger.error("Failed to create mock camera controller")
        return

    wizard = None

    def _open_wizard():
        nonlocal wizard
        wizard = CameraWizard(parent_dialog, controller)
        wizard.present()
        return wizard

    wizard = run_on_main_thread(_open_wizard)
    time.sleep(0.5)

    def _choose_automatic():
        # image settings -> lens choice -> (automatic) -> card -> capture
        choice = wizard._pages["lens_choice"]
        choice._on_branch_clicked(choice._automatic_btn)

    run_on_main_thread(_choose_automatic)
    time.sleep(0.5)

    if wizard_page == "capture":
        run_on_main_thread(lambda: wizard._navigate_to("capture"))
        time.sleep(0.5)

    # Activate the wizard window so it is the topmost window for
    # the capture
    try:
        subprocess.run(
            [
                "xdotool",
                "search",
                "--name",
                "Camera Wizard",
                "windowactivate",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        time.sleep(0.25)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        logger.warning("xdotool not available, relying on window focus")

    take_screenshot()

    def _cleanup():
        wizard.close()

    run_on_main_thread(_cleanup)
    time.sleep(0.25)


@restore_config
def main():
    target_info = parse_target(TARGET)
    time.sleep(0.25)
    dialog = open_machine_settings(win, PAGE)
    time.sleep(0.25)

    if target_info is None:
        camera, controller = setup_camera_page(dialog)
        camera = camera or (controller.config if controller else None)
        if camera is not None:
            width_mm, height_mm = dialog.machine.axis_extents
            align_mock_camera(camera, width_mm, height_mm)
            # Show the outside-workspace settings in their enabled state.
            camera.outside_view_enabled = True
        _scroll_camera_page_to_bottom(dialog)
        time.sleep(1.8)
        take_screenshot()
        time.sleep(0.25)
        app.quit_idle()
        return

    if target_info["type"] == "wizard":
        take_wizard_screenshot(dialog, target_info["page"])
        time.sleep(0.25)
        app.quit_idle()
        return

    if target_info["type"] == "fisheye":
        take_fisheye_screenshot(dialog)
        time.sleep(0.25)
        app.quit_idle()
        return

    config = DIALOGS.get(target_info["key"])
    if config is None:
        logger.error(f"Unknown camera dialog target: {target_info['key']}")
        app.quit_idle()
        return

    _camera, controller = add_mock_camera(dialog)
    if not controller:
        logger.error("Failed to create mock camera controller")
        app.quit_idle()
        return

    def _open():
        d = config["dialog_cls"](dialog, controller)
        d.present()
        return d

    camera_dialog = run_on_main_thread(_open)
    time.sleep(0.5)
    take_screenshot()

    def _close():
        camera_dialog.close()

    run_on_main_thread(_close)
    time.sleep(0.25)
    app.quit_idle()


main()

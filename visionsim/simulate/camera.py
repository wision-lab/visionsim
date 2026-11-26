from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt


def perspective_intrinsics(
    *,
    lens: float,
    sensor_width: float,
    sensor_height: float,
    sensor_fit: str,
    width: int,
    height: int,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> dict[str, float]:
    """Compute pinhole intrinsics from Blender's perspective camera settings.

    Mirrors Blender's own sensor-fit rule: ``AUTO`` always uses the sensor width as the
    fitting dimension and chooses the image axis with the larger resolution; ``HORIZONTAL``
    uses the width; ``VERTICAL`` uses the height. Pixels are assumed square.

    Args:
        lens: Camera focal length in millimetres.
        sensor_width: Sensor width in millimetres.
        sensor_height: Sensor height in millimetres.
        sensor_fit: One of ``"AUTO"``, ``"HORIZONTAL"`` or ``"VERTICAL"``.
        width: Rendered image width in pixels, after ``resolution_percentage``.
        height: Rendered image height in pixels, after ``resolution_percentage``.
        shift_x: Blender horizontal lens shift in sensor units.
        shift_y: Blender vertical lens shift in sensor units.

    Returns:
        dict[str, float]: ``fl_x``, ``fl_y``, ``cx``, ``cy`` and the shift values in pixels.

    Raises:
        ValueError: If a dimension, focal length or sensor size is not positive, or if
            ``sensor_fit`` is not understood.
    """
    fit = sensor_fit.upper()
    if fit not in {"AUTO", "HORIZONTAL", "VERTICAL"}:
        raise ValueError(f"Expected sensor_fit to be AUTO, HORIZONTAL or VERTICAL, got {sensor_fit!r}.")
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {width}x{height}.")
    if lens <= 0:
        raise ValueError(f"Lens focal length must be positive, got {lens}.")
    if sensor_width <= 0 or sensor_height <= 0:
        raise ValueError(f"Sensor dimensions must be positive, got {sensor_width}x{sensor_height}.")
    if not math.isfinite(shift_x) or not math.isfinite(shift_y):
        raise ValueError(f"Shift values must be finite, got ({shift_x}, {shift_y}).")

    if fit == "HORIZONTAL":
        sensor_size = sensor_width
        horizontal_fit = True
    elif fit == "VERTICAL":
        sensor_size = sensor_height
        horizontal_fit = False
    else:
        # Blender's AUTO always uses the sensor width as the fitting dimension and
        # selects the image axis with the larger resolution. Mirrors
        # BKE_camera_params_compute_viewplane / BKE_camera_sensor_fit:
        # https://projects.blender.org/blender/blender/src/branch/main/source/blender/blenkernel/intern/camera.cc
        # and Cycles' blender_camera_horizontal_fit:
        # https://projects.blender.org/blender/blender/src/branch/main/intern/cycles/blender/camera.cpp
        sensor_size = sensor_width
        horizontal_fit = width > height

    fit_resolution = width if horizontal_fit else height
    focal = fit_resolution * lens / sensor_size
    shift_x_px = shift_x * fit_resolution
    shift_y_px = shift_y * fit_resolution

    return {
        "fl_x": float(focal),
        "fl_y": float(focal),
        "cx": float(width / 2 - shift_x_px),
        "cy": float(height / 2 + shift_y_px),
        "shift_x": float(shift_x_px),
        "shift_y": float(shift_y_px),
    }


def _fisheye_sensor_dimensions(
    *,
    sensor_width: float,
    sensor_height: float,
    sensor_fit: str,
    width: int,
    height: int,
    pixel_aspect_x: float = 1.0,
    pixel_aspect_y: float = 1.0,
) -> tuple[float, float]:
    """Compute the effective sensor size for panoramic fisheye cameras.

    Panoramic fisheye/equisolid cameras in Cycles and EEVEE 5.3+ do not use the
    perspective fit rule. They fit the sensor to the rendered aspect ratio,
    including pixel aspect, and return the effective sensor rectangle in
    millimetres. Blender exposes the render resolution and sensor settings, but
    not the effective rectangle Cycles computes for panoramic cameras; this
    reproduces that calculation. Mirrors ``blender_camera_sync`` in the
    `Cycles camera source
    <https://projects.blender.org/blender/blender/src/branch/main/intern/cycles/blender/camera.cpp>`__.

    Args:
        sensor_width: Sensor width in millimetres.
        sensor_height: Sensor height in millimetres.
        sensor_fit: One of ``"AUTO"``, ``"HORIZONTAL"`` or ``"VERTICAL"``.
        width: Rendered image width in pixels, after ``resolution_percentage``.
        height: Rendered image height in pixels, after ``resolution_percentage``.
        pixel_aspect_x: Horizontal pixel aspect ratio.
        pixel_aspect_y: Vertical pixel aspect ratio.

    Returns:
        tuple[float, float]: Effective sensor width and height in millimetres.

    Raises:
        ValueError: If a dimension, sensor size or pixel aspect is not positive, or if
            ``sensor_fit`` is not understood.
    """
    fit = sensor_fit.upper()
    if fit not in {"AUTO", "HORIZONTAL", "VERTICAL"}:
        raise ValueError(f"Expected sensor_fit to be AUTO, HORIZONTAL or VERTICAL, got {sensor_fit!r}.")
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {width}x{height}.")
    if sensor_width <= 0 or sensor_height <= 0:
        raise ValueError(f"Sensor dimensions must be positive, got {sensor_width}x{sensor_height}.")
    if pixel_aspect_x <= 0 or pixel_aspect_y <= 0:
        raise ValueError(f"Pixel aspect ratios must be positive, got ({pixel_aspect_x}, {pixel_aspect_y}).")
    if not math.isfinite(pixel_aspect_x) or not math.isfinite(pixel_aspect_y):
        raise ValueError(f"Pixel aspect ratios must be finite, got ({pixel_aspect_x}, {pixel_aspect_y}).")

    fit_x = width * pixel_aspect_x
    fit_y = height * pixel_aspect_y

    if fit == "HORIZONTAL":
        sensor_size = sensor_width
        horizontal_fit = True
    elif fit == "VERTICAL":
        sensor_size = sensor_height
        horizontal_fit = False
    else:
        sensor_size = sensor_width
        horizontal_fit = fit_x > fit_y

    if horizontal_fit:
        return float(sensor_size), float(sensor_size * fit_y / fit_x)
    return float(sensor_size * fit_x / fit_y), float(sensor_size)


def perspective_depth_to_range(
    depth: npt.NDArray[np.floating],
    *,
    fl_x: float,
    fl_y: float,
    cx: float,
    cy: float,
) -> npt.NDArray[np.floating]:
    """Convert perspective camera-space Z depth to Euclidean range.

    Blender's perspective depth pass is Z along the view axis. iToF and similar
    sensors measure range, so each pixel must be corrected by its ray direction.

    ``cx``/``cy`` must be the final principal point, including any lens shift.
    Use :func:`perspective_intrinsics`; it folds ``shift_x``/``shift_y`` into
    ``cx``/``cy``, so no separate shift arguments are needed here.

    Args:
        depth: Z depth map of shape ``(height, width)``.
        fl_x: Focal length in pixels along X.
        fl_y: Focal length in pixels along Y.
        cx: Principal point X in pixels, including lens shift.
        cy: Principal point Y in pixels, including lens shift.

    Returns:
        npt.NDArray[np.floating]: Euclidean range with the same shape as ``depth``.

    Raises:
        ValueError: If ``depth`` is not 2D or a focal length is not positive.
    """
    if depth.ndim != 2:
        raise ValueError(f"Expected a 2D depth map, got shape {depth.shape}.")
    if fl_x <= 0 or fl_y <= 0:
        raise ValueError(f"Focal lengths must be positive, got ({fl_x}, {fl_y}).")

    rows, cols = np.indices(depth.shape)
    x = (cols - cx) / fl_x
    y = (rows - cy) / fl_y
    return depth * np.sqrt(1.0 + x * x + y * y)

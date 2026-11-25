from __future__ import annotations

import math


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

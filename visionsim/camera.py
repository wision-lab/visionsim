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
        lens (float): Camera focal length in millimetres.
        sensor_width (float): Sensor width in millimetres.
        sensor_height (float): Sensor height in millimetres.
        sensor_fit (str): One of ``"AUTO"``, ``"HORIZONTAL"`` or ``"VERTICAL"``.
        width (int): Rendered image width in pixels, after ``resolution_percentage``.
        height (int): Rendered image height in pixels, after ``resolution_percentage``.
        shift_x (float): Blender horizontal lens shift in sensor units.
        shift_y (float): Blender vertical lens shift in sensor units.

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
        sensor_width (float): Sensor width in millimetres.
        sensor_height (float): Sensor height in millimetres.
        sensor_fit (str): One of ``"AUTO"``, ``"HORIZONTAL"`` or ``"VERTICAL"``.
        width (int): Rendered image width in pixels, after ``resolution_percentage``.
        height (int): Rendered image height in pixels, after ``resolution_percentage``.
        pixel_aspect_x (float): Horizontal pixel aspect ratio.
        pixel_aspect_y (float): Vertical pixel aspect ratio.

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


def _fit_opencv_fisheye(
    *,
    k0: float,
    k1: float,
    k2: float,
    k3: float,
    k4: float,
    fov: float,
    sensor_width: float,
    sensor_height: float,
    sensor_fit: str,
    width: int,
    height: int,
    pixel_aspect_x: float = 1.0,
    pixel_aspect_y: float = 1.0,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> dict[str, float]:
    r"""Fit Blender's :math:`\theta(r)` fisheye polynomial to OpenCV's :math:`r(\theta)` model.

    Blender stores angle as a quartic of sensor radius. OpenCV stores pixel
    radius as :math:`fl \theta (1 + k_1 \theta^2 + \dots + k_4 \theta^8)`. Both
    are linear in the coefficients, so one least-squares solve fits focal
    length and distortion together.

    Args:
        k0 (float): Blender polynomial constant term.
        k1 (float): Blender polynomial linear coefficient.
        k2 (float): Blender polynomial quadratic coefficient.
        k3 (float): Blender polynomial cubic coefficient.
        k4 (float): Blender polynomial quartic coefficient.
        fov (float): Panoramic field of view in radians.
        sensor_width (float): Sensor width in millimetres.
        sensor_height (float): Sensor height in millimetres.
        sensor_fit (str): One of ``"AUTO"``, ``"HORIZONTAL"`` or ``"VERTICAL"``.
        width (int): Rendered image width in pixels, after ``resolution_percentage``.
        height (int): Rendered image height in pixels, after ``resolution_percentage``.
        pixel_aspect_x (float): Horizontal pixel aspect ratio.
        pixel_aspect_y (float): Vertical pixel aspect ratio.
        shift_x (float): Blender horizontal lens shift.
        shift_y (float): Blender vertical lens shift.

    Returns:
        dict[str, float]: OpenCV fisheye intrinsics plus ``focal_scale`` and
        ``max_error_px``.

    Raises:
        ValueError: If the source polynomial is invalid, non-monotonic, or exceeds pi.
    """
    if abs(k0) > 1e-4:
        raise ValueError(f"Expected k0 near zero, got {k0}.")
    if k1 >= 0:
        raise ValueError(f"Expected negative k1, got {k1}.")
    if fov <= 0 or not math.isfinite(fov):
        raise ValueError(f"Field of view must be positive and finite, got {fov}.")

    eff_w, eff_h = _fisheye_sensor_dimensions(
        sensor_width=sensor_width,
        sensor_height=sensor_height,
        sensor_fit=sensor_fit,
        width=width,
        height=height,
        pixel_aspect_x=pixel_aspect_x,
        pixel_aspect_y=pixel_aspect_y,
    )

    sensor_radius = math.hypot(eff_w / 2, eff_h / 2)
    radius = np.linspace(0.0, sensor_radius, 1024)
    theta = -(k0 + k1 * radius + k2 * radius**2 + k3 * radius**3 + k4 * radius**4)
    return _fit_opencv_fisheye_from_mapping(
        radius=radius,
        theta=theta,
        fov=fov,
        eff_w=eff_w,
        eff_h=eff_h,
        width=width,
        height=height,
        shift_x=shift_x,
        shift_y=shift_y,
    )


def _fit_opencv_fisheye_from_mapping(
    *,
    radius: npt.NDArray[np.floating],
    theta: npt.NDArray[np.floating],
    fov: float,
    eff_w: float,
    eff_h: float,
    width: int,
    height: int,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> dict[str, float]:
    """Fit OpenCV fisheye intrinsics to sampled Blender ``theta(r)`` pairs.

    Panoramic lens shift is relative to the full image, not the effective-sensor
    fit dimension: positive ``shift_x`` moves the principal point left, positive
    ``shift_y`` moves it down.
    """
    if not np.all(np.diff(theta) > 0):
        raise ValueError("Blender fisheye polynomial is not monotonic.")
    if theta[-1] > math.pi:
        raise ValueError(f"Blender fisheye polynomial exceeds pi radians ({theta[-1]}).")

    keep = theta <= fov / 2
    if keep.sum() < 5:
        raise ValueError("Fisheye field of view leaves too few fit samples.")
    theta = theta[keep]
    pixel_radius = radius[keep] * width / eff_w

    powers = np.stack([theta, theta**3, theta**5, theta**7, theta**9], axis=1)
    coefficients, *_ = np.linalg.lstsq(powers, pixel_radius, rcond=None)
    fl_x = float(coefficients[0])
    if fl_x <= 0 or not math.isfinite(fl_x):
        raise ValueError(f"Fisheye fit produced invalid focal length {fl_x}.")

    k1_out, k2_out, k3_out, k4_out = (float(value) for value in coefficients[1:] / fl_x)
    max_error_px = float(np.max(np.abs(powers @ coefficients - pixel_radius)))

    focal_scale = fl_x * eff_w / width
    return {
        "fl_x": fl_x,
        "fl_y": float(focal_scale * height / eff_h),
        "cx": float((0.5 - shift_x) * width),
        "cy": float((0.5 + shift_y) * height),
        "k1": k1_out,
        "k2": k2_out,
        "k3": k3_out,
        "k4": k4_out,
        "focal_scale": float(focal_scale),
        "max_error_px": max_error_px,
    }


def _fit_blender_fisheye(
    *,
    fl_x: float,
    fl_y: float,
    k1: float,
    k2: float,
    k3: float,
    k4: float,
    fov: float,
    sensor_width: float,
    sensor_height: float,
    sensor_fit: str,
    width: int,
    height: int,
    pixel_aspect_x: float = 1.0,
    pixel_aspect_y: float = 1.0,
) -> dict[str, float]:
    r"""Fit OpenCV's :math:`r(\theta)` model back to Blender's :math:`\theta(r)` polynomial.

    Args:
        fl_x (float): OpenCV focal length in pixels along X.
        fl_y (float): OpenCV focal length in pixels along Y.
        k1 (float): OpenCV radial coefficient.
        k2 (float): OpenCV radial coefficient.
        k3 (float): OpenCV radial coefficient.
        k4 (float): OpenCV radial coefficient.
        fov (float): Panoramic field of view in radians.
        sensor_width (float): Sensor width in millimetres.
        sensor_height (float): Sensor height in millimetres.
        sensor_fit (str): One of ``"AUTO"``, ``"HORIZONTAL"`` or ``"VERTICAL"``.
        width (int): Rendered image width in pixels, after ``resolution_percentage``.
        height (int): Rendered image height in pixels, after ``resolution_percentage``.
        pixel_aspect_x (float): Horizontal pixel aspect ratio.
        pixel_aspect_y (float): Vertical pixel aspect ratio.

    Returns:
        dict[str, float]: Blender ``k0..k4`` plus ``max_error_px``.

    Raises:
        ValueError: If the focal lengths are inconsistent with the effective
            sensor, or the sampled mapping is not monotonic.
    """
    if fl_x <= 0 or fl_y <= 0 or not math.isfinite(fl_x) or not math.isfinite(fl_y):
        raise ValueError(f"Focal lengths must be positive and finite, got ({fl_x}, {fl_y}).")
    if fov <= 0 or not math.isfinite(fov):
        raise ValueError(f"Field of view must be positive and finite, got {fov}.")

    eff_w, eff_h = _fisheye_sensor_dimensions(
        sensor_width=sensor_width,
        sensor_height=sensor_height,
        sensor_fit=sensor_fit,
        width=width,
        height=height,
        pixel_aspect_x=pixel_aspect_x,
        pixel_aspect_y=pixel_aspect_y,
    )
    focal_scale_x = fl_x * eff_w / width
    focal_scale_y = fl_y * eff_h / height
    if not math.isclose(focal_scale_x, focal_scale_y, rel_tol=1e-6):
        raise ValueError(f"Focal lengths imply different sensor focal scales: {focal_scale_x} vs {focal_scale_y}.")
    focal_scale = (focal_scale_x + focal_scale_y) / 2

    theta = np.linspace(0.0, fov / 2, 1024)
    theta_d = theta * (1 + k1 * theta**2 + k2 * theta**4 + k3 * theta**6 + k4 * theta**8)
    radius = focal_scale * theta_d
    if np.any(np.diff(radius) <= 0):
        raise ValueError("OpenCV fisheye mapping is not monotonic.")

    sensor_radius = math.hypot(eff_w / 2, eff_h / 2)
    keep = radius <= sensor_radius
    if keep.sum() < 5:
        raise ValueError("Effective sensor leaves too few samples for the reverse fit.")
    theta = theta[keep]
    radius = radius[keep]
    pixel_radius = radius * fl_x / focal_scale

    powers = np.stack([np.ones_like(radius), radius, radius**2, radius**3, radius**4], axis=1)
    coefficients, *_ = np.linalg.lstsq(powers, theta, rcond=None)
    theta_fit = powers @ coefficients
    theta_fit_d = theta_fit * (1 + k1 * theta_fit**2 + k2 * theta_fit**4 + k3 * theta_fit**6 + k4 * theta_fit**8)
    max_error_px = float(np.max(np.abs(fl_x * theta_fit_d - pixel_radius)))

    k0, k1_out, k2_out, k3_out, k4_out = (float(-value) for value in coefficients)
    return {
        "k0": k0,
        "k1": k1_out,
        "k2": k2_out,
        "k3": k3_out,
        "k4": k4_out,
        "max_error_px": max_error_px,
    }


def _invert_fisheye_radial(theta_d: npt.NDArray[np.floating], k1: float, k2: float, k3: float, k4: float) -> npt.NDArray[np.floating]:
    """Invert OpenCV's radial polynomial for per-pixel unprojection.

    The fit functions produce OpenCV coefficients from Blender's projection. They do
    not map a distorted pixel radius back to a viewing angle.
    """
    theta = theta_d.copy()
    for _ in range(10):
        theta2 = theta * theta
        f = theta * (1 + k1 * theta2 + k2 * theta2**2 + k3 * theta2**3 + k4 * theta2**4) - theta_d
        df = 1 + 3 * k1 * theta2 + 5 * k2 * theta2**2 + 7 * k3 * theta2**3 + 9 * k4 * theta2**4
        theta -= f / df
        if np.all(np.abs(f) < 1e-8):
            break
    return theta


def _perspective_depth_to_points(
    depth: npt.NDArray[np.floating],
    xx: npt.NDArray[np.floating],
    yy: npt.NDArray[np.floating],
    *,
    fl_x: float,
    fl_y: float,
    cx: float,
    cy: float,
) -> npt.NDArray[np.floating]:
    """Project perspective depth at pixel coordinates to camera-space points."""
    z = -depth
    return np.stack([-(xx - cx) * z / fl_x, (yy - cy) * z / fl_y, z], axis=-1)


def perspective_depth_to_points(
    depth: npt.NDArray[np.floating],
    *,
    fl_x: float,
    fl_y: float,
    cx: float,
    cy: float,
) -> npt.NDArray[np.floating]:
    """Unproject perspective camera-space Z depth to camera-space points.

    Args:
        depth (npt.NDArray[np.floating]): Z depth map of shape ``(height, width)``.
        fl_x (float): Focal length in pixels along X.
        fl_y (float): Focal length in pixels along Y.
        cx (float): Principal point X in pixels, including lens shift.
        cy (float): Principal point Y in pixels, including lens shift.

    Returns:
        npt.NDArray[np.floating]: Camera-space points of shape ``(height, width, 3)``.

    Raises:
        ValueError: If ``depth`` is not 2D or a focal length is not positive.
    """
    if depth.ndim != 2:
        raise ValueError(f"Expected a 2D depth map, got shape {depth.shape}.")
    if fl_x <= 0 or fl_y <= 0:
        raise ValueError(f"Focal lengths must be positive, got ({fl_x}, {fl_y}).")

    rows, cols = np.indices(depth.shape)
    return _perspective_depth_to_points(depth, cols, rows, fl_x=fl_x, fl_y=fl_y, cx=cx, cy=cy)


def _fisheye_depth_to_points(
    depth: npt.NDArray[np.floating],
    xx: npt.NDArray[np.floating],
    yy: npt.NDArray[np.floating],
    *,
    fl_x: float,
    fl_y: float,
    cx: float,
    cy: float,
    k1: float,
    k2: float,
    k3: float,
    k4: float,
) -> npt.NDArray[np.floating]:
    """Unproject fisheye range at pixel coordinates to camera-space points."""
    dx = (xx - cx) / fl_x
    dy = (yy - cy) / fl_y
    theta_d = np.hypot(dx, dy)
    theta = _invert_fisheye_radial(theta_d, k1, k2, k3, k4)
    scale = np.divide(depth * np.sin(theta), theta_d, out=np.zeros_like(depth), where=theta_d != 0)
    return np.stack([scale * dx, -scale * dy, -depth * np.cos(theta)], axis=-1)


def fisheye_depth_to_points(
    depth: npt.NDArray[np.floating],
    *,
    fl_x: float,
    fl_y: float,
    cx: float,
    cy: float,
    k1: float = 0.0,
    k2: float = 0.0,
    k3: float = 0.0,
    k4: float = 0.0,
) -> npt.NDArray[np.floating]:
    """Unproject fisheye Euclidean range to camera-space points.

    Args:
        depth (npt.NDArray[np.floating]): Range map of shape ``(height, width)``.
        fl_x (float): Focal length in pixels along X.
        fl_y (float): Focal length in pixels along Y.
        cx (float): Principal point X in pixels, including lens shift.
        cy (float): Principal point Y in pixels, including lens shift.
        k1 (float): First radial distortion coefficient. Defaults to 0.
        k2 (float): Second radial distortion coefficient. Defaults to 0.
        k3 (float): Third radial distortion coefficient. Defaults to 0.
        k4 (float): Fourth radial distortion coefficient. Defaults to 0.

    Returns:
        npt.NDArray[np.floating]: Camera-space points of shape ``(height, width, 3)``.

    Raises:
        ValueError: If ``depth`` is not 2D or a focal length is not positive.
    """
    if depth.ndim != 2:
        raise ValueError(f"Expected a 2D depth map, got shape {depth.shape}.")
    if fl_x <= 0 or fl_y <= 0:
        raise ValueError(f"Focal lengths must be positive, got ({fl_x}, {fl_y}).")

    rows, cols = np.indices(depth.shape)
    return _fisheye_depth_to_points(
        depth, cols, rows, fl_x=fl_x, fl_y=fl_y, cx=cx, cy=cy, k1=k1, k2=k2, k3=k3, k4=k4
    )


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
        depth (npt.NDArray[np.floating]): Z depth map of shape ``(height, width)``.
        fl_x (float): Focal length in pixels along X.
        fl_y (float): Focal length in pixels along Y.
        cx (float): Principal point X in pixels, including lens shift.
        cy (float): Principal point Y in pixels, including lens shift.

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

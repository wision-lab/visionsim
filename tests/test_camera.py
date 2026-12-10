import math

import numpy as np
import pytest

from visionsim.camera import (
    _fisheye_sensor_dimensions,
    _fit_blender_fisheye,
    _fit_opencv_fisheye,
    fisheye_depth_to_points,
    perspective_depth_to_points,
    perspective_depth_to_range,
    perspective_intrinsics,
)


@pytest.mark.parametrize(
    ("width", "height", "sensor_fit", "expected_fl"),
    [
        (800, 400, "AUTO", 800 * 50 / 36),
        (800, 400, "HORIZONTAL", 800 * 50 / 36),
        (800, 400, "VERTICAL", 400 * 50 / 24),
        (400, 800, "AUTO", 800 * 50 / 36),
        (400, 800, "HORIZONTAL", 400 * 50 / 36),
        (400, 800, "VERTICAL", 800 * 50 / 24),
        (50, 50, "AUTO", 50 * 50 / 36),
    ],
)
def test_perspective_intrinsics_focal(width, height, sensor_fit, expected_fl):
    info = perspective_intrinsics(
        lens=50,
        sensor_width=36,
        sensor_height=24,
        sensor_fit=sensor_fit,
        width=width,
        height=height,
    )

    assert info["fl_x"] == pytest.approx(expected_fl)
    assert info["fl_y"] == pytest.approx(expected_fl)
    assert info["cx"] == pytest.approx(width / 2)
    assert info["cy"] == pytest.approx(height / 2)
    assert info["shift_x"] == 0
    assert info["shift_y"] == 0


def test_perspective_intrinsics_scales_with_resolution_percentage():
    full = perspective_intrinsics(
        lens=50, sensor_width=36, sensor_height=24, sensor_fit="HORIZONTAL", width=800, height=400
    )
    half = perspective_intrinsics(
        lens=50, sensor_width=36, sensor_height=24, sensor_fit="HORIZONTAL", width=400, height=200
    )

    assert half["fl_x"] == pytest.approx(full["fl_x"] / 2)
    assert half["fl_y"] == pytest.approx(full["fl_y"] / 2)
    assert half["cx"] == pytest.approx(full["cx"] / 2)
    assert half["cy"] == pytest.approx(full["cy"] / 2)


@pytest.mark.parametrize(
    ("width", "height", "sensor_fit", "shift_x", "shift_y", "expected_cx", "expected_cy", "fit_res"),
    [
        (800, 400, "AUTO", 0.1, 0.1, 320, 280, 800),
        (800, 400, "VERTICAL", 0.1, 0.1, 360, 240, 400),
        (400, 800, "AUTO", 0.1, 0.1, 120, 480, 800),
    ],
)
def test_perspective_intrinsics_shift(width, height, sensor_fit, shift_x, shift_y, expected_cx, expected_cy, fit_res):
    info = perspective_intrinsics(
        lens=50,
        sensor_width=36,
        sensor_height=24,
        sensor_fit=sensor_fit,
        width=width,
        height=height,
        shift_x=shift_x,
        shift_y=shift_y,
    )

    assert info["cx"] == pytest.approx(expected_cx)
    assert info["cy"] == pytest.approx(expected_cy)
    assert info["shift_x"] == pytest.approx(shift_x * fit_res)
    assert info["shift_y"] == pytest.approx(shift_y * fit_res)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"sensor_fit": "SIDEWAYS"}, "sensor_fit"),
        ({"width": 0}, "Image dimensions"),
        ({"height": -1}, "Image dimensions"),
        ({"lens": 0}, "focal length"),
        ({"sensor_width": 0}, "Sensor dimensions"),
        ({"sensor_height": -1}, "Sensor dimensions"),
        ({"shift_x": float("nan")}, "Shift values"),
    ],
)
def test_perspective_intrinsics_rejects_invalid_input(kwargs, message):
    args = {
        "lens": 50,
        "sensor_width": 36,
        "sensor_height": 24,
        "sensor_fit": "AUTO",
        "width": 800,
        "height": 400,
    } | kwargs

    with pytest.raises(ValueError, match=message):
        perspective_intrinsics(**args)


@pytest.mark.parametrize(
    ("width", "height", "sensor_fit", "pixel_aspect_x", "pixel_aspect_y", "expected"),
    [
        (800, 400, "AUTO", 1.0, 1.0, (36.0, 18.0)),
        (400, 800, "AUTO", 1.0, 1.0, (18.0, 36.0)),
        (800, 800, "AUTO", 1.0, 1.0, (36.0, 36.0)),
        (800, 400, "AUTO", 2.0, 1.0, (36.0, 9.0)),
        (400, 800, "AUTO", 1.0, 2.0, (9.0, 36.0)),
        (800, 400, "HORIZONTAL", 1.0, 1.0, (36.0, 18.0)),
        (800, 400, "VERTICAL", 1.0, 1.0, (48.0, 24.0)),
        (400, 800, "HORIZONTAL", 1.0, 1.0, (36.0, 72.0)),
    ],
)
def test_fisheye_sensor_dimensions(width, height, sensor_fit, pixel_aspect_x, pixel_aspect_y, expected):
    assert _fisheye_sensor_dimensions(
        sensor_width=36,
        sensor_height=24,
        sensor_fit=sensor_fit,
        width=width,
        height=height,
        pixel_aspect_x=pixel_aspect_x,
        pixel_aspect_y=pixel_aspect_y,
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"sensor_fit": "SIDEWAYS"}, "sensor_fit"),
        ({"width": 0}, "Image dimensions"),
        ({"height": -1}, "Image dimensions"),
        ({"sensor_width": 0}, "Sensor dimensions"),
        ({"sensor_height": -1}, "Sensor dimensions"),
        ({"pixel_aspect_x": 0}, "Pixel aspect"),
        ({"pixel_aspect_y": -1}, "Pixel aspect"),
        ({"pixel_aspect_x": float("nan")}, "Pixel aspect"),
    ],
)
def test_fisheye_sensor_dimensions_rejects_invalid_input(kwargs, message):
    args = {
        "sensor_width": 36,
        "sensor_height": 24,
        "sensor_fit": "AUTO",
        "width": 800,
        "height": 400,
    } | kwargs

    with pytest.raises(ValueError, match=message):
        _fisheye_sensor_dimensions(**args)


def test_fit_opencv_fisheye_exact_equidistant():
    focal_mm = 50.0
    result = _fit_opencv_fisheye(
        k0=0.0,
        k1=-1 / focal_mm,
        k2=0.0,
        k3=0.0,
        k4=0.0,
        fov=3.14,
        sensor_width=36.0,
        sensor_height=24.0,
        sensor_fit="AUTO",
        width=800,
        height=400,
    )

    assert result["fl_x"] == pytest.approx(focal_mm * 800 / 36)
    assert result["fl_y"] == pytest.approx(focal_mm * 400 / 18)
    assert result["k1"] == pytest.approx(0, abs=1e-12)
    assert result["max_error_px"] == pytest.approx(0, abs=1e-9)


def test_fit_opencv_fisheye_shift_maps_principal_point():
    result = _fit_opencv_fisheye(
        k0=0.0,
        k1=-1 / 50,
        k2=0.0,
        k3=0.0,
        k4=0.0,
        fov=3.14,
        sensor_width=36.0,
        sensor_height=24.0,
        sensor_fit="AUTO",
        width=800,
        height=400,
        shift_x=0.1,
        shift_y=-0.1,
    )

    assert result["cx"] == pytest.approx(320.0)
    assert result["cy"] == pytest.approx(160.0)


def test_fit_opencv_fisheye_polynomial():
    result = _fit_opencv_fisheye(
        k0=0.0,
        k1=-1 / 50,
        k2=0.0,
        k3=1e-6,
        k4=0.0,
        fov=3.14,
        sensor_width=36.0,
        sensor_height=24.0,
        sensor_fit="AUTO",
        width=800,
        height=400,
    )

    assert result["max_error_px"] < 0.1
    assert result["cx"] == pytest.approx(400)
    assert result["cy"] == pytest.approx(200)
    assert all(math.isfinite(result[key]) for key in ("fl_x", "fl_y", "k1", "k2", "k3", "k4"))


@pytest.mark.parametrize(
    ("sensor_fit", "width", "height", "pixel_aspect_x"),
    [
        ("AUTO", 800, 400, 1.0),
        ("AUTO", 400, 800, 1.0),
        ("HORIZONTAL", 800, 400, 1.0),
        ("VERTICAL", 800, 400, 1.0),
        ("AUTO", 800, 400, 2.0),
        ("AUTO", 400, 200, 1.0),
    ],
)
def test_fit_opencv_fisheye_matches_blender_projection(sensor_fit, width, height, pixel_aspect_x):
    fov = 3.14
    k = (0.0, -1 / 50, 0.0, 1e-6, 0.0)
    result = _fit_opencv_fisheye(
        k0=k[0],
        k1=k[1],
        k2=k[2],
        k3=k[3],
        k4=k[4],
        fov=fov,
        sensor_width=36.0,
        sensor_height=24.0,
        sensor_fit=sensor_fit,
        width=width,
        height=height,
        pixel_aspect_x=pixel_aspect_x,
    )
    eff_w, eff_h = _fisheye_sensor_dimensions(
        sensor_width=36.0,
        sensor_height=24.0,
        sensor_fit=sensor_fit,
        width=width,
        height=height,
        pixel_aspect_x=pixel_aspect_x,
    )

    errors = []
    for radius in np.linspace(0.0, math.hypot(eff_w / 2, eff_h / 2), 32):
        theta = -(k[0] + k[1] * radius + k[2] * radius**2 + k[3] * radius**3 + k[4] * radius**4)
        if theta > fov / 2:
            continue
        theta_d = theta * (
            1 + result["k1"] * theta**2 + result["k2"] * theta**4 + result["k3"] * theta**6 + result["k4"] * theta**8
        )
        for phi in np.linspace(0.0, 2 * math.pi, 8, endpoint=False):
            blender_u = result["cx"] + radius * math.cos(phi) * width / eff_w
            blender_v = result["cy"] + radius * math.sin(phi) * height / eff_h
            opencv_u = result["cx"] + result["fl_x"] * theta_d * math.cos(phi)
            opencv_v = result["cy"] + result["fl_y"] * theta_d * math.sin(phi)
            errors.append(math.hypot(opencv_u - blender_u, opencv_v - blender_v))

    assert errors
    assert max(errors) < 0.1


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"k0": 1e-3}, "k0"),
        ({"k1": 0.0}, "negative k1"),
        ({"fov": 0.0}, "Field of view"),
        ({"k3": 1e-3}, "not monotonic"),
        ({"k3": -1e-3}, "exceeds pi"),
    ],
)
def test_fit_opencv_fisheye_rejects_invalid_polynomial(kwargs, message):
    args = {
        "k0": 0.0,
        "k1": -1 / 50,
        "k2": 0.0,
        "k3": 0.0,
        "k4": 0.0,
        "fov": 3.14,
        "sensor_width": 36.0,
        "sensor_height": 24.0,
        "sensor_fit": "AUTO",
        "width": 800,
        "height": 400,
    } | kwargs

    with pytest.raises(ValueError, match=message):
        _fit_opencv_fisheye(**args)


def test_fit_blender_fisheye_roundtrip():
    forward = _fit_opencv_fisheye(
        k0=0.0,
        k1=-1 / 50,
        k2=0.0,
        k3=1e-6,
        k4=0.0,
        fov=3.14,
        sensor_width=36.0,
        sensor_height=24.0,
        sensor_fit="AUTO",
        width=800,
        height=400,
    )
    reverse = _fit_blender_fisheye(
        fl_x=forward["fl_x"],
        fl_y=forward["fl_y"],
        k1=forward["k1"],
        k2=forward["k2"],
        k3=forward["k3"],
        k4=forward["k4"],
        fov=3.14,
        sensor_width=36.0,
        sensor_height=24.0,
        sensor_fit="AUTO",
        width=800,
        height=400,
    )

    assert reverse["k0"] == pytest.approx(0, abs=1e-8)
    assert reverse["k1"] == pytest.approx(-1 / 50, rel=1e-6)
    assert reverse["k3"] == pytest.approx(1e-6, rel=1e-5)
    assert reverse["max_error_px"] < 1e-4


def test_fit_blender_fisheye_matches_opencv_mapping():
    fov = 3.14
    forward = _fit_opencv_fisheye(
        k0=0.0,
        k1=-1 / 50,
        k2=0.0,
        k3=1e-6,
        k4=0.0,
        fov=fov,
        sensor_width=36.0,
        sensor_height=24.0,
        sensor_fit="AUTO",
        width=800,
        height=400,
    )
    reverse = _fit_blender_fisheye(
        fl_x=forward["fl_x"],
        fl_y=forward["fl_y"],
        k1=forward["k1"],
        k2=forward["k2"],
        k3=forward["k3"],
        k4=forward["k4"],
        fov=fov,
        sensor_width=36.0,
        sensor_height=24.0,
        sensor_fit="AUTO",
        width=800,
        height=400,
    )

    eff_w, eff_h = _fisheye_sensor_dimensions(
        sensor_width=36.0,
        sensor_height=24.0,
        sensor_fit="AUTO",
        width=800,
        height=400,
    )
    sensor_radius = math.hypot(eff_w / 2, eff_h / 2)
    errors = []
    for theta in np.linspace(0.0, fov / 2, 64):
        theta_d = theta * (
            1 + forward["k1"] * theta**2 + forward["k2"] * theta**4 + forward["k3"] * theta**6 + forward["k4"] * theta**8
        )
        radius = forward["focal_scale"] * theta_d
        if radius > sensor_radius:
            continue
        theta_blender = -(
            reverse["k0"]
            + reverse["k1"] * radius
            + reverse["k2"] * radius**2
            + reverse["k3"] * radius**3
            + reverse["k4"] * radius**4
        )
        errors.append(abs(theta_blender - theta) * forward["fl_x"])

    assert max(errors) < 0.1


def test_fit_blender_fisheye_rejects_inconsistent_focals():
    with pytest.raises(ValueError, match="different sensor focal scales"):
        _fit_blender_fisheye(
            fl_x=1000.0,
            fl_y=1100.0,
            k1=0.0,
            k2=0.0,
            k3=0.0,
            k4=0.0,
            fov=3.14,
            sensor_width=36.0,
            sensor_height=24.0,
            sensor_fit="AUTO",
            width=800,
            height=400,
        )


def test_perspective_depth_to_range():
    depth = np.full((4, 6), 2.0)
    result = perspective_depth_to_range(depth, fl_x=2.0, fl_y=2.0, cx=3.0, cy=2.0)

    assert result.shape == depth.shape
    assert result[2, 3] == pytest.approx(2.0)
    assert result[0, 0] == pytest.approx(2.0 * np.sqrt(1 + (3 / 2) ** 2 + (2 / 2) ** 2))


def test_perspective_depth_to_range_uses_shifted_principal_point():
    intrinsics = perspective_intrinsics(
        lens=50,
        sensor_width=36,
        sensor_height=24,
        sensor_fit="AUTO",
        width=10,
        height=10,
        shift_x=0.2,
        shift_y=0.1,
    )
    assert intrinsics["cx"] == pytest.approx(3)
    assert intrinsics["cy"] == pytest.approx(6)

    depth = np.full((10, 10), 2.0)
    result = perspective_depth_to_range(
        depth,
        fl_x=intrinsics["fl_x"],
        fl_y=intrinsics["fl_y"],
        cx=intrinsics["cx"],
        cy=intrinsics["cy"],
    )

    assert result[6, 3] == pytest.approx(2.0)


def test_perspective_depth_to_range_preserves_nonfinite():
    depth = np.array([[np.inf, np.nan], [1.0, 2.0]])
    result = perspective_depth_to_range(depth, fl_x=2.0, fl_y=2.0, cx=0.5, cy=0.5)

    assert np.isinf(result[0, 0])
    assert np.isnan(result[0, 1])
    assert np.isfinite(result[1]).all()


@pytest.mark.parametrize(
    ("depth", "fl_x", "fl_y", "message"),
    [
        (np.zeros((2, 2, 1)), 1.0, 1.0, "2D depth map"),
        (np.zeros((2, 2)), 0.0, 1.0, "Focal lengths"),
        (np.zeros((2, 2)), 1.0, -1.0, "Focal lengths"),
    ],
)
def test_perspective_depth_to_range_rejects_invalid_input(depth, fl_x, fl_y, message):
    with pytest.raises(ValueError, match=message):
        perspective_depth_to_range(depth, fl_x=fl_x, fl_y=fl_y, cx=0.0, cy=0.0)


def test_perspective_depth_to_points():
    depth = np.full((4, 6), 2.0)
    points = perspective_depth_to_points(depth, fl_x=2.0, fl_y=2.0, cx=3.0, cy=2.0)

    assert points.shape == (4, 6, 3)
    assert points[2, 3] == pytest.approx([0.0, 0.0, -2.0])


def test_fisheye_depth_to_points_preserves_range():
    depth = np.full((4, 6), 2.0)
    points = fisheye_depth_to_points(depth, fl_x=2.0, fl_y=2.0, cx=3.0, cy=2.0)

    assert points.shape == (4, 6, 3)
    assert points[2, 3] == pytest.approx([0.0, 0.0, -2.0])
    assert np.linalg.norm(points, axis=-1) == pytest.approx(np.full((4, 6), 2.0))

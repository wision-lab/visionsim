import numpy as np
import pytest

from visionsim.simulate.camera import _fisheye_sensor_dimensions, perspective_depth_to_range, perspective_intrinsics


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
def test_perspective_intrinsics_shift(
    width, height, sensor_fit, shift_x, shift_y, expected_cx, expected_cy, fit_res
):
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

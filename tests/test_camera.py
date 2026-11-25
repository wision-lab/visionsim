import pytest

from visionsim.simulate.camera import perspective_intrinsics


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

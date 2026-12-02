import logging

import imageio.v3 as iio
import numpy as np
import pytest

from visionsim.dataset import Dataset
from visionsim.emulate.dtof import (
    DtoFFrames,
    albedo_from_color,
    ambient_from_rgb,
    calculate_transients,
    depth_from_pass,
    emulate_dtof,
    radial_from_z,
)
from visionsim.utils.color import srgb_to_linearrgb, to_grayscale


def test_depth_squeezes_singleton_axes_and_keeps_values():
    depth = np.arange(6, dtype=np.float64).reshape(2, 3, 1)
    out = depth_from_pass(depth)
    assert out.shape == (2, 3) and out.dtype == np.float32
    assert np.array_equal(out, depth[..., 0])
    assert depth_from_pass(depth[..., 0][None]).shape == (2, 3)
    assert depth_from_pass(depth[:1, :, 0]).shape == (1, 3)  # a one-row image is not squeezed away


def test_depth_rejects_multichannel():
    with pytest.raises(ValueError, match="shape"):
        depth_from_pass(np.zeros((2, 3, 3)))


def test_depth_marks_missed_rays_as_no_surface():
    out = depth_from_pass(np.array([[2.0, 1e10, 3.0]], np.float32))
    assert out[0, 0] == 2.0 and out[0, 2] == 3.0
    assert np.isinf(out[0, 1])
    # A missed ray contributes ambient only, not a wrapped signal return.
    tr = calculate_transients(out, np.ones_like(out), n_tbins=8, max_depth=10.0, signal_photons=1.0, ambient_photons=0.0)
    assert tr[1].sum().item() == 0.0 and tr[0].sum().item() > 0.0


def test_albedo_is_linear_gray_clipped_to_unit_range():
    color = np.zeros((1, 4, 3), np.float32)
    color[0, 0] = 1.0
    color[0, 1] = 2.0  # authored above unit reflectance
    color[0, 2] = -1e-5  # numerical noise
    color[0, 3] = (0.5, 0.25, 0.0)
    albedo, above_one = albedo_from_color(color)
    assert albedo.shape == (1, 4) and albedo.dtype == np.float32
    assert albedo[0, 0] == pytest.approx(1.0) and albedo[0, 1] == 1.0 and albedo[0, 2] == 0.0
    assert albedo[0, 3] == pytest.approx(to_grayscale(color)[0, 3])  # no linearization by default
    assert above_one == pytest.approx(0.25)


def test_albedo_linearizes_srgb_when_asked():
    rgb = np.zeros((1, 3, 3), np.uint8)
    rgb[0, 0] = 255
    rgb[0, 1] = 128
    albedo, above_one = albedo_from_color(rgb, srgb=True)
    expected = to_grayscale(srgb_to_linearrgb((rgb / 255.0).astype(float)))
    assert np.allclose(albedo, expected, atol=1e-6)
    assert albedo[0, 1] == pytest.approx(0.2158, abs=1e-3)  # sRGB 128 is about 0.22 linear
    assert albedo[0, 2] == 0.0 and above_one == 0.0
    assert albedo_from_color(rgb, srgb=False)[0][0, 1] == pytest.approx(128 / 255)


def test_ambient_linearizes_srgb_like_albedo():
    rgb = np.zeros((1, 3, 3), np.uint8)
    rgb[0, 0] = 255
    rgb[0, 1] = 128
    out = ambient_from_rgb(rgb)
    assert out.dtype == np.float32
    assert np.array_equal(out, albedo_from_color(rgb, srgb=True)[0])
    assert out[0, 1] == pytest.approx(0.2158, abs=1e-3)
    assert ambient_from_rgb(rgb, srgb=False)[0, 1] == pytest.approx(128 / 255)


def _write_passes(root, rgbs, albedos, depths):
    """Write ``png`` frames, float ``npy`` albedo maps and ``npy`` depth maps under ``root``."""
    for name in ("rgb", "albedo", "depths"):
        (root / name).mkdir(parents=True)
    for i, (rgb, albedo, depth) in enumerate(zip(rgbs, albedos, depths)):
        iio.imwrite(root / "rgb" / f"{i:04}.png", rgb)
        np.save(root / "albedo" / f"{i:04}.npy", albedo[None])
        np.save(root / "depths" / f"{i:04}.npy", depth[None])
    return root / "rgb", root / "albedo", root / "depths"


def make_inputs(tmp_path, n=2, h=4, w=5, albedo_value=0.5):
    rng = np.random.default_rng(0)
    rgbs = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for _ in range(n)]
    albedos = [np.full((h, w, 3), albedo_value, np.float32) for _ in range(n)]
    depths = [rng.uniform(1.0, 5.0, (h, w, 1)).astype(np.float32) for _ in range(n)]
    return *_write_passes(tmp_path, rgbs, albedos, depths), rgbs, depths


def load(rgb_dir, albedo_dir, depth_dir):
    return DtoFFrames.from_root(
        rgb_dir, albedo_dir, depth_dir, pattern="*.png", albedo_pattern="*.npy", depth_pattern="*.npy"
    )


def test_signal_albedo_comes_from_diffuse_pass_and_ambient_from_rgb(tmp_path):
    rgb_dir, albedo_dir, depth_dir, rgbs, depths = make_inputs(tmp_path)
    frames = load(rgb_dir, albedo_dir, depth_dir)
    assert len(frames) == 2
    for i in range(2):
        depth, albedo, ambient = frames[i]
        assert depth.shape == albedo.shape == ambient.shape == (4, 5)
        assert np.array_equal(depth, depths[i][..., 0])
        assert np.allclose(albedo, 0.5, atol=1e-6)  # the diffuse pass, linear float: used as stored
        assert np.array_equal(ambient, ambient_from_rgb(rgbs[i]))  # the sRGB frame, linearized
        assert not np.allclose(albedo, ambient)


def test_frames_use_depth_file_path_from_metadata(tmp_path, write_dataset):
    root = write_dataset(tmp_path / "ds", depths=[2.0, 3.0], size=8)
    albedo_dir = tmp_path / "albedo"
    albedo_dir.mkdir()
    for i in range(2):
        np.save(albedo_dir / f"{i:04}.npy", np.full((1, 8, 8, 3), 0.25, np.float32))
    frames = DtoFFrames(Dataset.from_path(root), Dataset.from_pattern(albedo_dir, "*.npy"))
    depth, albedo, ambient = frames[1]
    assert depth.shape == albedo.shape == ambient.shape == (8, 8)
    assert np.allclose(depth, 3.0) and np.allclose(albedo, 0.25)


def test_frames_without_any_depth_source_raise(tmp_path, write_dataset):
    root = write_dataset(tmp_path / "ds", frames=1)
    albedo_dir = tmp_path / "albedo"
    albedo_dir.mkdir()
    np.save(albedo_dir / "0000.npy", np.ones((1, 32, 32, 3), np.float32))
    frames = DtoFFrames(Dataset.from_path(root), Dataset.from_pattern(albedo_dir, "*.npy"))
    with pytest.raises(ValueError, match="no depth_file_path"):
        frames[0]


PINHOLE = {"fl_x": 2.0, "fl_y": 2.0, "cx": 2.5, "cy": 2.5}  # a 5 x 5 image, focal length 2 pixels


def test_radial_distance_is_unchanged_on_the_optical_axis_and_longer_off_it():
    flat_wall = np.full((5, 5), 2.0, np.float32)
    radial = radial_from_z(flat_wall, PINHOLE)
    assert radial.dtype == np.float32
    assert radial[2, 2] == pytest.approx(2.0)  # pixel centre on the principal point
    assert radial[0, 0] == pytest.approx(2.0 * np.sqrt(3.0))  # slopes (-1, -1)
    assert radial[0, 2] == pytest.approx(2.0 * np.sqrt(2.0))  # slope (0, -1)
    # A flat wall gives circular contours: symmetric about the centre and growing outwards.
    assert np.allclose(radial, radial[::-1]) and np.allclose(radial, radial[:, ::-1]) and np.allclose(radial, radial.T)
    assert radial[2, 2] < radial[2, 1] < radial[2, 0]


def test_radial_distance_keeps_missed_rays_infinite():
    depth = np.full((5, 5), 2.0, np.float32)
    depth[1, 1] = np.inf
    radial = radial_from_z(depth, PINHOLE)
    assert np.isinf(radial[1, 1]) and np.isfinite(radial[0, 0])


@pytest.mark.parametrize(
    ("fit", "expected_focal"),
    [(None, 4.0), ("AUTO", 4.0), ("HORIZONTAL", 4.0), ("VERTICAL", 3.0)],
)
def test_radial_distance_focal_length_follows_the_sensor_fit(fit, expected_focal):
    # A landscape image, as VisionSIM stores it: fl_y is fl_x scaled by the aspect ratio, not a true focal length.
    intrinsics = {"fl_x": 4.0, "fl_y": 3.0, "cx": 2.5, "cy": 1.5, "sensor_fit": fit}
    depth = np.full((3, 5), 1.0, np.float32)
    expected = np.sqrt(
        1
        + ((np.arange(5) + 0.5 - 2.5) / expected_focal) ** 2
        + ((np.arange(3) + 0.5 - 1.5) / expected_focal)[:, None] ** 2
    )
    assert np.allclose(radial_from_z(depth, intrinsics), expected, atol=1e-6)


def test_radial_distance_rejects_missing_intrinsics_and_distortion():
    depth = np.ones((5, 5), np.float32)
    with pytest.raises(ValueError, match="missing"):
        radial_from_z(depth, {"fl_x": 2.0})
    with pytest.raises(ValueError, match="distortion"):
        radial_from_z(depth, {**PINHOLE, "k1": 0.1})
    radial_from_z(depth, {**PINHOLE, "k1": None, "k2": 0.0})  # unset or zero coefficients are fine


def test_frames_default_to_z_depth_and_convert_to_radial_on_request(tmp_path, write_dataset):
    root = write_dataset(tmp_path / "ds", depths=[2.0], size=8)
    albedo_dir = tmp_path / "albedo"
    albedo_dir.mkdir()
    np.save(albedo_dir / "0000.npy", np.full((1, 8, 8, 3), 0.25, np.float32))
    kwargs = {"frames": Dataset.from_path(root), "albedos": Dataset.from_pattern(albedo_dir, "*.npy")}
    default = DtoFFrames(**kwargs)[0][0]
    radial = DtoFFrames(**kwargs, distance="radial")[0][0]
    assert np.array_equal(default, DtoFFrames(**kwargs, distance="z")[0][0])
    assert np.allclose(default, 2.0)  # a flat wall has the same Z-depth everywhere
    assert radial.min() >= 2.0 and radial.max() > 2.0
    assert np.allclose(radial, radial_from_z(default, Dataset.from_path(root)[0][1]))


def test_frames_reject_unknown_distance(tmp_path):
    rgb_dir, albedo_dir, depth_dir, *_ = make_inputs(tmp_path)
    with pytest.raises(ValueError, match="distance"):
        DtoFFrames.from_root(rgb_dir, albedo_dir, depth_dir, pattern="*.png", distance="euclid")


def test_loose_files_without_camera_metadata_only_support_z_depth(tmp_path):
    rgb_dir, albedo_dir, depth_dir, *_ = make_inputs(tmp_path)
    kwargs = {"pattern": "*.png", "albedo_pattern": "*.npy", "depth_pattern": "*.npy"}
    DtoFFrames.from_root(rgb_dir, albedo_dir, depth_dir, **kwargs)[0]
    radial = DtoFFrames.from_root(rgb_dir, albedo_dir, depth_dir, distance="radial", **kwargs)
    with pytest.raises(ValueError, match="intrinsics"):
        radial[0]


def test_patterns_require_a_depth_directory(tmp_path):
    rgb_dir, albedo_dir, *_ = make_inputs(tmp_path)
    with pytest.raises(ValueError, match="depth_dir"):
        DtoFFrames.from_root(rgb_dir, albedo_dir, pattern="*.png")


def test_frames_reject_mismatched_lengths(tmp_path):
    rgb_dir, albedo_dir, depth_dir, *_ = make_inputs(tmp_path, n=2)
    rgb, albedo, depth = (
        Dataset.from_pattern(rgb_dir, "*.png"),
        Dataset.from_pattern(albedo_dir, "*.npy"),
        Dataset.from_pattern(depth_dir, "*.npy"),
    )
    with pytest.raises(ValueError, match="albedo datasets have different lengths"):
        DtoFFrames(rgb, Dataset.from_pattern(albedo_dir, "0000.npy"), depth)
    with pytest.raises(ValueError, match="depth datasets have different lengths"):
        DtoFFrames(rgb, albedo, Dataset.from_pattern(depth_dir, "0000.npy"))


def test_frames_reject_mismatched_shapes(tmp_path):
    rgb_dir, albedo_dir, depth_dir = _write_passes(
        tmp_path,
        [np.zeros((4, 5, 3), np.uint8)],
        [np.ones((4, 5, 3), np.float32)],
        [np.ones((3, 5, 1), np.float32)],
    )
    with pytest.raises(ValueError, match="Shape mismatch"):
        load(rgb_dir, albedo_dir, depth_dir)[0]


def test_frames_warn_once_when_albedo_is_clipped(tmp_path, caplog):
    frames = load(*make_inputs(tmp_path, albedo_value=2.0)[:3])
    with caplog.at_level(logging.WARNING, logger="visionsim.emulate.dtof.data"):
        frames[0]
        frames[1]
    assert len([r for r in caplog.records if "exceed 1" in r.message]) == 1


def test_frames_do_not_warn_for_unit_range_albedo(tmp_path, caplog):
    frames = load(*make_inputs(tmp_path)[:3])
    with caplog.at_level(logging.WARNING, logger="visionsim.emulate.dtof.data"):
        frames[0]
    assert not caplog.records


def test_frame_feeds_emulate_dtof(tmp_path):
    depth, albedo, ambient = load(*make_inputs(tmp_path)[:3])[0]
    out = emulate_dtof(
        depth, albedo, ambient, n_tbins=32, max_depth=10.0, n_pulses=50, model="forward", ambient_photons=1.0
    )
    assert out.shape == (4, 5, 32)
    assert np.isfinite(out).all()

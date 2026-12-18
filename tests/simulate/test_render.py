import itertools
import json
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import imageio.v3
import numpy as np
import OpenEXR
import pytest

from tests.conftest import _blender_version
from tests.simulate.pano_setup_service import SERVICE_PATH
from visionsim.cli import dataset as dataset_cli
from visionsim.dataset import Dataset, Metadata
from visionsim.simulate.blender import INDEX_PADDING, ITEMS_PER_SUBFOLDER, BlenderClient, BlenderClients
from visionsim.simulate.config import ThermalConfig


@pytest.mark.parametrize(
    "gt_type",
    [
        "composites",
        "frames",
        "depths",
        "normals",
        "flows",
        "segmentations",
        "previews/depths",
        "previews/normals",
        "previews/flows/forward",
        "previews/segmentations",
        "previews/materials",
        "materials",
        "diffuse/color",
        "diffuse/direct",
        "diffuse/indirect",
        # "diffuse/light",
        "specular/color",
        "specular/direct",
        "specular/indirect",
        # "specular/light",
        "transmission/color",
        "transmission/direct",
        "transmission/indirect",
        "emission",
        "points",
        "previews/points",
        "temperature",
        "previews/temperature",
        "thermal_radiance",
    ],
)
def test_render_layout(cube_dataset, gt_type):
    assert not (cube_dataset / "transforms.json").exists()
    assert not (cube_dataset / "transforms.db").exists()

    subdir = cube_dataset / gt_type
    assert subdir.exists()
    assert not (subdir / "transforms.json").exists()
    assert (subdir / "transforms.db").exists()

    if gt_type in ("frames", "composites") or "previews" in gt_type:
        assert len(list(subdir.glob("**/*.png"))) == 5
    else:
        assert len(list(subdir.glob("**/*.exr"))) == 5


def test_materials_preview_keeps_id_hue(cube_dataset):
    """Regression: shading must not collapse the ID hue to a grey ramp."""
    frames = sorted((cube_dataset / "previews" / "materials").glob("**/*.png"))
    assert frames

    colors = np.concatenate([imageio.v3.imread(frame)[..., :3].reshape(-1, 3).astype(np.int16) for frame in frames])
    non_grey = (colors[:, 0] != colors[:, 1]) | (colors[:, 1] != colors[:, 2])
    assert non_grey.any(), "materials preview contains only grey pixels"


@pytest.mark.parametrize("id_type", ["materials", "segmentations"])
def test_id_indices(cube_dataset, id_type):
    """Every assigned ID maps to a name, and no raw pass value exceeds the table."""
    indices = json.loads((cube_dataset / id_type / "indices.json").read_text())
    assert sorted(map(int, indices)) == list(range(1, len(indices) + 1))

    for exr in (cube_dataset / id_type).glob("**/*.exr"):
        assert Dataset.load_data(exr, auto_collapse=True).max() <= len(indices)


@pytest.mark.parametrize(
    "subdir, channels",
    [
        ("depths", ["V"]),
        ("normals", ["RGB"]),
        ("flows", ["RGBA"]),
        ("segmentations", ["V"]),
        ("materials", ["V"]),
        ("diffuse/color", ["RGB"]),
        ("diffuse/direct", ["RGB"]),
        ("diffuse/indirect", ["RGB"]),
        # ("diffuse/light", ["RGB"]),
        ("specular/color", ["RGB"]),
        ("specular/direct", ["RGB"]),
        ("specular/indirect", ["RGB"]),
        # ("specular/light", ["RGB"]),
        ("transmission/color", ["RGB"]),
        ("transmission/direct", ["RGB"]),
        ("transmission/indirect", ["RGB"]),
        ("emission", ["RGB"]),
        ("points", ["RGB"]),
        ("temperature", ["V"]),
        ("thermal_radiance", ["V"]),
    ],
)
def test_groundtruth_exrs(cube_dataset, subdir, channels):
    for file in cube_dataset.glob(f"{subdir}/**/*.exr"):
        with OpenEXR.File(str(file)) as f:
            # Before v4 exr's couldn't be single channel, they were saved as
            # RGB with duplicated channels.
            if channels == ["V"] and "V" not in f.channels():
                assert "RGB" in f.channels()
                data = f.channels()["RGB"].pixels.transpose(2, 0, 1)
                assert all(np.allclose(a, b) for a, b in itertools.pairwise(data))
                channels = ["RGB"]
            else:
                assert list(f.channels().keys()) == channels

            for channel in channels:
                assert np.issubdtype(f.channels()[channel].pixels.dtype, np.floating)


@pytest.mark.parametrize(
    "subdir, shape, auto_collapse",
    [
        ("depths", (50, 50, 1), True),
        ("normals", (50, 50, 3), False),
        ("flows", (50, 50, 4), False),
        ("segmentations", (50, 50, 1), True),
        ("materials", (50, 50, 1), True),
        ("diffuse/color", (50, 50, 3), False),
        ("diffuse/direct", (50, 50, 3), False),
        ("diffuse/indirect", (50, 50, 3), False),
        # ("diffuse/light", (50, 50, 3)),
        ("specular/color", (50, 50, 3), False),
        ("specular/direct", (50, 50, 3), False),
        ("specular/indirect", (50, 50, 3), False),
        # ("specular/light", (50, 50, 3)),
        ("transmission/color", (50, 50, 3), False),
        ("transmission/direct", (50, 50, 3), False),
        ("transmission/indirect", (50, 50, 3), False),
        ("emission", (50, 50, 3), False),
        ("points", (50, 50, 3), False),
        ("temperature", (50, 50, 1), True),
        ("thermal_radiance", (50, 50, 1), True),
    ],
)
def test_load_exrs(cube_dataset, subdir, shape, auto_collapse):
    for file in cube_dataset.glob(f"{subdir}/**/*.exr"):
        assert Dataset.load_data(file, auto_collapse=auto_collapse).shape == shape


def test_perspective_points_reproject_to_source_pixels(cube_dataset):
    """Check rendered points, saved poses, and intrinsics agree on image orientation."""
    points_meta = Metadata.load(cube_dataset / "points" / "transforms.db")
    depths_meta = Metadata.load(cube_dataset / "depths" / "transforms.db")
    depths = {frame.file_path: frame for frame in depths_meta.frames}

    errors = []
    for frame in points_meta.frames:
        points = Dataset.load_data(cube_dataset / "points" / frame.file_path)
        depth = np.squeeze(Dataset.load_data(cube_dataset / "depths" / depths[frame.file_path].file_path))

        pose = np.asarray(frame.transform_matrix)
        camera_points = (points - pose[:3, 3]) @ pose[:3, :3]
        camera_points *= np.array([1.0, -1.0, -1.0])

        valid = (
            (depth > 0)
            & (depth < 1e6)
            & (np.linalg.norm(points, axis=-1) > 1e-2)
            & np.isfinite(camera_points).all(axis=-1)
            & (camera_points[..., 2] > 0)
        )
        fl_x = frame.fl_x if frame.fl_x is not None else points_meta.fl_x
        fl_y = frame.fl_y if frame.fl_y is not None else points_meta.fl_y
        cx = frame.cx if frame.cx is not None else points_meta.cx
        cy = frame.cy if frame.cy is not None else points_meta.cy
        h = frame.h if frame.h is not None else points_meta.h
        w = frame.w if frame.w is not None else points_meta.w
        u = fl_x * camera_points[..., 0] / camera_points[..., 2] + cx
        v = fl_y * camera_points[..., 1] / camera_points[..., 2] + cy

        rows, cols = np.indices((h, w))
        errors.extend(np.abs(u[valid] - (cols[valid] + 0.5)))
        errors.extend(np.abs(v[valid] - (rows[valid] + 0.5)))

    assert errors
    assert np.percentile(errors, 99) < 0.5


def test_pano_camera_info_declares_fisheye(tmp_path_factory, executable, pano_scene_factory):
    # A quartic term makes the fit error nontrivial; a k1-only lens is fit exactly.
    scene = pano_scene_factory("FISHEYE_LENS_POLYNOMIAL", fisheye_polynomial_k4=1e-7)
    tmpdir = tmp_path_factory.mktemp("camera-info")

    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(scene.resolve(), tmpdir.resolve())
        info = client.camera_info()

        assert info["type"] == "PANO"
        assert info["camera_model"] == "OPENCV_FISHEYE"
        assert info["fl_x"] > 0
        assert 0 < info["provenance"]["fit"]["max_error_px"] < 0.1


@pytest.mark.parametrize("panorama_type", ["FISHEYE_EQUIDISTANT", "FISHEYE_EQUISOLID"])
def test_fisheye_conversion_exports_opencv(tmp_path_factory, executable, pano_scene_factory, panorama_type):
    scene = pano_scene_factory(panorama_type, fisheye_lens=18.0)
    tmpdir = tmp_path_factory.mktemp("camera-info")

    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(scene.resolve(), tmpdir.resolve())
        info = client.camera_info()

        assert info["camera_model"] == "OPENCV_FISHEYE"
        assert info["fl_x"] > 0
        assert info["provenance"]["source"] == panorama_type
        assert info["provenance"]["blender_camera"]["fisheye_lens"] == 18.0
        assert info["provenance"]["fit"]["max_error_px"] < 0.1
        if panorama_type == "FISHEYE_EQUIDISTANT":
            fov = info["provenance"]["blender_camera"]["fisheye_fov"]
            assert info["fl_x"] == pytest.approx(info["w"] / fov)
            assert info["fl_y"] == pytest.approx(info["h"] / fov)
            assert all(info[key] == 0.0 for key in ("k1", "k2", "k3", "k4"))


def test_perspective_camera_info_declares_opencv(tmp_path_factory, executable):
    tmpdir = tmp_path_factory.mktemp("camera-info")
    scene = Path(__file__).parent.parent / "test_files" / "scenes" / "cube.blend"

    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(scene.resolve(), tmpdir.resolve())
        info = client.camera_info()

        assert info["type"] == "PERSP"
        assert info["camera_model"] == "OPENCV"
        assert info["fl_x"] == pytest.approx(512 * 50 / 36)
        assert info["fl_y"] == pytest.approx(512 * 50 / 36)
        assert info["cx"] == pytest.approx(256)
        assert info["cy"] == pytest.approx(256)
        assert not any(key in info for key in ("k1", "k2", "k3", "k4"))


def test_transforms_schema(cube_dataset):
    for path in cube_dataset.glob("**/*.db"):
        Metadata.load(path)


def test_data_paths_exist(cube_dataset):
    for db_path in cube_dataset.glob("**/*.db"):
        meta = Metadata.load(db_path)
        assert meta.frames, f"{db_path} has no frames"
        for frame in meta.frames:
            assert frame.file_path is not None, f"{db_path} has a frame with no data path"
            assert (db_path.parent / frame.file_path).exists(), f"{db_path}: {frame.file_path} missing"


def test_database_threading(tmp_path_factory, executable):
    tmpdir = tmp_path_factory.mktemp("renders")
    log_dir = tmp_path_factory.mktemp("logs")
    scene = Path(__file__).parent.parent / "test_files" / "scenes" / "cube.blend"

    # Spoof frames to bypass render, only save metadata, from a bunch of blender instances.
    # This forces a lot of database writes, which helps test for any potential "Database is locked" errors.
    with BlenderClients.spawn(
        jobs=min(os.cpu_count() or 5, 5), executable=executable, timeout=30, log=log_dir
    ) as clients:
        clients.initialize(scene.resolve(), tmpdir.resolve())
        clients.include_frames()
        clients.move_keyframes(scale=5)

        for idx in clients.common_animation_range():
            folder_index = f"{idx // ITEMS_PER_SUBFOLDER:04}"
            frame_index = f"{idx % ITEMS_PER_SUBFOLDER:0{INDEX_PADDING}}"
            frame = tmpdir / "frames" / folder_index / f"{frame_index}.png"
            frame.parent.mkdir(exist_ok=True, parents=True)
            frame.touch()
        clients.render_animation()


def test_move_keyframes_unwraps_rotations(tmp_path_factory, executable):
    """Scaling samples frames between keyframes, where a wrapped rotation turns the long way."""
    tmpdir = tmp_path_factory.mktemp("unwrap")
    scene = Path(__file__).parent.parent / "test_files" / "scenes" / "cube.blend"

    def z_rotation(angle: float) -> list[list[float]]:
        """A 4x4 world transform rotating about Z by ``angle`` radians."""
        cos, sin = np.cos(angle), np.sin(angle)
        return [
            [cos, -sin, 0, 0],
            [sin, cos, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ]

    def key_at(fcurve, frame: float):
        return next(k for k in fcurve.keyframe_points if round(k.co.x) == frame)

    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(scene.resolve(), tmpdir.resolve())
        # 3.5 radians lies past +/-pi, so blender stores it as -2.783: a wrap of more than pi.
        wrapped_frame = 10
        client.set_camera_keyframe(0, z_rotation(3.0))
        client.set_camera_keyframe(wrapped_frame, z_rotation(3.5))
        z_channel = next(
            fcurve
            for fcurve in client.iter_fcurves()
            if fcurve.data_path.endswith("rotation_euler")
            and fcurve.array_index == 2
            and any(round(k.co.x) == 0 for k in fcurve.keyframe_points)
        )
        assert abs(key_at(z_channel, wrapped_frame).co.y - 3.5) > np.pi

        client.move_keyframes(scale=2)

        assert key_at(z_channel, 2 * wrapped_frame).co.y == pytest.approx(3.5)


def test_metadata_roundtrip_from_db(cube_dataset):
    for path in cube_dataset.glob("**/*.db"):
        meta = Metadata.load(path)
        json_path = path.parent / "transforms.json"
        meta.save(json_path)

        assert Metadata.load(json_path).model_dump() == meta.model_dump()

        # Note: Other tests (eg: `test_dataset_merge`) glob this directory and expect a
        #   single metadata source, so clean up after ourselves.
        json_path.unlink()


def test_batch_render_matches_still(tmp_path, executable):
    """A multi-frame animation batch writes the same frame and metadata as a still."""
    scene = Path(__file__).parent.parent / "test_files" / "scenes" / "cube.blend"
    batch_root = tmp_path / "batch"
    still_root = tmp_path / "still"

    def prepare(client, root: Path) -> None:
        client.initialize(scene.resolve(), root.resolve())
        client.set_resolution(32, 32)
        client.move_keyframes(scale=1 / 5)
        client.set_animation_range(10, 12)
        client.cycles_settings(device_type="cpu", use_cpu=True, max_samples=1, use_denoising=False)
        client.include_composites()
        client.include_frames()

    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        prepare(client, batch_root)
        client.render_animation(frame_start=10, frame_end=11, allow_skips=False)

    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        prepare(client, still_root)
        client.render_frame(11, allow_skips=False)

    frame_name = f"{11:0{INDEX_PADDING}}.png"
    batch_frame = batch_root / "frames" / "0000" / frame_name
    still_frame = still_root / "frames" / "0000" / frame_name
    batch_composite = batch_root / "composites" / "0000" / frame_name
    still_composite = still_root / "composites" / "0000" / frame_name
    assert batch_frame.exists()
    assert still_frame.exists()
    assert batch_composite.exists()
    assert still_composite.exists()
    for batch_image_path, still_image_path in (
        (batch_frame, still_frame),
        (batch_composite, still_composite),
    ):
        diff = np.abs(imageio.v3.imread(batch_image_path).astype(int) - imageio.v3.imread(still_image_path).astype(int))
        assert diff.max() <= 2
        assert diff.mean() < 0.01

    batch_meta = Metadata.load(batch_root / "frames" / "transforms.db")
    still_meta = Metadata.load(still_root / "frames" / "transforms.db")
    assert len(batch_meta.frames) == 2
    assert len(still_meta.frames) == 1
    batch_frame_meta = next(frame for frame in batch_meta.frames if frame.file_path.name == batch_frame.name)
    still_frame_meta = still_meta.frames[0]
    assert batch_frame_meta.file_path == still_frame_meta.file_path
    assert np.allclose(batch_frame_meta.transform_matrix, still_frame_meta.transform_matrix)


def test_batch_render_multi_client(tmp_path, executable):
    """Two clients receive contiguous frame chunks and together render every frame once."""
    scene = Path(__file__).parent.parent / "test_files" / "scenes" / "cube.blend"

    with BlenderClients.spawn(jobs=2, executable=executable, timeout=30) as clients:
        clients.initialize(scene.resolve(), tmp_path.resolve())
        clients.set_resolution(16, 16)
        clients.move_keyframes(scale=1 / 5)
        clients.set_animation_range(10, 14)
        clients.cycles_settings(device_type="cpu", use_cpu=True, max_samples=1, use_denoising=False)
        clients.include_frames()
        clients.render_animation(frame_start=10, frame_end=13, allow_skips=False)

    frames = tmp_path / "frames"
    assert {path.name for path in frames.glob("0000/*.png")} == {"010.png", "011.png", "012.png", "013.png"}
    assert {frame.file_path for frame in Metadata.load(frames / "transforms.db").frames} == {
        Path("0000/010.png"),
        Path("0000/011.png"),
        Path("0000/012.png"),
        Path("0000/013.png"),
    }


def test_batch_render_frame_step(tmp_path, executable):
    """A non-unit frame step is rendered as one batch."""
    scene = Path(__file__).parent.parent / "test_files" / "scenes" / "cube.blend"
    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(scene.resolve(), tmp_path.resolve())
        client.set_resolution(16, 16)
        client.move_keyframes(scale=1 / 5)
        client.set_animation_range(10, 16)
        client.cycles_settings(device_type="cpu", use_cpu=True, max_samples=1, use_denoising=False)
        client.include_frames()
        client.render_animation(frame_start=10, frame_end=14, frame_step=2, allow_skips=False)

    frames = tmp_path / "frames"
    assert {path.name for path in frames.glob("0000/*.png")} == {"010.png", "012.png", "014.png"}
    assert {frame.file_path for frame in Metadata.load(frames / "transforms.db").frames} == {
        Path("0000/010.png"),
        Path("0000/012.png"),
        Path("0000/014.png"),
    }


def test_batch_render_crosses_subfolder(tmp_path, executable):
    """Batched output directories advance correctly at the 999 -> 1000 boundary."""
    scene = Path(__file__).parent.parent / "test_files" / "scenes" / "cube.blend"
    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(scene.resolve(), tmp_path.resolve())
        client.set_resolution(16, 16)
        client.set_animation_range(999, 1002)
        client.cycles_settings(device_type="cpu", use_cpu=True, max_samples=1, use_denoising=False)
        client.include_frames()
        client.render_animation(frame_start=999, frame_end=1001, allow_skips=False)

    frames = tmp_path / "frames"
    assert (frames / "0000" / "999.png").exists()
    assert (frames / "0001" / "000.png").exists()
    assert (frames / "0001" / "001.png").exists()
    paths = {frame.file_path for frame in Metadata.load(frames / "transforms.db").frames}
    assert paths == {Path("0000/999.png"), Path("0001/000.png"), Path("0001/001.png")}


def test_render_thermal(tmp_path_factory, executable):
    """End-to-end thermal render gate (M1 acceptance).

    Solves the heat-transfer FEM on the reused cube fixture, then renders the
    main RGB pass plus the thermal outputs and asserts that:
      * the radiance second-render pass did NOT clobber the main RGB ``frames/``,
      * ``temperature/`` ground-truth EXRs are written (single channel, Kelvin),
      * the inferno-colormap ``previews/temperature/`` PNGs are written, and
      * the gray-body ``thermal_radiance/`` EXRs are written as single-channel fields.

    N is the number of frames rendered by this gate.
    """
    N = 2

    out = tmp_path_factory.mktemp("renders")
    log_dir = tmp_path_factory.mktemp("logs")
    repo_scene = Path(__file__).parent.parent / "test_files" / "scenes" / "cube.blend"

    # Cache isolation: `prepare_thermal` derives its FEM solve-cache dir from the
    # *source* blend path (`<blend>.heatsim/`). Initialize from a tmp copy so the
    # cache lands under tmp_path (auto-cleaned) instead of polluting the repo tree.
    scene = tmp_path_factory.mktemp("scene") / "cube.blend"
    shutil.copy(repo_scene, scene)

    with BlenderClient.spawn(executable=executable, timeout=60, log=log_dir) as client:
        client.initialize(scene.resolve(), out.resolve())
        client.set_resolution(50, 50)
        # Mirror cube_dataset's keyframe scaling so the cube stays in-frame, then
        # render exactly N frames (stop is exclusive: [10, 10 + N) -> 10, 11).
        client.move_keyframes(scale=1 / 5)
        client.set_animation_range(10, 10 + N)
        client.include_frames()
        # CPU solve for determinism; `render_domain` stays at its AUTO default here (POINTS
        # is a solver-side laplacian_domain, not a render domain), so this gate covers AUTO.
        # The cube fixture has a single 8-vertex Cube, which robust_laplacian's default of 30
        # neighbours rejects; the backend clamps n_neighbors to len(points) - 1 (7 here), so
        # the degenerate solve runs. This gate checks solve -> temperature AOV -> radiance only.
        client.prepare_thermal(device="cpu", bake_samples=4, irradiance_texture_size=64)
        client.include_thermal(radiance=True, preview=True)
        client.render_animation()

    frames = out / "frames"
    temp = out / "temperature"
    preview = out / "previews" / "temperature"
    rad = out / "thermal_radiance"

    # frames/ intact: the radiance second-render pass must NOT clobber the main RGB render.
    assert frames.exists()
    assert len(list(frames.glob("**/*.png"))) == N

    # temperature ground-truth EXRs (Kelvin), single channel.
    assert temp.exists()
    assert (temp / "transforms.db").exists()
    temp_exrs = sorted(temp.glob("**/*.exr"))
    assert len(temp_exrs) == N
    assert Dataset.load_data(temp_exrs[0]).shape == (50, 50, 1)
    Metadata.load(temp / "transforms.db")  # round-trips without error

    # inferno-colormap previews.
    assert preview.exists()
    assert len(list(preview.glob("**/*.png"))) == N

    # Emission is spectrally flat, so the radiance pass is single-channel from Blender
    # 4.3 on; older versions duplicate the value across RGB (checked below).
    assert rad.exists()
    assert (rad / "transforms.db").exists()
    Metadata.load(rad / "transforms.db")  # round-trips without error
    rad_exrs = sorted(rad.glob("**/*.exr"))
    assert len(rad_exrs) == N
    with OpenEXR.File(str(rad_exrs[0])) as f:
        if "V" in f.channels():
            assert list(f.channels().keys()) == ["V"]
        else:
            # Before v4, EXRs could not be single channel, they were saved as
            # RGB with duplicated channels.
            assert list(f.channels().keys()) == ["RGB"]
            data = f.channels()["RGB"].pixels.transpose(2, 0, 1)
            assert all(np.allclose(a, b) for a, b in itertools.pairwise(data))
    assert Dataset.load_data(rad_exrs[0]).shape == (50, 50, 1)


def test_thermal_config_crosses_rpyc_with_path_assignments(tmp_path, executable):
    """A Path-valued thermal config must survive the rpyc bridge.

    ``assignments`` arrives server-side as a netref (rpyc passes non-primitives by
    reference and pickling is disabled), so any server-side deepcopy — ``asdict`` — dies
    with "ValueError: pickling is disabled".
    """
    scene = tmp_path / "scene.blend"
    shutil.copy(Path(__file__).parent.parent / "test_files" / "scenes" / "cube.blend", scene)
    sidecar = tmp_path / "cube.thermal.json"
    sidecar.write_text(
        json.dumps({"schema_version": 1, "scene": "scene.blend", "defaults": {"preset": None}, "materials": {}}),
        encoding="utf-8",
    )
    (tmp_path / "logs").mkdir()

    config = ThermalConfig(assignments=sidecar, device="cpu", bake_samples=4, irradiance_texture_size=64)
    with BlenderClient.spawn(executable=executable, timeout=60, log=tmp_path / "logs") as client:
        client.initialize(scene.resolve(), tmp_path.resolve())
        client.configure_thermal(asdict(config))


def test_render_without_thermal_outputs(tmp_path, executable):
    """An RGB-only render must not touch the thermal pipeline at all.

    Renders from a tmp copy of the scene, because thermal caches land beside the
    *source* blend (``<blend>.heatsim/``) and a shared fixture copy would hide
    whether this path created one.
    """
    scene = tmp_path / "scene.blend"
    shutil.copy(Path(__file__).parent.parent / "test_files" / "scenes" / "cube.blend", scene)
    (tmp_path / "logs").mkdir()
    with BlenderClient.spawn(executable=executable, timeout=60, log=tmp_path / "logs") as client:
        client.initialize(scene.resolve(), tmp_path.resolve())
        client.set_resolution(16, 16)
        client.include_frames()
        client.render_frame(10, allow_skips=False)
    assert len(list((tmp_path / "frames").glob("**/*.png"))) == 1

    # No thermal outputs, and no solve cache: `prepare_thermal` is what creates either.
    assert not (tmp_path / "temperature").exists()
    assert not (tmp_path / "thermal_radiance").exists()
    assert not (tmp_path / "previews" / "temperature").exists()
    assert not Path(f"{scene}.heatsim").exists()


@pytest.mark.parametrize(("width", "height"), [(50, 50), (50, 100)])
def test_fisheye_points_reproject_with_shift(tmp_path_factory, executable, pano_scene_factory, width, height):
    """Check shifted principal-point intrinsics against rendered fisheye points."""
    scene = pano_scene_factory("FISHEYE_LENS_POLYNOMIAL", shift_x=0.1, shift_y=0.1)
    tmpdir = tmp_path_factory.mktemp("pano-shift")

    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(scene.resolve(), tmpdir.resolve())
        client.move_keyframes(scale=1 / 5)
        client.set_animation_range(10, 15)
        client.set_resolution(height, width)
        client.include_frames()
        client.include_points()
        client.render_animation()

    meta = Metadata.load(tmpdir / "points" / "transforms.db")
    frame = meta.frames[0]
    points = Dataset.load_data(tmpdir / "points" / frame.file_path)
    pose = np.asarray(frame.transform_matrix)
    camera_points = (points - pose[:3, 3]) @ pose[:3, :3]
    camera_points *= np.array([1.0, -1.0, -1.0])

    x, y, z = np.moveaxis(camera_points, -1, 0)
    theta = np.arctan2(np.hypot(x, y), z)
    phi = np.arctan2(y, x)
    theta_d = theta * (1 + meta.k1 * theta**2 + meta.k2 * theta**4 + meta.k3 * theta**6 + meta.k4 * theta**8)
    u = meta.fl_x * theta_d * np.cos(phi) + meta.cx
    v = meta.fl_y * theta_d * np.sin(phi) + meta.cy

    rows, cols = np.indices((meta.h, meta.w))
    # Background points are zero with float noise; geometry lies at least ~0.1 from the origin.
    foreground = np.linalg.norm(points, axis=-1) > 1e-2
    valid = foreground & np.isfinite(u) & np.isfinite(v) & (z > 0) & (theta < np.pi / 2 - 0.05)
    errors = np.concatenate([np.abs(u[valid] - (cols[valid] + 0.5)), np.abs(v[valid] - (rows[valid] + 0.5))])

    assert (meta.w, meta.h) == (width, height)
    assert meta.cx == pytest.approx((0.5 - 0.1) * width)
    assert meta.cy == pytest.approx((0.5 + 0.1) * height)
    assert meta.shift_x == pytest.approx(0.1 * width)
    assert meta.shift_y == pytest.approx(0.1 * height)
    assert valid.sum() > 100
    assert np.percentile(errors, 99) < 0.5


def _eevee_engine(version: tuple[int, int, int]) -> str:
    return "BLENDER_EEVEE_NEXT" if (4, 2, 0) <= version < (5, 0, 0) else "BLENDER_EEVEE"


def test_pano_camera_info_rejects_eevee_before_5_3(tmp_path_factory, executable, pano_scene_factory):
    version = _blender_version(executable)
    if version >= (5, 3, 0):
        pytest.skip("EEVEE panoramic rendering is supported on this Blender version")
    scene = pano_scene_factory("FISHEYE_LENS_POLYNOMIAL", engine=_eevee_engine(version))
    tmpdir = tmp_path_factory.mktemp("camera-info")

    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(scene.resolve(), tmpdir.resolve())
        with pytest.raises(RuntimeError, match="EEVEE panoramic rendering requires Blender 5.3"):
            client.camera_info()


def test_pano_camera_info_rejects_other_engines(tmp_path_factory, executable, pano_scene_factory):
    scene = pano_scene_factory("FISHEYE_LENS_POLYNOMIAL", engine="BLENDER_WORKBENCH")
    tmpdir = tmp_path_factory.mktemp("camera-info")

    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(scene.resolve(), tmpdir.resolve())
        with pytest.raises(RuntimeError, match="Cycles or EEVEE 5.3"):
            client.camera_info()


def test_pano_playblast_rejected(tmp_path_factory, executable, pano_scene):
    if _blender_version(executable) < (4, 2, 0):
        pytest.skip("playblast requires Blender >= 4.2")
    tmpdir = tmp_path_factory.mktemp("camera-info")

    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(pano_scene.resolve(), tmpdir.resolve())
        with pytest.raises(RuntimeError, match="OpenGL viewport renderer"):
            client.render_playblast()


def test_eevee_fisheye_matches_cycles_projection(tmp_path_factory, executable, pano_scene_factory):
    if _blender_version(executable) < (5, 3, 0):
        pytest.skip("EEVEE panoramic rendering requires Blender 5.3")
    if "win" in sys.platform and os.environ.get("CI") == "true":
        pytest.skip("EEVEE panorama rendering requires a GPU/GL context, unavailable on Windows CI")

    masks = {}
    for engine in ("CYCLES", "BLENDER_EEVEE"):
        # A centered feature is where fisheye and perspective nearly agree; pitch the
        # camera off-axis and broaden the lens so a fallback would move the cube out.
        scene = pano_scene_factory("FISHEYE_LENS_POLYNOMIAL", engine=engine, fisheye_polynomial_k1=-0.05)
        tmpdir = tmp_path_factory.mktemp(f"pano-{engine.lower()}")

        with BlenderClient.spawn(executable=executable, service=SERVICE_PATH, timeout=30) as client:
            client.initialize(scene.resolve(), tmpdir.resolve())
            client.set_film_transparent(True)
            client.set_resolution(192, 192)
            client.rotate_camera(40)
            client.include_frames(color_mode="RGBA")
            client.render_frame(10, allow_skips=False)

        frame = next((tmpdir / "frames").glob("**/*.png"))
        masks[engine] = imageio.v3.imread(frame)[..., 3] > 127

    cycles, eevee = masks["CYCLES"], masks["BLENDER_EEVEE"]
    # Transparent film must leave a background, otherwise alpha is opaque everywhere
    # and the projection comparison is vacuous.
    assert 0 < cycles.mean() < 1
    assert 0 < eevee.mean() < 1

    intersection = np.logical_and(cycles, eevee).sum()
    union = np.logical_or(cycles, eevee).sum()
    assert intersection / union > 0.98

    centroids = []
    for mask in (cycles, eevee):
        rows, cols = np.nonzero(mask)
        centroids.append((cols.mean(), rows.mean()))
    assert np.linalg.norm(np.subtract(*centroids)) < 0.5


def test_camera_projection_change_rejected(tmp_path_factory, executable, pano_scene):
    tmpdir = tmp_path_factory.mktemp("camera-info")

    with BlenderClient.spawn(executable=executable, service=SERVICE_PATH, timeout=30) as client:
        client.initialize(pano_scene.resolve(), tmpdir.resolve())
        assert client.camera_info()["type"] == "PANO"

        client.set_camera_type("PERSP")
        with pytest.raises(RuntimeError, match="must remain constant"):
            client.camera_info()

        client.set_camera_type("PANO")
        client.set_panorama("FISHEYE_EQUIDISTANT", {})
        with pytest.raises(RuntimeError, match="must remain constant"):
            client.camera_info()


def test_animated_lens_is_allowed(tmp_path_factory, executable, lens_animated_scene):
    tmpdir = tmp_path_factory.mktemp("camera-info")

    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(lens_animated_scene.resolve(), tmpdir.resolve())
        client.set_current_frame(10)
        first = client.camera_info()
        client.set_current_frame(15)
        second = client.camera_info()

        assert first["fl_x"] == pytest.approx(50 * first["w"] / first["sensor_width"])
        assert second["fl_x"] == pytest.approx(100 * second["w"] / second["sensor_width"])
        assert second["fl_x"] > first["fl_x"]


def test_pano_dataset_outputs(tmp_path_factory, executable, pano_scene):
    tmpdir = tmp_path_factory.mktemp("pano-dataset")

    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(pano_scene.resolve(), tmpdir.resolve())
        client.set_resolution(50, 50)
        client.include_frames()
        client.include_depths(preview=False)
        client.include_flows(preview=False)
        client.include_points(preview=False)
        client.render_frame(10, allow_skips=False)

    for subdir in ("frames", "depths", "flows", "points"):
        meta = Metadata.load(tmpdir / subdir / "transforms.db")
        assert meta.camera_model == "OPENCV_FISHEYE"
        assert len(meta.frames) == 1
        assert (tmpdir / subdir / meta.frames[0].file_path).exists()


def test_pano_camera_info_rejects_unsupported_projection(tmp_path_factory, executable, pano_scene_factory):
    scene = pano_scene_factory("EQUIRECTANGULAR", engine="CYCLES")
    tmpdir = tmp_path_factory.mktemp("camera-info")

    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(scene.resolve(), tmpdir.resolve())
        with pytest.raises(RuntimeError, match="Unsupported panorama type"):
            client.camera_info()


@pytest.mark.parametrize("camera_type", ["ORTHO", "CUSTOM"])
def test_camera_info_rejects_unsupported_camera_types(tmp_path_factory, executable, camera_type):
    if camera_type == "CUSTOM" and _blender_version(executable) < (5, 2, 0):
        pytest.skip("CUSTOM camera type was added in Blender 5.2")
    scene = tmp_path_factory.mktemp("scenes") / f"cube_{camera_type.lower()}.blend"
    cube = Path(__file__).parent.parent / "test_files" / "scenes" / "cube.blend"
    with BlenderClient.spawn(executable=executable, service=SERVICE_PATH, timeout=30) as client:
        client.initialize(cube.resolve(), scene.parent.resolve())
        client.set_camera_type(camera_type)
        client.save_file(scene)

    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(scene.resolve(), scene.parent.resolve())
        with pytest.raises(RuntimeError, match="Only perspective cameras"):
            client.camera_info()


def test_fisheye_conversion_warns_once(tmp_path_factory, executable, pano_scene_factory, caplog):
    scene = pano_scene_factory("FISHEYE_EQUIDISTANT", fisheye_lens=18.0)
    tmpdir = tmp_path_factory.mktemp("camera-info")

    with caplog.at_level("WARNING"), BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(scene.resolve(), tmpdir.resolve())
        client.camera_info()
        client.camera_info()

    assert sum("Converting FISHEYE_EQUIDISTANT" in record.message for record in caplog.records) == 1


def _read_ply_points(path: Path) -> np.ndarray:
    header, _, body = path.read_bytes().partition(b"end_header\n")
    count = int(next(line for line in header.splitlines() if line.startswith(b"element vertex")).split()[-1])
    dtype = np.dtype([("pos", "f4", (3,)), ("color", "u1", (3,))])
    return np.frombuffer(body, dtype=dtype, count=count)["pos"]


def _assert_depth_projection_matches_points(colors: Path, depths: Path, points: Path, tmp_path: Path) -> None:
    output = tmp_path / "points.ply"
    dataset_cli.to_pointcloud(colors=colors, depths=depths, output=output, p=1.0, force=True)
    cloud = _read_ply_points(output)
    cloud = cloud[np.linalg.norm(cloud, axis=1) > 1e-2]

    points_meta = Metadata.load(points / "transforms.db")
    depths_meta = Metadata.load(depths / "transforms.db")
    depth_frames = {frame.file_path: frame for frame in depths_meta.frames}
    expected = []
    for frame in points_meta.frames:
        frame_points = Dataset.load_data(points / frame.file_path)
        frame_depth = np.squeeze(Dataset.load_data(depths / depth_frames[frame.file_path].file_path))
        visible = frame_depth > 0
        frame_points = frame_points[visible]
        expected.append(frame_points[np.linalg.norm(frame_points, axis=1) > 1e-2])

    expected = np.concatenate(expected)
    assert cloud.shape == expected.shape
    errors = np.linalg.norm(cloud - expected, axis=1)
    assert np.percentile(errors, 99) < 0.5


def test_perspective_depth_projection_matches_points(cube_dataset, tmp_path):
    _assert_depth_projection_matches_points(
        cube_dataset / "frames", cube_dataset / "depths", cube_dataset / "points", tmp_path
    )


@pytest.mark.parametrize("panorama_type", ["FISHEYE_LENS_POLYNOMIAL", "FISHEYE_EQUIDISTANT", "FISHEYE_EQUISOLID"])
def test_fisheye_depth_projection_matches_points(tmp_path_factory, executable, pano_scene_factory, panorama_type):
    scene = pano_scene_factory(panorama_type, fisheye_lens=18.0)
    root = tmp_path_factory.mktemp(f"depth-{panorama_type.lower()}")

    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(scene.resolve(), root.resolve())
        client.set_resolution(width=64, height=48)
        client.include_frames()
        client.include_depths(preview=False)
        client.include_points(preview=False)
        client.render_frame(10, allow_skips=False)

    _assert_depth_projection_matches_points(
        root / "frames", root / "depths", root / "points", tmp_path_factory.mktemp("cloud")
    )


@pytest.mark.parametrize("panorama", [False, True])
def test_camera_info_dimensions_at_resolution_percentage(tmp_path_factory, executable, pano_scene, panorama):
    scene = pano_scene if panorama else Path(__file__).parent.parent / "test_files" / "scenes" / "cube.blend"
    tmpdir = tmp_path_factory.mktemp("camera-info-dimensions")

    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(scene.resolve(), tmpdir.resolve())
        client.set_resolution(100, 100, 57)
        info = dict(client.camera_info())

    assert (info["w"], info["h"]) == (57, 57)

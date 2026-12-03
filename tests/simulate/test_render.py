import itertools
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path

import imageio.v3
import numpy as np
import OpenEXR
import pytest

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
        ("points", (50, 50, 3), False),
        ("temperature", (50, 50, 1), True),
        ("thermal_radiance", (50, 50, 1), True),
    ],
)
def test_load_exrs(cube_dataset, subdir, shape, auto_collapse):
    for file in cube_dataset.glob(f"{subdir}/**/*.exr"):
        assert Dataset.load_data(file, auto_collapse=auto_collapse).shape == shape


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
        diff = np.abs(
            imageio.v3.imread(batch_image_path).astype(int)
            - imageio.v3.imread(still_image_path).astype(int)
        )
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

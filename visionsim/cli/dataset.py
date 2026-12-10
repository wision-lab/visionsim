from __future__ import annotations

import contextlib
import functools
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from visionsim.camera import _fisheye_depth_to_points, _perspective_depth_to_points

if TYPE_CHECKING:
    from visionsim.dataset import Metadata

UpAxis = Literal["x", "-x", "y", "-y", "z", "-z"]
"""Up axis a world's poses can be expressed in."""

# The renderer works in Blender's Z-up world, while nerfstudio-family trainers assume Y-up,
# so poses are rolled onto the requested axis on the way out. Sign flips need the half turn
# rather than a single-axis flip, which would mirror the scene.
_UP_AXIS_ROTATIONS = {
    "x": np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]),
    "-x": np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
    "y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]),
    "-y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
    "z": np.eye(3),
    "-z": np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]),
}


def _up_axis_matrix(up_axis: UpAxis) -> np.ndarray:
    """Return the rotation taking the renderer's Z-up world to one whose up axis is ``up_axis``."""
    rotate = np.eye(4)
    rotate[:3, :3] = _UP_AXIS_ROTATIONS[up_axis]
    return rotate


def _rebuild(meta: Metadata, transform: Callable[[np.ndarray], np.ndarray]) -> Metadata:
    """Return a copy of ``meta`` with ``transform`` applied to every pose matrix."""
    from visionsim.dataset import Metadata

    return Metadata.from_dense_transforms(
        [
            t | {"transform_matrix": transform(np.asarray(t["transform_matrix"])).tolist()}
            for t in meta.iter_dense_transforms()
        ]
    )


def _apply_up_axis(meta: Metadata, up_axis: UpAxis) -> Metadata:
    """Return a copy of ``meta`` whose poses are expressed in a world with ``up_axis`` up."""
    rotate = _up_axis_matrix(up_axis)
    return _rebuild(meta, lambda pose: rotate @ pose)


@contextlib.contextmanager
def _ply_stream(path: Path, binary: bool = False, up_axis: UpAxis | None = None):
    """Context manager yielding a ``write_points(points, colors)`` callable that streams points into ``path``."""
    total_points = 0
    mode = "wb" if binary else "w"
    # Splat viewers (Brush) place their ground plane from a "Vertical axis" comment and fall
    # back on guessing it from the camera poses when it is missing. Only the positive axes
    # have a shorthand, and the points' frame is only known when a rotation was requested.
    comment = f"comment Vertical axis: {up_axis}\n" if up_axis in ("x", "y", "z") else ""
    with open(path, mode) as f:
        if binary:
            f.write(b"ply\nformat binary_little_endian 1.0\n")
            if comment:
                f.write(comment.encode())
            count_pos = f.tell()
            f.write(f"element vertex {' ' * 15}\n".encode())
            f.write(b"property float x\nproperty float y\nproperty float z\n")
            f.write(b"property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write(b"end_header\n")
        else:
            f.write("ply\nformat ascii 1.0\n")
            if comment:
                f.write(comment)
            count_pos = f.tell()
            # element vertex {placeholder} - 15 spaces allows for up to 999 trillion points
            f.write(f"element vertex {' ' * 15}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write("end_header\n")

        def write_points(points: np.ndarray, colors: np.ndarray):
            nonlocal total_points
            if binary:
                num = len(points)
                dtype: np.dtype = np.dtype([("pos", "f4", (3,)), ("color", "u1", (3,))])
                data: np.ndarray = np.empty(num, dtype=dtype)
                data["pos"] = points.astype(np.float32)
                data["color"] = colors[..., :3].astype(np.uint8)
                f.write(data.tobytes())
            else:
                f.writelines(
                    f"{px} {py} {pz} {int(r)} {int(g)} {int(b)}\n" for (px, py, pz), (r, g, b, *_) in zip(points, colors)
                )
            total_points += len(points)

        yield write_points

        if total_points > 0:
            f.seek(count_pos)
            msg = f"element vertex {total_points:<15d}"
            if binary:
                f.write(msg.encode())
            else:
                f.write(msg)
        else:
            path.unlink(missing_ok=True)


def convert(
    input_dir: Path,
    output_dir: Path | None = None,
    up_axis: UpAxis | None = None,
    force: bool = False,
) -> None:
    """Convert a ``.db`` database to a ``.json`` or vice-versa.

    Args:
        input_dir: directory in which to look for dataset
        output_dir: directory in which to save new dataset.
            If not set, save new metadata file in same directory,
            otherwise copy over all data to a new directory.
        up_axis: up axis of the world the poses should be expressed in, one of ``x``,
            ``-x``, ``y``, ``-y``, ``z`` or ``-z``. Poses are rolled from the renderer's
            Z-up world onto that axis, so pass ``y`` for the Y-up world that
            nerfstudio-family trainers such as Brush assume. Leave unset to save the poses
            untouched.
        force: if true, overwrite output file(s) if present
    """
    from visionsim.dataset import Metadata

    if output_dir:
        if input_dir.resolve() == output_dir.resolve():
            raise RuntimeError("Input and output directory cannot be the same!")
        if output_dir.exists() and not force:
            raise FileExistsError("Output directory already exists.")
        else:
            shutil.rmtree(output_dir, ignore_errors=True)

    meta = Metadata.from_path(input_dir)
    assert meta.path is not None

    rel_path = meta.path.relative_to(input_dir.resolve())
    meta_path = rel_path.with_suffix(".db" if meta.path.suffix == ".json" else ".json")

    if up_axis is not None:
        meta = _apply_up_axis(meta, up_axis)

    if output_dir:
        shutil.copytree(input_dir, output_dir)
        meta.save(output_dir / meta_path)
        (output_dir / rel_path).unlink(missing_ok=True)
    else:
        meta.save(input_dir / meta_path)


def merge(
    input_files: list[Path],
    names: list[str] | None = None,
    output_file: Path = Path("combined.json"),
    up_axis: UpAxis | None = None,
) -> None:
    """Merge one or more dataset files.

    Typically there will be dataset file per data type (frames, depth, etc) but these can be combined if they
    are compatible (same number of frames, same camera, etc) to yield Nerfstudio-compatible "transform.json"
    files that might have "depth_file_path" or "mask_path" in addition to a "file_path". This does not touch the
    underlying data, only modifies the transforms files.

    This can be used to rename a data type for a single file, merge multiple metadata files that already have distinct
    data type names, or merge and rename many metadata files altogether.

    Args:
        input_files: List of datasets to merge, can either be the path of a metadata file or it's directory.
        names: What to rename each "path" argument to. Defaults to None.
        output_file: Where to save metadata file, should be a ``.json`` file. Defaults to "combined.json".
        up_axis: up axis of the world the merged poses should be expressed in, one of ``x``,
            ``-x``, ``y``, ``-y``, ``z`` or ``-z``, rolled from the renderer's Z-up world.
            Leave unset to keep the inputs' poses as they are.
    """
    import more_itertools as mitertools

    from visionsim.dataset import Metadata

    metas = [Metadata.from_path(p) for p in input_files]
    data_types = [dt for m in metas for dt in m.data_types]

    if {len(m.cameras or []) for m in metas} != {1}:
        raise ValueError("Cannot merge datasets that have multiple cameras.")

    if len({cam.model_copy(update={"c": None}) for m in metas for cam in (m.cameras or [])}) != 1:
        # Allow merge if data types have different number of channels
        raise ValueError("Cannot merge datasets that have different cameras.")

    if len({len(m) for m in metas}) != 1:
        raise ValueError("Datasets cannot be merged as they are not the same size.")

    if names is None:
        if len(set(data_types)) != len(data_types):
            raise ValueError(f"Data types must be unique, got {data_types}.")

        # Disable renaming of data types since they are unique and there might be many per metadata file
        data_types = [None] * len(input_files)  # type: ignore
        names = [None] * len(input_files)  # type: ignore
    else:
        if len(names) != len(input_files):
            raise ValueError(
                f"Expected as many names as input files, got {len(names)} and {len(input_files)} respectively."
            )
        if len(input_files) != len(data_types):
            raise ValueError("Cannot rename data types when multiple types exist in a file.")

    def merge_transform(transforms):
        # We already checked that cameras are the same, datasets are the same length, and (renamed) data
        # types are unique, so we check for poses and per-frame args then just merge dicts
        if any(
            not np.allclose(a["transform_matrix"], b["transform_matrix"]) for a, b in mitertools.pairwise(transforms)
        ):
            raise ValueError("Frames in datasets do not share a common pose.")
        if any(t.get("offset") is not None or t.get("bitpack_dim") is not None for t in transforms):
            raise ValueError("Cannot merge datasets that use additional per-frame attributes.")
        return functools.reduce(lambda a, b: a | b, transforms)

    merged_transforms = [
        merge_transform(transforms)
        for transforms in zip(
            *[
                m.iter_dense_transforms(data_type=dt, rename_to=name, relative_to=output_file.resolve().parent)
                for m, dt, name in zip(metas, data_types, names)
            ]
        )
    ]

    if up_axis is not None:
        rotate = _up_axis_matrix(up_axis)
        merged_transforms = [
            t | {"transform_matrix": (rotate @ np.asarray(t["transform_matrix"])).tolist()} for t in merged_transforms
        ]

    Metadata.from_dense_transforms(merged_transforms).save(output_file)


def to_pointcloud(
    colors: Path,
    depths: Path | None = None,
    points: Path | None = None,
    output: Path = Path("pointcloud.ply"),
    p: float = 0.15,
    binary: bool = True,
    up_axis: UpAxis | None = None,
    force: bool = False,
) -> None:
    """Generate a ``.ply`` point cloud from datasets.

    Args:
        colors: path to dataset to use for point colors, must contain RGB data that is assumed to be in uint8.
        depths: path to dataset to use for depth-based 3D points. The camera's ``camera_model`` selects
            pinhole or fisheye projection.
        points: path to dataset to use for world-space 3D points. If set, this will be used
            instead of depth-based points.
        output: path to save PLY file to.
        p: probability of sampling a pixel.
        binary: If true, save as a binary PLY file (smaller and faster).
        up_axis: up axis of the world the points should be expressed in, matching the value
            the metadata was written with. Takes the same values as
            :func:`convert <visionsim.cli.dataset.convert>`. Recorded in the PLY header for
            viewers that orient themselves from it. Leave unset to keep the points where the
            datasets' poses put them.
        force: If true, overwrite output file if present.
    """
    from rich.progress import track

    from visionsim.cli import _log
    from visionsim.dataset import Dataset

    if output.exists() and not force:
        raise FileExistsError("Output file already exists.")
    else:
        output.unlink(missing_ok=True)

    # Filter out large depths, this is a render bug in CYCLES
    # See: https://blender.stackexchange.com/questions/325007
    DEPTH_CUTOFF = 10000000000
    rng = np.random.default_rng(76986489)

    ds_colors = Dataset.from_path(colors)
    num_frames = len(ds_colors)

    ds_points = Dataset.from_path(points) if points else None
    ds_depths = Dataset.from_path(depths) if depths else None

    if (ds_points and len(ds_points) != num_frames) or (ds_depths and len(ds_depths) != num_frames):
        raise ValueError("Colors and depths/points datasets must have the same number of frames.")

    canonical_cameras = [
        [cam.model_copy(update={"c": None}) for cam in (m.cameras or [])]
        for m in [ds_colors, ds_points, ds_depths]
        if m is not None
    ]
    if any(frozenset(cams) != frozenset(canonical_cameras[0]) for cams in canonical_cameras[1:]):
        raise ValueError("Cannot generate point cloud from datasets with different cameras.")

    if output.suffix != ".ply":
        raise ValueError(f"Output file must have a .ply extension, instead got {output.suffix}.")

    _log.info(f"Generating point cloud from {num_frames} frames (p={p})...")

    with _ply_stream(output, binary=binary, up_axis=up_axis) as write_points:
        for i in track(range(num_frames), description="Processing frames..."):
            colors_data, _ = cast(tuple[np.ndarray, dict[str, Any]], ds_colors[i])

            if ds_points is not None:
                points_data, points_meta = cast(tuple[np.ndarray, dict[str, Any]], ds_points[i])
            elif ds_depths is not None:
                points_data, points_meta = cast(tuple[np.ndarray, dict[str, Any]], ds_depths[i])
            else:
                raise ValueError("Either `points` or `depths` must be provided.")

            if points_data.shape[:2] != colors_data.shape[:2]:
                _log.warning(
                    f"Points and colors must have same resolution for frame {i}, "
                    f"got {points_data.shape[:2]} and {colors_data.shape[:2]}."
                )
                continue

            h, w = points_data.shape[:2]
            mask = rng.random((h, w)) < p
            points_sampled = points_data[mask]
            colors_sampled = colors_data[mask]

            if ds_depths and ds_points is None:
                # Project depth to world-space.
                depth = points_data[..., 0][mask].astype(np.float64)
                clip_end = points_meta.get("clip_end")
                depth_limit = min(DEPTH_CUTOFF, clip_end) if clip_end is not None else DEPTH_CUTOFF
                valid_mask = (depth > 0) & (depth < depth_limit)
                depth = depth[valid_mask]
                colors_sampled = colors_sampled[valid_mask]

                yy, xx = np.where(mask)
                yy = yy[valid_mask]
                xx = xx[valid_mask]
                intrinsics = {
                    "fl_x": float(points_meta["fl_x"]),
                    "fl_y": float(points_meta["fl_y"]),
                    "cx": float(points_meta["cx"]),
                    "cy": float(points_meta["cy"]),
                }
                if points_meta.get("camera_model") == "OPENCV_FISHEYE":
                    points_cam = _fisheye_depth_to_points(
                        depth,
                        xx,
                        yy,
                        **intrinsics,
                        k1=float(points_meta.get("k1") or 0.0),
                        k2=float(points_meta.get("k2") or 0.0),
                        k3=float(points_meta.get("k3") or 0.0),
                        k4=float(points_meta.get("k4") or 0.0),
                    )
                else:
                    points_cam = _perspective_depth_to_points(depth, xx, yy, **intrinsics)

                c2w = np.array(points_meta["transform_matrix"])
                points_cam = np.concatenate([points_cam, np.ones_like(points_cam[..., :1])], axis=-1)
                points_world = (c2w @ points_cam.T).T
                points_world = points_world[:, :3] / points_world[:, -1:]
            else:
                # Assume points are already in world-space
                points_world = points_sampled

                # Filter out zero points (often background in position pass if not careful)
                points_x, points_y, points_z = points_world.T
                valid_mask = (points_x != 0) | (points_y != 0) | (points_z != 0)
                points_world = points_world[valid_mask]
                colors_sampled = colors_sampled[valid_mask]

            if up_axis is not None:
                points_world = points_world @ _up_axis_matrix(up_axis)[:3, :3].T
            write_points(points_world, colors_sampled)

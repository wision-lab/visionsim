"""Per-frame dToF inputs from a rendered dataset: depth, albedo and ambient maps.

Inputs are loaded the way the iToF emulator does it: one ``Dataset`` per pass, optional glob patterns, depth
from a separate directory or from the ``depth_file_path`` of the frame metadata, and 8-bit sRGB images
linearized before they are converted to gray. The albedo, which scales the laser signal, comes from the diffuse
color pass; the ambient level, which scales the background, comes from the RGB frames. The depth pass holds
Z-depth, which is used as the distance by default; ``distance="radial"`` converts it to the distance along each
pixel's ray, the path length the laser pulse travels.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import numpy.typing as npt

from visionsim.dataset import Dataset
from visionsim.utils.color import srgb_to_linearrgb, to_grayscale

if TYPE_CHECKING:
    from typing_extensions import Self

logger = logging.getLogger(__name__)

# Depth the renderer writes for sky and rays that hit no geometry.
_MISSED_RAY_DEPTH = 1e10

# Fraction of clipped albedo pixels above which a dataset is reported as exceeding the unit range.
_CLIP_WARN_FRACTION = 0.01

# Image formats that hold linear values; any other 8-bit image is taken to be sRGB-encoded.
_LINEAR_SUFFIXES = (".exr", ".hdr")


def depth_from_pass(depth: npt.NDArray) -> npt.NDArray[np.float32]:
    """Convert a rendered depth pass to a ``(H, W)`` float32 map.

    The pass holds Z-depth (distance along the optical axis, in metres), which is returned as is; see
    :func:`radial_from_z` for the distance along each ray. Sky and missed rays, which the renderer marks with a huge sentinel
    depth, become infinite so they model no surface.

    Args:
        depth (npt.NDArray): Depth of shape ``(H, W)``, ``(H, W, 1)`` or ``(1, H, W)``.

    Returns:
        npt.NDArray[np.float32]: Depth of shape ``(H, W)``.
    """
    depth = np.asarray(depth)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    elif depth.ndim == 3 and depth.shape[0] == 1:
        depth = depth[0]
    if depth.ndim != 2:
        raise ValueError(f"depth must have shape (H, W), (H, W, 1) or (1, H, W), got {depth.shape}")
    depth = depth.astype(np.float32)
    return np.where(depth >= _MISSED_RAY_DEPTH, np.float32(np.inf), depth)


def radial_from_z(depth: npt.NDArray, intrinsics: dict) -> npt.NDArray[np.float32]:
    """Convert Z-depth to the distance along each pixel's viewing ray, for a pinhole camera.

    The light of a ToF sensor travels the distance to the surface along the ray, ``z * sqrt(1 + x**2 + y**2)`` where
    ``(x, y)`` are the ray's slopes ``((u - cx) / f, (v - cy) / f)``. On a flat wall facing the camera the
    result grows towards the image edges, so equal-distance contours are circles.

    Pixels are square, so one focal length ``f`` serves both axes. Its value follows how VisionSIM stores the
    intrinsics: ``fl_x`` and ``fl_y`` are both computed from the camera's single field of view ``angle``, which
    Blender applies to the larger image dimension with the default ``AUTO`` sensor fit (and to the width or the
    height with ``HORIZONTAL`` or ``VERTICAL``). The focal length is the stored one of that dimension, which
    for ``AUTO`` is ``max(fl_x, fl_y)``; the stored ``fl_y`` of a landscape image is not a true focal length.
    Pixel centres are at half-integer coordinates. Infinite depths (missed rays) stay infinite.

    Args:
        depth (npt.NDArray): Z-depth of shape ``(H, W)`` in metres.
        intrinsics (dict): Camera metadata with ``fl_x``, ``fl_y``, ``cx``, ``cy`` and, optionally, ``sensor_fit``.

    Raises:
        ValueError: If an intrinsics key is missing, or the camera has lens distortion, which is not modelled.

    Returns:
        npt.NDArray[np.float32]: Distance along the ray, shape ``(H, W)``.
    """
    missing = [key for key in ("fl_x", "fl_y", "cx", "cy") if intrinsics.get(key) is None]
    if missing:
        raise ValueError(f"Cannot convert depth to ray distance, camera intrinsics are missing {missing}.")
    if any(intrinsics.get(key) for key in ("k1", "k2", "k3", "k4", "p1", "p2")):
        raise ValueError("Cannot convert depth to ray distance for a camera with lens distortion.")
    fit = str(intrinsics.get("sensor_fit") or "AUTO").upper()
    if fit == "HORIZONTAL":
        focal = intrinsics["fl_x"]
    elif fit == "VERTICAL":
        focal = intrinsics["fl_y"]
    else:
        focal = max(intrinsics["fl_x"], intrinsics["fl_y"])
    height, width = depth.shape
    x = (np.arange(width) + 0.5 - intrinsics["cx"]) / focal
    y = (np.arange(height) + 0.5 - intrinsics["cy"]) / focal
    scale = np.sqrt(1.0 + x[None, :] ** 2 + y[:, None] ** 2)
    return (depth * scale).astype(np.float32)


def albedo_from_color(color: npt.NDArray, *, srgb: bool = False) -> tuple[npt.NDArray[np.float32], float]:
    """Convert a color image, such as the diffuse color pass, to a grayscale albedo in ``[0, 1]``.

    Integer images are scaled by the largest value of their dtype (255 for 8-bit). sRGB-encoded
    images are then linearized, since photon flux is proportional to linear intensity. The result is
    converted to Rec. 709 gray and clipped to ``[0, 1]``, because a unit-albedo surface is the
    calibration reference and the diffuse color pass can hold values above 1 for materials that
    author them (for example through a contrast boost).

    Args:
        color (npt.NDArray): Image of shape ``(H, W, 3)``, ``(H, W, 4)`` or ``(H, W)``, in RGB channel order.
        srgb (bool, optional): Whether the values are sRGB-encoded and need linearizing. Defaults to False,
            as the diffuse color pass is a linear EXR.

    Returns:
        tuple[npt.NDArray[np.float32], float]: Albedo of shape ``(H, W)``, and the fraction of pixels
            whose gray value exceeded 1 before clipping.
    """
    color = np.asarray(color)
    scale = float(np.iinfo(color.dtype).max) if np.issubdtype(color.dtype, np.integer) else 1.0
    img = color.astype(np.float64) / scale
    if srgb:
        img = srgb_to_linearrgb(img)
    gray = to_grayscale(img)
    above_one = float((gray > 1.0).mean())
    return np.clip(gray, 0.0, 1.0).astype(np.float32), above_one


def ambient_from_rgb(rgb: npt.NDArray, *, srgb: bool = True) -> npt.NDArray[np.float32]:
    """Convert an RGB frame to a grayscale ambient level in ``[0, 1]``.

    Uses the same conversion as :func:`albedo_from_color` (scaling, optional sRGB linearization, Rec. 709
    gray, clip), so the background scales with the linear intensity of the frame.

    Args:
        rgb (npt.NDArray): Image of shape ``(H, W, 3)``, ``(H, W, 4)`` or ``(H, W)``, in RGB channel order.
        srgb (bool, optional): Whether the values are sRGB-encoded and need linearizing. Defaults to True.

    Returns:
        npt.NDArray[np.float32]: Ambient level of shape ``(H, W)``.
    """
    return albedo_from_color(rgb, srgb=srgb)[0]


def _is_srgb(data: npt.NDArray, transform: dict) -> bool:
    """Whether an image is an 8-bit sRGB-encoded file, as opposed to linear (EXR/HDR or floating-point) data."""
    suffix = Path(str(transform["file_path"])).suffix.lower()
    return suffix not in _LINEAR_SUFFIXES and np.issubdtype(data.dtype, np.integer)


class DtoFFrames:
    """Aligned depth, albedo and ambient maps for each frame of a rendered dataset."""

    def __init__(
        self,
        frames: Dataset,
        albedos: Dataset,
        depths: Dataset | None = None,
        distance: Literal["radial", "z"] = "z",
    ) -> None:
        """Pair the passes of a render, frame by frame.

        Args:
            frames (Dataset): RGB frames, used as the ambient (background) level.
            albedos (Dataset): Diffuse color pass, used as the albedo (laser signal level).
            depths (Dataset, optional): Depth maps holding Z-depth in metres, one per frame. If None, each
                frame's metadata must carry a ``depth_file_path``, as the iToF emulator allows.
            distance (Literal["radial", "z"], optional): The depth pass holds Z-depth. ``"z"`` uses it as is,
                so a flat wall facing the camera has the same depth at every pixel and matches the stored depth
                map. ``"radial"`` converts it to the distance along each pixel's ray using the camera
                intrinsics in the frame metadata (see :func:`radial_from_z`), which is the path length a laser
                pulse actually travels. Defaults to ``"z"``.

        Raises:
            ValueError: If the datasets do not have the same number of frames, or ``distance`` is not
                ``"radial"`` or ``"z"``.
        """
        if distance not in ("radial", "z"):
            raise ValueError(f"distance must be 'radial' or 'z', got {distance!r}")
        if len(frames) != len(albedos):
            raise ValueError(f"Frame and albedo datasets have different lengths: {len(frames)} vs {len(albedos)}")
        if depths is not None and len(frames) != len(depths):
            raise ValueError(f"Frame and depth datasets have different lengths: {len(frames)} vs {len(depths)}")
        self.frames = frames
        self.albedos = albedos
        self.depths = depths
        self.distance = distance
        self._warned = False

    @classmethod
    def from_root(
        cls,
        input_dir: str | os.PathLike,
        albedo_dir: str | os.PathLike,
        depth_dir: str | os.PathLike | None = None,
        pattern: str | None = None,
        albedo_pattern: str | None = None,
        depth_pattern: str | None = None,
        distance: Literal["radial", "z"] = "z",
    ) -> Self:
        """Load the RGB frames, the diffuse color pass and, optionally, a separate depth directory.

        Args:
            input_dir (str | os.PathLike): Directory of RGB frames (a dataset, or loose files with ``pattern``).
            albedo_dir (str | os.PathLike): Directory of the diffuse color pass.
            depth_dir (str | os.PathLike, optional): Directory of depth maps. Defaults to None, in which case
                the frame metadata must carry a ``depth_file_path``.
            pattern (str, optional): Glob pattern selecting the frame files in ``input_dir``. Defaults to None
                (load the directories as datasets).
            albedo_pattern (str, optional): Glob pattern for the albedo files. Defaults to ``pattern``.
            depth_pattern (str, optional): Glob pattern for the depth files. Defaults to ``pattern``.
            distance (Literal["radial", "z"], optional): Distance convention, see :class:`DtoFFrames`.
                Defaults to ``"z"``.

        Raises:
            ValueError: If ``pattern`` is given without ``depth_dir``.

        Returns:
            Self: The paired frames.
        """
        if pattern:
            if depth_dir is None:
                raise ValueError("When using patterns, you must specify a depth_dir for the depth frames.")
            return cls(
                Dataset.from_pattern(input_dir, pattern),
                Dataset.from_pattern(albedo_dir, albedo_pattern or pattern),
                Dataset.from_pattern(depth_dir, depth_pattern or pattern),
                distance,
            )
        return cls(
            Dataset.from_path(input_dir),
            Dataset.from_path(albedo_dir),
            Dataset.from_path(depth_dir) if depth_dir is not None else None,
            distance,
        )

    def __len__(self) -> int:
        """Number of frames."""
        return len(self.frames)

    def _load_depth(self, idx: int, transform: dict) -> npt.NDArray:
        """Load the depth of frame ``idx``, from the depth dataset or the frame metadata."""
        if self.depths is not None:
            return self.depths[idx][0]
        depth_val = transform.get("depth_file_path")
        if not depth_val:
            raise ValueError(f"Frame {idx} has no depth_file_path in metadata and no depth_dir was provided.")
        # Frames stored inside a single .npy are indexed by their offset, mirroring Dataset.__getitem__.
        offset = transform.get("offset")
        return Dataset.load_data((self.frames.root or Path("")) / depth_val, idx=(offset,) if offset is not None else ())

    def __getitem__(self, idx: int) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        """Load one frame.

        Args:
            idx (int): Frame index.

        Returns:
            tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
                ``(depth, albedo, ambient)``, each of shape ``(H, W)``: distance in metres (Z-depth, or the
                distance along the ray if ``distance="radial"``), grayscale albedo
                from the diffuse color pass in ``[0, 1]``, and grayscale ambient level from the RGB frame
                in ``[0, 1]``.
        """
        rgb, rgb_meta = self.frames[idx]
        color, color_meta = self.albedos[idx]
        rgb_transform = cast("dict", rgb_meta)
        color_transform = cast("dict", color_meta)
        albedo, above_one = albedo_from_color(color, srgb=_is_srgb(color, color_transform))
        ambient = ambient_from_rgb(rgb, srgb=_is_srgb(rgb, rgb_transform))
        depth = depth_from_pass(self._load_depth(idx, rgb_transform))
        if self.distance == "radial":
            depth = radial_from_z(depth, rgb_transform)
        if not depth.shape == albedo.shape == ambient.shape:
            raise ValueError(f"Shape mismatch: depth {depth.shape}, albedo {albedo.shape}, ambient {ambient.shape}")
        if above_one > _CLIP_WARN_FRACTION and not self._warned:
            self._warned = True
            logger.warning(
                f"{above_one:.1%} of albedo pixels in frame {idx} exceed 1 and are clipped to 1; "
                "the diffuse color pass holds values above unit reflectance."
            )
        return depth, albedo, ambient

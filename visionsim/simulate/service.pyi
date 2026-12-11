import functools
import logging
import os
from collections.abc import Callable as Callable
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import bpy
import numpy as np
import numpy.typing as npt
import rpyc

from visionsim.camera import _fisheye_sensor_dimensions as _fisheye_sensor_dimensions
from visionsim.camera import _fit_opencv_fisheye as _fit_opencv_fisheye
from visionsim.camera import _fit_opencv_fisheye_from_mapping as _fit_opencv_fisheye_from_mapping
from visionsim.camera import perspective_intrinsics as perspective_intrinsics
from visionsim.simulate.common import COLOR_MODE_CHANNELS as COLOR_MODE_CHANNELS
from visionsim.simulate.common import FORMATS as FORMATS
from visionsim.simulate.common import INDEX_PADDING as INDEX_PADDING
from visionsim.simulate.common import ITEMS_PER_SUBFOLDER as ITEMS_PER_SUBFOLDER
from visionsim.simulate.common import server_log as server_log
from visionsim.simulate.compat import file_output_node as file_output_node
from visionsim.simulate.compat import pass_socket as pass_socket
from visionsim.simulate.compat import resolve_engine as resolve_engine
from visionsim.simulate.config import ThermalConfig as ThermalConfig
from visionsim.simulate.nodes import colorize_indices_node_group as colorize_indices_node_group
from visionsim.simulate.nodes import flow_preview_node_group as flow_preview_node_group
from visionsim.simulate.nodes import normal_preview_node_group as normal_preview_node_group
from visionsim.simulate.nodes import point_preview_node_group as point_preview_node_group
from visionsim.simulate.nodes import vec2rgba_node_group as vec2rgba_node_group
from visionsim.simulate.schema import _MODELS as _MODELS
from visionsim.simulate.schema import _Camera as _Camera
from visionsim.simulate.schema import _Data as _Data
from visionsim.simulate.schema import _Frame as _Frame
from visionsim.simulate.schema import _sqlite_database as _sqlite_database
from visionsim.types import COLOR_MODES as COLOR_MODES
from visionsim.types import EXR_CODECS as EXR_CODECS
from visionsim.types import FILE_FORMATS as FILE_FORMATS
from visionsim.types import RENDER_ENGINES as RENDER_ENGINES
from visionsim.types import UpdateFn as UpdateFn

def require_initialized_service(func: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator which ensures the render service was initialized.

    Args:
        func (Callable[..., Any]): Function to decorate

    Raises:
        RuntimeError: raised if :meth:`client.initialize <BlenderService.exposed_initialize>` has not been previously called.

    Returns:
        Callable[..., Any]: Decorated function.
    """

def validate_camera_moved(func: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator which emits a warning if the camera was not moved.

    Args:
        func (Callable[..., Any]): Function to decorate

    Returns:
        Callable[..., Any]: Decorated function.
    """

class BlenderService(rpyc.Service):
    """Server-side API to interact with blender and render novel views.

    Most of the methods of a :class:`BlenderClient` instance are remote procedure calls to
    a connected blender service. These methods are prefixed by ``exposed_``.
    """

    ALIASES: tuple[str]
    _conn: rpyc.Connection | None
    log: logging.Logger
    _initialized: bool
    _keyframe_scale: float
    _warned_no_outputs: bool
    _pano_conversion_warned: bool
    _outputs: dict[str, Any]
    _camera: bpy.types.Camera | None
    _expected_camera_type: tuple[str, str | None] | None
    _thermal_radiance: dict[str, Any] | None
    _thermal_assignment: Any | None
    _loaded_persistent_data: bool | None
    _persistent_data_before_thermal: bool | None
    _thermal_atlas_plan: Any | None
    _thermal_temp_range: tuple[float, float] | None
    _thermal_transient: dict | None
    _thermal_cache_root: Path | None
    def __init__(self) -> None:
        """Initialize render service.

        Raises:
            RuntimeError: raised if not within blender's runtime.
        """
    def _clear_cached_properties(self) -> None: ...
    def on_connect(self, conn: rpyc.Connection) -> None:
        """Called when the connection is established

        Args:
            conn (rpyc.Connection): Connection object
        """
    def on_disconnect(self, conn: rpyc.Connection) -> None:
        """Called when the connection has already terminated. Resets blender runtime.
        (must not perform any IO on the connection)

        Args:
            conn (rpyc.Connection): Connection object
        """
    def reset(self) -> None:
        """Cleans up and resets blender runtime.

        De-initialize service by restoring blender to it's startup state,
        ensuring any cached attributes are cleaned (otherwise objects will be stale),
        and resetting any instance variables that were previously initialized.
        """
    def register_output_type(
        self,
        subpath: str,
        node: bpy.types.CompositorNodeOutputFile,
        slot: bpy.types.NodeOutputFileSlotFile | bpy.types.NodeCompositorFileOutputItem,
        **camera_defaults,
    ) -> None:
        """Register a new output datatype. If this is not called by an ``include_`` method, the
        metadata for that datatype will not be saved to the database and the path to which the data
        is saved will not be updated at every render.

        Warning:
            You must pass in the slot instance that was returned when a new ``file_output_item``
            was created and not simply one of the `node.file_output_items <https://docs.blender.org/api/
            current/bpy.types.CompositorNodeOutputFile.html#bpy.types.CompositorNodeOutputFile.file_output_items>`_
            as these are readonly!

        Args:
            subpath (str): Path suffix, from root data directory, of the new datatype (eg: "previews/depths")
            node (bpy.types.CompositorNodeOutputFile): Output file node responsible for saving
            slot (bpy.types.NodeOutputFileSlotFile | bpy.types.NodeCompositorFileOutputItem): Slot of node which
                will save the output data.
            **camera_defaults: Any addition camera information that will be added by default. Commonly,
                the number of output channels is passed in (eg: c=4 for RGBA).

        Raises:
            RuntimeError: raised if output type has already been registered.
        """
    def _include_output(
        self,
        subpath: str,
        source_socket: bpy.types.NodeSocket,
        label: str | None = None,
        file_format: FILE_FORMATS = "OPEN_EXR",
        color_mode: COLOR_MODES = "RGB",
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: int = 32,
        preview: bool = False,
        preview_view_transform: str | None = None,
        c: int | None = None,
        denoise: bool = False,
    ) -> None:
        """Helper function to create a file output node, link it, and register the output type.

        Args:
            subpath (str): Subpath to save output in.
            source_socket (bpy.types.NodeSocket): Socket to link to output node.
            label (str, optional): Label for output node. Defaults to None.
            file_format (str, optional): Format to save output as. Defaults to "OPEN_EXR".
            color_mode (str, optional): Color mode to save output as. Defaults to "RGB".
            exr_codec (str, optional): EXR codec to use. Defaults to "DWAA".
            bit_depth (int, optional): Bit depth to use. Defaults to 32.
            preview (bool, optional): If true, output node will be configured for preview. Defaults to False.
            preview_view_transform (str, optional): When set on a preview output, overrides the preview
                default "Raw" view transform (e.g. "Standard" to sRGB-encode a colormapped image).
                Ignored for non-preview outputs. Defaults to None (leave the preview default "Raw").
            c (int, optional): Number of channels for registration. Defaults to None (inferred from color_mode).
            denoise (bool, optional): If true, insert a denoise compositor node before the file output.
                This enables the Cycles denoising data view layer passes (albedo and normal) and connects
                them to the denoise node for higher-quality denoising. Only available for Cycles render engine.
                Defaults to False.
        """
    def _save_metadata(
        self,
        paths: dict[str, Path],
        camera_info: dict[str, str | float | int],
        transform_matrix: list[float],
        index: int,
    ) -> None:
        """Post-render callback responsible for saving frame metadata to each database.

        Args:
            paths (dict[str, Path]): A dictionary mapping the data type\'s subpath to the recently rendered file.
                For example, ``{"frames": "0001/321.png", "depths": "0001/321.exr"}``.
            camera_info (dict[str, str  |  float  |  int]): Camera info at current index, as retrieved by ``BlenderService.camera_info``.
            transform_matrix (list[float]): Current camera extrinsic matrix.
            index (int): Current frame index.
        """
    @property
    @require_initialized_service
    def scene(self) -> bpy.types.Scene:
        """Get current blender scene"""
    @property
    @require_initialized_service
    def tree(self) -> bpy.types.CompositorNodeTree:
        """Get current scene's node tree"""
    @functools.cached_property
    @require_initialized_service
    def render_layers(self) -> bpy.types.CompositorNodeRLayers:
        """Get and cache render layers node, create one if needed."""
    @property
    @require_initialized_service
    def view_layer(self) -> bpy.types.ViewLayer:
        """Get current view layer"""
    @property
    @require_initialized_service
    def camera(self) -> bpy.types.Camera:
        """Get active camera, detect when it changes."""
    @require_initialized_service
    def get_parents(self, obj: bpy.types.Object) -> list[bpy.types.Object]:
        """Recursively retrieves parent objects of a given object in Blender

        Args:
            obj: Object to find parent of.

        Returns:
            list[bpy.types.Object]: Parent objects of obj.
        """
    def exposed_with_logger(self, log: logging.Logger) -> None:
        """Use supplied logger, if logger is initialized in client, messages will log to the client.

        Args:
            log (logging.Logger): Logger to use for messages
        """
    root_path: Path
    blend_file: Path
    _use_animation: bool
    _disabled_fcurves: set[bpy.types.Action]
    def exposed_initialize(self, blend_file: str | os.PathLike, root_path: str | os.PathLike, **kwargs) -> None:
        """Initialize BlenderService and load blendfile.

        Args:
            blend_file (str | os.PathLike): path of scene file to load.
            root_path (str | os.PathLike): path at which to save rendered results.
            **kwargs: Additional keyword arguments to be passed to
                `bpy.ops.wm.open_mainfile <https://docs.blender.org/api/current/bpy.ops.wm.html#bpy.ops.wm.open_mainfile>`_.
        """
    @require_initialized_service
    def exposed_iter_fcurves(self, actions: list[bpy.types.Action] | None = None) -> Iterator[bpy.types.FCurve]:
        """Yield fcurves of all actions.

        Args:
            actions (list[bpy.types.Action] | None, optional): Only yield fcurves from these actions if specified,
                otherwise use all actions. Defaults to None.

        Yields:
            Iterator[bpy.types.FCurve]: an fcurve object from the scene or action
        """
    def _iter_fcurves_by_owner(
        self, actions: list[bpy.types.Action] | None = None
    ) -> Iterator[tuple[Any, bpy.types.FCurve]]:
        """Yield ``(owner, fcurve)`` pairs where owner identifies the animated data-block.

        This abstracts the fcurve API which changed to using channelbags in v4.4, see
        `release notes here <https://developer.blender.org/docs/release_notes/4.4/upgrading/slotted_actions/>`_.
        Since then an action can drive several data-blocks, one per slot, so the slot is the owner;
        before that an action owns exactly one data-block.

        Args:
            actions (list[bpy.types.Action] | None, optional): Only yield fcurves from these actions if specified,
                otherwise use all actions. Defaults to None.

        Yields:
            Iterator[tuple[Any, bpy.types.FCurve]]: an owner and one of the fcurves it owns.
        """
    @require_initialized_service
    def exposed_get_original_fps(self) -> float:
        """Get effective framerate (fps/fps_base).

        Returns:
            float: Frame rate of scene.
        """
    @require_initialized_service
    def exposed_animation_range(self) -> range:
        """Get animation range of current scene as range(start, end+1, step).

        Returns:
            range: Range of frames in animation.
        """
    @require_initialized_service
    def exposed_animation_range_tuple(self) -> tuple[int, int, int]:
        """Get animation range of current scene as a tuple of (start, end, step).

        Returns:
            tuple[int, int, int]: Frame start, end, and step of animation.
        """
    @require_initialized_service
    def exposed_include_composites(
        self,
        file_format: FILE_FORMATS | None = None,
        color_mode: COLOR_MODES | None = None,
        exr_codec: EXR_CODECS | None = None,
        bit_depth: Literal[8, 16, 32] | None = None,
    ) -> None:
        """Sets up Blender to include the outputs of any existing compositor nodes groups.

        Note: A default arguments of ``None`` means do not change setting inherited from the blendfile\'s ``Output`` settings.

        Args:
            file_format (str | None, optional): Format to save composited render as. Options vary depending on the version of Blender,
                with the following being broadly available: (\'BMP\', \'IRIS\', \'PNG\', \'JPEG\', \'JPEG2000\', \'TARGA\', \'TARGA_RAW\',
                \'CINEON\', \'DPX\', \'OPEN_EXR\', \'HDR\', \'TIFF\', \'WEBP\'). Defaults to None.
            color_mode (str | None, optional): Typically one of (\'BW\', \'RGB\', \'RGBA\'). Defaults to None.
            exr_codec (str | None, optional): Codec used to compress exr file. Only used when ``file_format="OPEN_EXR"``,
                options vary depending on the version of Blender, with the following being broadly available:
                (\'NONE\', \'PXR24\', \'ZIP\', \'PIZ\', \'RLE\', \'ZIPS\', \'DWAA\', \'DWAB\'). Defaults to None.
            bit_depth (int | None, optional): Bit depth per channel, also referred to as color-depth. Options depend on the
                chosen file format, with 8, 16 and 32bits being common. Defaults to None.
        """
    @require_initialized_service
    def exposed_include_frames(
        self,
        file_format: FILE_FORMATS = "PNG",
        color_mode: COLOR_MODES = "RGB",
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: Literal[8, 16, 32] = 8,
    ) -> None:
        """Sets up Blender compositor to include ground truth rendered images, bypassing any existing compositor nodes.

        Note:
            For linear intensity renders, use the "OPEN_EXR" format with and 32 or 16 bits.

        Args:
            file_format (str, optional): Format to save ground truth render as. Options vary depending on the version of Blender,
                with the following being broadly available: (\'BMP\', \'IRIS\', \'PNG\', \'JPEG\', \'JPEG2000\', \'TARGA\', \'TARGA_RAW\',
                \'CINEON\', \'DPX\', \'OPEN_EXR\', \'HDR\', \'TIFF\', \'WEBP\'). Defaults to "PNG".
            color_mode (str, optional): Typically one of (\'BW\', \'RGB\', \'RGBA\'). Defaults to "RGB".
            exr_codec (str, optional): Codec used to compress exr file. Only used when ``file_format="OPEN_EXR"``,
                options vary depending on the version of Blender, with the following being broadly available:
                (\'NONE\', \'PXR24\', \'ZIP\', \'PIZ\', \'RLE\', \'ZIPS\', \'DWAA\', \'DWAB\'). Defaults to "DWAA".
            bit_depth (int, optional): Bit depth per channel, also referred to as color-depth. Options depend on the
                chosen file format, with 8, 16 and 32 bits being common. Defaults to 8 bits.

        Raises:
            ValueError: raised when file-format not understood.
        """
    @require_initialized_service
    def exposed_include_depths(
        self,
        preview: bool = True,
        file_format: FILE_FORMATS = "OPEN_EXR",
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: Literal[16, 32] = 32,
    ) -> None:
        """Sets up Blender compositor to include depth map for rendered images.

        Note:
            The preview colormap is re-normalized on a per-frame basis, to visually
            compare across frames, apply colorization after rendering using the CLI.

        Args:
            preview (bool, optional): If true, colorized depth maps, helpful for quick visualizations,
                will be generated alongside ground-truth depth maps. Defaults to True.
            file_format (str, optional): Format of depth maps, one of "OPEN_EXR" or "HDR". Defaults to "OPEN_EXR".
            exr_codec (str, optional): Codec used to compress exr file. Only used when ``file_format="OPEN_EXR"``,
                options vary depending on the version of Blender, with the following being broadly available:
                (\'NONE\', \'PXR24\', \'ZIP\', \'PIZ\', \'RLE\', \'ZIPS\', \'DWAA\', \'DWAB\'). Defaults to "DWAA".
            bit_depth (int, optional): Bit depth per channel, also referred to as color-depth. Options depend on the
                chosen file format, with 8, 16 and 32 bits being common. Defaults to 32 bits.

        Raises:
            ValueError: raised when file-format not understood.
        """
    @require_initialized_service
    def exposed_include_normals(
        self, preview: bool = True, exr_codec: EXR_CODECS = "DWAA", bit_depth: Literal[16, 32] = 32
    ) -> None:
        """Sets up Blender compositor to include normal map for rendered images.

        Args:
            preview (bool, optional): If true, colorized normal maps will also be generated with each vector
                component being remapped from [-1, 1] to [0-255] where XYZ coordinates are mapped channel-wise to RGB.
                Defaults to True.
            exr_codec (str, optional): Codec used to compress exr file. Options vary depending on the version of Blender,
                with the following being broadly available: (\'NONE\', \'PXR24\', \'ZIP\', \'PIZ\', \'RLE\', \'ZIPS\', \'DWAA\', \'DWAB\').
                Defaults to "DWAA".
            bit_depth (int, optional): Bit depth per channel, also referred to as color-depth. Either 16 or 32 bits. Defaults to 32 bits.
        """
    @require_initialized_service
    def exposed_include_flows(
        self,
        preview: bool = True,
        direction: Literal["forward", "backward", "both"] = "forward",
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: Literal[16, 32] = 32,
    ) -> None:
        """Sets up Blender compositor to include optical flow for rendered images.

        Args:
            preview (bool, optional): If true, also save preview visualizations of flow. Defaults to True.
            direction (str, optional): One of \'forward\', \'backward\' or \'both\'. Direction of flow to colorize
                for preview visualization. Only used when ``preview`` is true, otherwise both forward and backward
                flows are saved. Defaults to "forward".
            exr_codec (str, optional): Codec used to compress exr file. Options vary depending on the version of Blender,
                with the following being broadly available: (\'NONE\', \'PXR24\', \'ZIP\', \'PIZ\', \'RLE\', \'ZIPS\', \'DWAA\', \'DWAB\').
                Defaults to "DWAA".
            bit_depth (int, optional): Bit depth per channel, also referred to as color-depth. Options depend on the
                chosen file format, with 8, 16 and 32 bits being common. Defaults to 32 bits.

        Note:
            The preview colormap is re-normalized on a per-frame basis, to visually
            compare across frames, apply colorization after rendering using the CLI.

        Raises:
            ValueError: raised when ``direction`` is not understood.
            RuntimeError: raised when motion blur is enabled as flow cannot be computed.
        """
    @require_initialized_service
    def _include_ids(
        self,
        id_type: Literal["segmentations", "materials"],
        preview: bool = True,
        shuffle: bool = True,
        seed: int = 1234,
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: Literal[16, 32] = 32,
        shade: bool = False,
    ) -> None:
        """Shared logic for including segmentation or material ID maps."""
    @require_initialized_service
    def exposed_include_segmentations(
        self,
        preview: bool = True,
        shuffle: bool = True,
        seed: int = 1234,
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: Literal[16, 32] = 32,
    ) -> None:
        """Sets up Blender compositor to include segmentation maps for rendered images.

        The preview visualization simply assigns a color to each object ID by mapping the
        objects ID value to a hue using a HSV node with saturation=1 and value=1 (except
        for the background which will have a value of 0 to ensure it is black). The assigned
        ID -> object name table is written to ``indices.json`` beside the raw pass.

        Args:
            preview (bool, optional): If true, also save preview visualizations of segmentation. Defaults to True.
            shuffle (bool, optional): Shuffle preview colors, helps differentiate object instances. Defaults to True.
            seed (int, optional): Random seed used when shuffling colors. Defaults to 1234.
            exr_codec (str, optional): Codec used to compress exr file. Options vary depending on the version of Blender,
                with the following being broadly available: (\'NONE\', \'PXR24\', \'ZIP\', \'PIZ\', \'RLE\', \'ZIPS\', \'DWAA\', \'DWAB\').
                Defaults to "DWAA".
            bit_depth (int, optional): Bit depth per channel, also referred to as color-depth.
                Either 16 or 32 bits. Defaults to 32 bits.

        Raises:
            RuntimeError: raised when not using CYCLES, as other renderers do not support a segmentation pass.
        """
    @require_initialized_service
    def exposed_include_materials(
        self,
        preview: bool = True,
        shuffle: bool = True,
        seed: int = 1234,
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: Literal[16, 32] = 32,
    ) -> None:
        """Sets up Blender compositor to include material ID maps for rendered images.

        The preview visualization simply assigns a color to each material ID by mapping the
        materials ID value to a hue using a HSV node with saturation=1 and value=1 (except
        for the background which will have a value of 0 to ensure it is black). The assigned
        ID -> material name table is written to ``indices.json`` beside the raw pass.

        Args:
            preview (bool, optional): If true, also save preview visualizations of material IDs. Defaults to True.
            shuffle (bool, optional): Shuffle preview colors, helps differentiate material instances. Defaults to True.
            seed (int, optional): Random seed used when shuffling colors. Defaults to 1234.
            exr_codec (str, optional): Codec used to compress exr file. Options vary depending on the version of Blender,
                with the following being broadly available: (\'NONE\', \'PXR24\', \'ZIP\', \'PIZ\', \'RLE\', \'ZIPS\', \'DWAA\', \'DWAB\').
                Defaults to "DWAA".
            bit_depth (int, optional): Bit depth per channel, also referred to as color-depth.
                Either 16 or 32 bits. Defaults to 32 bits.

        Raises:
            RuntimeError: raised when not using CYCLES, as other renderers do not support a material ID pass.
        """
    @require_initialized_service
    def exposed_include_diffuse_pass(
        self,
        file_format: FILE_FORMATS = "OPEN_EXR",
        color_mode: COLOR_MODES = "RGB",
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: Literal[8, 16, 32] = 32,
        denoise: bool = True,
    ) -> None:
        """Sets up Blender compositor to include diffuse light passes for rendered images.

        For CYCLES, this includes: Diffuse Direct, Diffuse Indirect and Diffuse Color.
        For EEVEE, this includes: Diffuse Light and Diffuse Color.

        Note:
            When using CYCLES, these extra light passes might be very noisy, especially the indirect ones,
            as they rely on raytracing. To mitigate this, you can either increase the number of samples, or the threshold in the :meth:`cycles_settings <exposed_cycles_settings>`, or/and use the denoise option.

        Args:
            file_format (str, optional): Format to save diffuse passes as. Defaults to "OPEN_EXR".
            color_mode (str, optional): Typically one of (\'BW\', \'RGB\', \'RGBA\'). Defaults to "RGB".
            exr_codec (str, optional): Codec used to compress exr file. Only used when ``file_format="OPEN_EXR"``. Defaults to "DWAA".
            bit_depth (int, optional): Bit depth per channel. Defaults to 32 bits.
            denoise (bool, optional): If true, apply Cycles denoising to the direct and indirect passes
                before saving. The colour pass is left undenoised as it is noise-free by nature.
                Has no effect when not using Cycles. Defaults to True.
        """
    @require_initialized_service
    def exposed_include_specular_pass(
        self,
        file_format: FILE_FORMATS = "OPEN_EXR",
        color_mode: COLOR_MODES = "RGB",
        exr_codec: EXR_CODECS = "DWAA",
        bit_depth: Literal[8, 16, 32] = 32,
        denoise: bool = True,
    ) -> None:
        """Sets up Blender compositor to include specular light passes for rendered images.

        For CYCLES, this includes: Glossy Direct, Glossy Indirect and Glossy Color.
        For EEVEE, this includes: Specular Light and Specular Color.

        Note:
            When using CYCLES, these extra light passes might be very noisy, especially the indirect ones,
            as they rely on raytracing. To mitigate this, you can either increase the number of samples, or the threshold in the :meth:`cycles_settings <exposed_cycles_settings>`, or/and use the denoise option.

        Args:
            file_format (str, optional): Format to save specular passes as. Defaults to "OPEN_EXR".
            color_mode (str, optional): Typically one of (\'BW\', \'RGB\', \'RGBA\'). Defaults to "RGB".
            exr_codec (str, optional): Codec used to compress exr file. Only used when ``file_format="OPEN_EXR"``. Defaults to "DWAA".
            bit_depth (int, optional): Bit depth per channel. Defaults to 32 bits.
            denoise (bool, optional): If true, apply Cycles denoising to the direct and indirect passes
                before saving. The colour pass is left undenoised as it is noise-free by nature.
                Has no effect when not using Cycles. Defaults to True.
        """
    @require_initialized_service
    def exposed_include_points(
        self, preview: bool = True, exr_codec: EXR_CODECS = "DWAA", bit_depth: Literal[16, 32] = 32
    ) -> None:
        """Sets up Blender compositor to include a world-space point map for each frame.

        Note:
            The point map corresponds to world-space positions, like those used in VGGT [1]_,
            and not the camera-centric positions used in DUSt3R [2]_.

        Args:
            preview (bool, optional): If true, colorized point maps will also be generated, where colors are
                assigned based on the absolute fractional world coordinates. Defaults to True.
            exr_codec (str, optional): Codec used to compress exr file. Defaults to "DWAA".
            bit_depth (int, optional): Bit depth per channel. Either 16 or 32 bits. Defaults to 32 bits.

        .. [1] `VGGT: Visual Geometry Grounded Transformer <https://arxiv.org/abs/2503.11651>`_
        .. [2] `DUSt3R: Geometric 3D Vision Made Easy with Unconstrained Image Collections <https://arxiv.org/abs/2312.14132>`_
        """
    def _thermal_config(
        self,
        *,
        initial_temperature_K: float,
        thermal_diffusivity_mm2_s: float,
        density_kg_m3: float,
        specific_heat_J_kgK: float,
        emissivity: float,
        irradiance_scale: float,
        sim_time_s: float,
        timestep_s: float,
        bake_samples: int = 1024,
        irradiance_texture_size: int = 512,
        device: Literal["cuda", "cpu"],
        assignments: str | None = None,
    ) -> tuple[dict, dict, Path, Any]:
        """Resolve thermal material defaults, solver settings, cache root and sidecar."""
    def _thermal_solve(
        self,
        *,
        initial_temperature_K: float,
        thermal_diffusivity_mm2_s: float,
        density_kg_m3: float,
        specific_heat_J_kgK: float,
        emissivity: float,
        irradiance_scale: float,
        sim_time_s: float,
        timestep_s: float,
        bake_samples: int = 1024,
        irradiance_texture_size: int = 512,
        device: Literal["cuda", "cpu"],
        assignments: str | None = None,
        render_domain: Literal["AUTO", "VERTEX", "TEXEL"] = "AUTO",
        atlas_texel_density: float = 1500.0,
        atlas_tile_min: int = 16,
        atlas_tile_max: int = 512,
        atlas_texel_soft_max: int = 500000,
        recompute: bool = False,
    ) -> tuple[dict, Any, Path]:
        """Build the requested sampling plan and solve a fixed scene snapshot."""
    @staticmethod
    def _thermal_atlas_reader_is_managed(material: Any, node: Any) -> bool:
        """Allow replacement only for thermal readers, never ordinary RGB paths."""
    def _thermal_load_pack_atlas_image(self, atlas_path: Path) -> None:
        """Load the EXR :func:`adapter.write_atlas` wrote and (re)register it as the
        ``HeatSim_Temperature_Atlas`` Blender image, packed so the shader (built right
        after this call, by ``thermal_shader.setup_temperature_aov``, and later at render
        time by ``thermal_shader.enter_thermal_scene``) can find it by name -- and so it
        keeps working even if the source EXR under the ``.heatsim`` cache directory later
        moves or is cleaned up.
        """
    @require_initialized_service
    def exposed_prepare_thermal(
        self,
        radiance: bool = True,
        preview: bool = True,
        initial_temperature_K: float = ...,
        thermal_diffusivity_mm2_s: float = ...,
        density_kg_m3: float = ...,
        specific_heat_J_kgK: float = ...,
        emissivity: float = ...,
        irradiance_scale: float = 1.0,
        sim_time_s: float = 1.0,
        timestep_s: float = 0.05,
        bake_samples: int = 1024,
        irradiance_texture_size: int = 512,
        device: Literal["cuda", "cpu"] = "cuda",
        render_domain: Literal["AUTO", "VERTEX", "TEXEL"] = "AUTO",
        atlas_texel_density: float = 1500.0,
        atlas_tile_min: int = 16,
        atlas_tile_max: int = 512,
        atlas_texel_soft_max: int = 500000,
        recompute: bool = False,
        radiance_scale: float = 1.0,
        exr_codec: EXR_CODECS = "ZIP",
        bit_depth: Literal[16, 32] = 32,
        assignments: str | None = None,
        mode: Literal["STATIC", "TRANSIENT"] = "STATIC",
        substeps_per_frame: int = 1,
        laplacian_update_every_steps: int = 1,
        irradiance_bake_mode: Literal["ONCE", "EVERY_N_FRAMES", "EVERY_STEP"] = "EVERY_N_FRAMES",
        irradiance_bake_every_n_frames: int = 1,
        simulation_start_frame: int | None = None,
        simulation_end_frame: int | None = None,
        cache_root: str | None = None,
    ) -> None:
        """Solve a fixed thermal field, write attributes or atlas, and set up the AOV."""
    @require_initialized_service
    def exposed_heatsim_solve(
        self,
        radiance: bool = True,
        preview: bool = True,
        initial_temperature_K: float = ...,
        thermal_diffusivity_mm2_s: float = ...,
        density_kg_m3: float = ...,
        specific_heat_J_kgK: float = ...,
        emissivity: float = ...,
        irradiance_scale: float = 1.0,
        sim_time_s: float = 1.0,
        timestep_s: float = 0.05,
        bake_samples: int = 1024,
        irradiance_texture_size: int = 512,
        device: Literal["cuda", "cpu"] = "cuda",
        render_domain: Literal["AUTO", "VERTEX", "TEXEL"] = "AUTO",
        atlas_texel_density: float = 1500.0,
        atlas_tile_min: int = 16,
        atlas_tile_max: int = 512,
        atlas_texel_soft_max: int = 500000,
        recompute: bool = False,
        radiance_scale: float = 1.0,
        exr_codec: EXR_CODECS = "ZIP",
        bit_depth: Literal[16, 32] = 32,
        assignments: str | None = None,
        mode: Literal["STATIC", "TRANSIENT"] = "STATIC",
        substeps_per_frame: int = 1,
        laplacian_update_every_steps: int = 1,
        irradiance_bake_mode: Literal["ONCE", "EVERY_N_FRAMES", "EVERY_STEP"] = "EVERY_N_FRAMES",
        irradiance_bake_every_n_frames: int = 1,
        simulation_start_frame: int | None = None,
        simulation_end_frame: int | None = None,
        cache_root: str | None = None,
    ) -> None:
        """Solve and cache a fixed thermal field without render outputs, ignoring the render-output
        parameters it accepts for symmetry with :class:`ThermalConfig`."""
    @require_initialized_service
    def exposed_include_thermal(
        self,
        radiance: bool = True,
        preview: bool = True,
        initial_temperature_K: float = ...,
        thermal_diffusivity_mm2_s: float = ...,
        density_kg_m3: float = ...,
        specific_heat_J_kgK: float = ...,
        emissivity: float = ...,
        irradiance_scale: float = 1.0,
        sim_time_s: float = 1.0,
        timestep_s: float = 0.05,
        bake_samples: int = 1024,
        irradiance_texture_size: int = 512,
        device: Literal["cuda", "cpu"] = "cuda",
        render_domain: Literal["AUTO", "VERTEX", "TEXEL"] = "AUTO",
        atlas_texel_density: float = 1500.0,
        atlas_tile_min: int = 16,
        atlas_tile_max: int = 512,
        atlas_texel_soft_max: int = 500000,
        recompute: bool = False,
        radiance_scale: float = 1.0,
        exr_codec: EXR_CODECS = "ZIP",
        bit_depth: Literal[16, 32] = 32,
        assignments: str | None = None,
        mode: Literal["STATIC", "TRANSIENT"] = "STATIC",
        substeps_per_frame: int = 1,
        laplacian_update_every_steps: int = 1,
        irradiance_bake_mode: Literal["ONCE", "EVERY_N_FRAMES", "EVERY_STEP"] = "EVERY_N_FRAMES",
        irradiance_bake_every_n_frames: int = 1,
        simulation_start_frame: int | None = None,
        simulation_end_frame: int | None = None,
        cache_root: str | None = None,
    ) -> None:
        """Add the temperature AOV and optional preview and radiance outputs."""
    @staticmethod
    def _thermal_values(config: dict[str, Any]) -> dict[str, Any]: ...
    @require_initialized_service
    def exposed_configure_thermal(self, config: dict[str, Any]) -> None:
        """Validate one serialized ThermalConfig and prepare both thermal outputs."""
    @require_initialized_service
    def exposed_heatsim_solve_config(self, config: dict[str, Any]) -> None:
        """Validate one serialized ThermalConfig and solve without render outputs."""
    @require_initialized_service
    def exposed_prepare_transient(
        self, config: dict[str, Any], trajectory: str | None = None, render_outputs: bool = True
    ) -> str:
        """Precompute animated heat once, or attach a completed trajectory for another render worker."""
    def _apply_transient_frame(self) -> None:
        """Playback only: rendering the same frame twice never advances heat."""
    @require_initialized_service
    def exposed_load_addons(self, *addons: str) -> None:
        """Load blender addons by name (case-insensitive).

        Args:
            *addons (str): name of addons to load.
        """
    @require_initialized_service
    def exposed_set_resolution(
        self,
        height: tuple[int] | list[int] | int | None = None,
        width: int | None = None,
        resolution_percentage: int = 100,
    ) -> None:
        """Set frame resolution (height, width) in pixels.
        If a single tuple is passed, instead of using keyword arguments, it will be parsed as (height, width).

        Args:
            height (tuple[int] | list[int] | int | None, optional): Height of render in pixels. Defaults to value from file.
            width (int | None, optional): Width of render in pixels. Defaults to value from file.
            resolution_percentage (int, optional): Percentage of the original resolution to render at. Defaults to 100%.

        Raises:
            ValueError: raised if the resolution is not understood, or if a dimension is not positive.
        """
    @require_initialized_service
    def exposed_set_film_transparent(self, enabled: bool) -> None:
        """Enable or disable transparent film.

        With transparent film, the background has zero alpha, which is useful for
        comparing rendered geometry independently of shading.

        Args:
            enabled (bool): Whether to enable transparent film.
        """
    @require_initialized_service
    def exposed_use_motion_blur(self, enable: bool) -> None:
        """Enable/disable motion blur.

        Args:
            enable (bool): If true, enable motion blur.

        Raises:
            RuntimeError: raised when motion blur is enabled as flow cannot be computed.
        """
    @require_initialized_service
    def exposed_use_animations(self, enable: bool) -> None:
        """Enable/disable all animations.

        Args:
            enable (bool): If true, enable animations.
        """
    @staticmethod
    def _is_software_renderer(renderer: str) -> bool:
        """Return whether a Blender GPU renderer string is a software rasterizer."""
    @staticmethod
    def _select_devices(devices: Iterable[Any], device_type: str, use_cpu: bool) -> list[Any]:
        """Pick the devices of the requested type, plus the CPU when ``use_cpu`` is set.

        Args:
            devices (Iterable[Any]): Devices exposed by the Cycles preferences.
            device_type (str): Requested device type, for instance ``CUDA`` or ``CPU``.
            use_cpu (bool): Also enable CPU devices alongside a GPU backend.

        Returns:
            list[Any]: Devices to activate.
        """
    @require_initialized_service
    def exposed_set_engine(self, engine: RENDER_ENGINES | None = None) -> str:
        """Select the scene render engine.

        Args:
            engine (RENDER_ENGINES | None, optional): Engine to select. None keeps the blend
                file\'s engine. Defaults to None.

        Raises:
            RuntimeError: raised when EEVEE Next is requested on Blender < 4.2.

        Returns:
            str: Engine family, ``"CYCLES"`` or ``"EEVEE"``, or the current identifier for
                an unknown engine.
        """
    @require_initialized_service
    def exposed_eevee_settings(
        self, samples: int = 64, use_raytracing: bool = False, use_shadows: bool = True, use_taa: bool = False
    ) -> None:
        """Apply EEVEE settings.

        Args:
            samples (int, optional): TAA render samples. Defaults to 64.
            use_raytracing (bool, optional): Enable screen-space ray tracing. Defaults to False.
            use_shadows (bool, optional): Enable shadows. Defaults to True.
            use_taa (bool, optional): Reuse previous frames during TAA.
                Output can depend on frame order and job partitioning. Defaults to False.

        Raises:
            ValueError: raised when samples is not positive.
        """
    @require_initialized_service
    def exposed_cycles_settings(
        self,
        device_type: str | None = None,
        use_cpu: bool | None = None,
        adaptive_threshold: float | None = None,
        max_samples: int | None = None,
        use_denoising: bool | None = None,
    ) -> list[str]:
        """Enables/activates cycles render devices and settings.

        Note: A default arguments of ``None`` means do not change setting inherited from blendfile.

        Args:
            device_type (str, optional): Name of device to use, one of "cpu", "cuda", "optix", "metal", etc.
                See `blender docs <https://docs.blender.org/manual/en/latest/render/cycles/gpu_rendering.html>`_
                for full list. Defaults to None.
            use_cpu (bool, optional): Boolean flag to enable CPUs alongside GPU devices. Defaults to None.
            adaptive_threshold (float, optional): Set noise threshold upon which to stop taking samples. Defaults to None.
            max_samples (int, optional): Maximum number of samples per pixel to take. Defaults to None.
            use_denoising (bool, optional): If enabled, a denoising pass will be used. Defaults to None.

        Raises:
            RuntimeError: raised when no devices are found.
            ValueError: raised when setting ``use_cpu`` is required.

        Returns:
            list[str]: Name of activated devices.
        """
    @require_initialized_service
    def exposed_unbind_camera(self, clear_animations: bool = True) -> None:
        """Remove constraints, animations and parents from main camera.

        Note: In order to undo this, you'll need to re-initialize.

        Args:
            clear_animations (bool, optional): If true clear animation data for camera.
        """
    @require_initialized_service
    def exposed_move_keyframes(self, scale: float = 1.0, shift: float = 0.0) -> None:
        """Adjusts keyframes in Blender animations, keypoints are first scaled then shifted.

        Args:
            scale (float, optional): Factor used to rescale keyframe positions along x-axis. Defaults to 1.0.
            shift (float, optional): Factor used to shift keyframe positions along x-axis. Defaults to 0.0.

        Raises:
            RuntimeError: raised if trying to move keyframes beyond blender's limits.
        """
    def _make_rotations_compatible(self) -> None:
        """Make each rotation's keyframes interpolate the short way around.

        Rotations are keyed as independent per-component fcurves, but interpolating between two
        of them is only well-defined for the rotation as a whole: a component that wrapped across
        ±π, or a quaternion that flipped sign, makes blender turn the long way between adjacent
        keyframes. Rebuilding each keyframe's rotation and making it compatible with the previous
        one is what blender's euler filter does.
        """
    @require_initialized_service
    def exposed_set_current_frame(self, frame_number: int) -> None:
        """Set current frame number. This might advance any animations.

        Args:
            frame_number (int): index of frame to skip to.
        """
    def _camera_type_signature(self) -> tuple[str, str | None]:
        """Return the active camera type and, for panoramas, its projection type."""
    def _require_camera_type_constant(self) -> None:
        """Reject changes to the camera type or panorama projection mid-render."""
    def _require_panorama_engine(self) -> None:
        """Reject engines that cannot render panoramic cameras."""
    def _fisheye_camera_info(self) -> dict[str, Any]:
        """Return intrinsics for a polynomial fisheye panorama camera."""
    @require_initialized_service
    def exposed_camera_info(self) -> dict[str, Any]:
        """Return a dictionary with camera intrinsics.

        Returns:
            dict[str, Any]: dictionary containing camera parameters.
        """
    @require_initialized_service
    def exposed_camera_extrinsics(self) -> npt.NDArray[np.floating]:
        """Get the 4x4 transform matrix encoding the current camera pose.

        Returns:
            npt.NDArray[np.floating]: Current camera pose in matrix form.
        """
    @require_initialized_service
    @validate_camera_moved
    def exposed_position_camera(
        self,
        location: npt.ArrayLike | None = None,
        rotation: npt.ArrayLike | None = None,
        look_at: npt.ArrayLike | None = None,
        in_order: bool = True,
    ) -> None:
        """Positions and orients camera according to specified parameters. All transformations are local,
        use :meth:`unbind_camera <exposed_unbind_camera>` to ensure position is set in world coordinates.

        Note: Only one of ``look_at`` or ``rotation`` can be set at once.

        Args:
            location (npt.ArrayLike, optional): Location to place camera in 3D space. Defaults to none.
            rotation (npt.ArrayLike, optional): Rotation matrix for camera. Defaults to none.
            look_at (npt.ArrayLike, optional): Location to point camera. Defaults to none.
            in_order (bool, optional): If set, assume current camera pose is from previous/next
                frame and ensure new rotation set by ``look_at`` is compatible with current position.
                Without this, a rotations will stay in the [-pi, pi] range and this wrapping will
                mess up interpolations. Only used when ``look_at`` is set. Defaults to True.

        Raises:
            ValueError: raised if camera orientation is over-defined.
        """
    @require_initialized_service
    @validate_camera_moved
    def exposed_rotate_camera(self, angle: float) -> None:
        """Rotate camera around it's optical axis, relative to current orientation. All transformations are local,
        use :meth:`unbind_camera <exposed_unbind_camera>` to ensure position is set in world coordinates.

        Args:
            angle: Relative amount to rotate by (clockwise, in radians).
        """
    @require_initialized_service
    @validate_camera_moved
    def exposed_offset_camera(self, offset: npt.ArrayLike) -> None:
        """Move camera by a given vector in its local coordinate frame.

        Args:
            offset (npt.ArrayLike): Amount to offset by (x, y, z) in local coordinates.
        """
    @require_initialized_service
    def exposed_set_camera_keyframe(self, frame_num: int, matrix: npt.ArrayLike | None = None) -> None:
        """Set camera keyframe at given frame number.
        If camera matrix is not supplied, currently set camera position/rotation/scale will be used,
        this allows users to set camera position using :meth:`position_camera <exposed_position_camera>`
        and :meth:`rotate_camera <exposed_rotate_camera>`.

        Args:
            frame_num (int): index of frame to set keyframe for.
            matrix (npt.ArrayLike | None, optional): 4x4 camera transform, if not supplied,
                use current camera matrix. Defaults to None.
        """
    @require_initialized_service
    def exposed_set_animation_range(
        self, start: int | None = None, stop: int | None = None, step: int | None = None
    ) -> None:
        """Set animation range for scene.

        Args:
            start (int | None, optional): frame start, inclusive. Defaults to None.
            stop (int | None, optional): frame stop, exclusive. Defaults to None.
            step (int | None, optional): frame interval. Defaults to None.
        """
    def _frame_indices(self, frame: int) -> tuple[str, str]:
        """Return the subfolder and filename stem for a frame."""
    def _warn_if_no_outputs(self) -> None: ...
    def _frame_output_paths(self, frame: int) -> dict[str, Path]:
        """Return the expected output path for every registered output at ``frame``."""
    def _set_output_locations(self, frame: int, *, staging_root: Path | None = None) -> None:
        """Point outputs at ``frame``.

        ``staging_root`` redirects writes into a per-frame staging directory. In that
        mode ``slot.name`` is deliberately left unchanged: Blender versions differ in
        how they expand it, and the staged file is renamed to the canonical path later.
        Only its extension is used when computing that final path.

        Final paths are computed separately by :meth:`_frame_output_paths`.
        """
    def _save_frame_metadata(self, frame: int) -> None: ...
    @contextmanager
    def _temporary_scene_range(self, start: int, end: int, step: int) -> Iterator[None]:
        """Temporarily set the scene frame range."""
    @contextmanager
    def _preserve_render_filepath(self) -> Iterator[None]:
        """Restore the scene render filepath after a batch changes it."""
    def _render_batch(
        self, frame_start: int, frame_end: int, frame_step: int, update_fn: UpdateFn | None = None
    ) -> None:
        """Render one contiguous run through Blender's animation loop.

        Outputs go to per-frame staging directories because Blender versions differ in
        how they expand file-output filenames. Each frame is renamed to the canonical
        dataset path in ``render_post``; the next frame's directory is staged there too.
        Without a composites output, the main render result is also staged and discarded.
        """
    @require_initialized_service
    def exposed_render_current_frame(self, allow_skips: bool = True, dry_run: bool = False) -> None:
        """Generates a single frame in Blender at the current camera location,
        return the file paths for that frame, potentially including depth, normals, etc.

        Note:
            This method renders the current frame as-is, it assumes the camera position,
            frame number and all other parameters have been set.

        Args:
            allow_skips (bool, optional): if true, blender will not re-render and overwrite existing frames.
                Applies to every selected output; the render is skipped only when all of them exist. Defaults to True.
            dry_run (bool, optional): if true, nothing will be rendered at all. Defaults to False.
        """
    @require_initialized_service
    def exposed_render_frame(self, frame_number: int, allow_skips: bool = True, dry_run: bool = False) -> None:
        """Render one camera frame using the current scene state."""
    @require_initialized_service
    def exposed_render_frames(
        self,
        frame_numbers: Iterable[int],
        allow_skips: bool = True,
        dry_run: bool = False,
        update_fn: UpdateFn | None = None,
    ) -> None:
        """Render all requested frames and return associated transforms dictionary.

        Args:
            frame_numbers (Iterable[int]): frames to render.
            allow_skips (bool, optional): if true, blender will not re-render and overwrite existing frames.
                Applies to every selected output; the render is skipped only when all of them exist. Defaults to True.
            dry_run (bool, optional): if true, nothing will be rendered at all. Defaults to False.
            update_fn (UpdateFn, optional): callback function to track render progress. Will first be called with ``total`` kwarg,
                indicating number of steps to be taken, then will be called with ``advance=1`` at every step. Closely mirrors the
                `rich.Progress API <https://rich.readthedocs.io/en/stable/reference/progress.html#rich.progress.Progress.update>`_.
                Defaults to None.

        Raises:
            RuntimeError: raised if trying to render frames beyond blender's limits.
        """
    @require_initialized_service
    def exposed_render_animation(
        self,
        frame_start: int | None = None,
        frame_end: int | None = None,
        frame_step: int | None = None,
        allow_skips: bool = True,
        dry_run: bool = False,
        update_fn: UpdateFn | None = None,
    ) -> None:
        """Determines frame range to render, sets camera positions and orientations, and renders all frames in animation range.

        Note: All frame start/end/step arguments are absolute quantities, applied after any keyframe moves.
              If the animation is from (1-100) and you've scaled it by calling :meth:`move_keyframes(scale=2.0) <exposed_move_keyframes>`
              then calling :meth:`render_animation(frame_start=1, frame_end=100) <exposed_render_animation>` will only render half of the animation.
              By default the whole animation will render when no start/end and step values are set.

        Args:
            frame_start (int, optional): Starting index (inclusive) of frames to render as seen in blender. Defaults to None, meaning value from ``.blend`` file.
            frame_end (int, optional): Ending index (inclusive) of frames to render as seen in blender. Defaults to None, meaning value from ``.blend`` file.
            frame_step (int, optional): Skip every nth frame. Defaults to None, meaning value from ``.blend`` file.
            allow_skips (bool, optional): Same as :meth:`render_current_frame <exposed_render_current_frame>`.
            dry_run (bool, optional): Same as :meth:`render_current_frame <exposed_render_current_frame>`.
            update_fn (UpdateFn, optional): Same as :meth:`render_frames <exposed_render_frames>`.

        Raises:
            ValueError: raised if scene and camera are entirely static.
        """
    @require_initialized_service
    def exposed_render_playblast(
        self,
        frame_start: int | None = None,
        frame_end: int | None = None,
        frame_step: int | None = None,
        video: bool = True,
        allow_skips: bool = True,
        dry_run: bool = False,
        update_fn: UpdateFn | None = None,
    ) -> None:
        """Render a fast preview of the animation using Blender's viewport/OpenGL renderer.

        This uses :meth:`bpy.ops.render.opengl <bpy.ops.render.opengl>` in animation mode, which reuses
        whatever viewport engine, shading and anti-aliasing settings are configured in the blend-file
        (these are NOT affected by :class:`RenderConfig <visionsim.simulate.config.RenderConfig>`).
        Output is written to a dedicated ``playblast/`` directory, separate from any ground truth outputs.

        Note: All frame start/end/step arguments are absolute quantities, applied after any keyframe moves.
              By default the whole animation will render when no start/end and step values are set.
        Note: This does NOT restore the context it was called in. Like the other render methods, the scene
              is mutated in place (frame range, render filepath, image/file format and registered outputs).
              Reopen the blend-file if you need to reset these attributes.

        Args:
            frame_start (int, optional): Starting index (inclusive) of frames to render as seen in blender.
                Defaults to None, meaning value from ``.blend`` file.
            frame_end (int, optional): Ending index (inclusive) of frames to render as seen in blender.
                Defaults to None, meaning value from ``.blend`` file.
            frame_step (int, optional): Skip every nth frame. Defaults to None, meaning value from ``.blend`` file.
            video (bool, optional): If true, encode the preview as a single video file (``playblast/playblast.mp4``).
                If false, save a sequence of PNG images (``playblast/0001.png``, ...) along with a ``playblast/transforms.db``
                metadata database. Defaults to True.
            allow_skips (bool, optional): If true, skip rendering when the output already exists. Defaults to True.
            dry_run (bool, optional): If true, nothing will be rendered at all. Defaults to False.
            update_fn (UpdateFn, optional): Same as :meth:`render_frames <exposed_render_frames>`.

        Raises:
            RuntimeError: raised if the running Blender version is too old to support this feature, or if
                there is no window/3D-viewport context available (eg: Blender is running in background mode).
            ValueError: raised if scene and camera are entirely static.
        """
    @require_initialized_service
    def exposed_save_file(self, path: str | os.PathLike) -> None:
        """Save the opened blender file. This is useful for introspecting the state of the compositor/scene/etc.

        Args:
            path (str | os.PathLike): path where to save blendfile.

        Raises:
            ValueError: raised if file already exists.
        """

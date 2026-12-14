from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from visionsim.types import EXR_CODECS, FILE_FORMATS, RENDER_ENGINES, MemSize
from visionsim.utils.config_file import ConfigIO


@dataclass
class CompositesConfig:
    """Same as :meth:`FramesConfig`, except with all defaults set to ``None`` such that they are inherited from the blendfile.
    For more information see :meth:`include_composites <visionsim.simulate.service.BlenderService.exposed_include_composites>`."""

    file_format: FILE_FORMATS | None = None
    """File format used to save composited frames"""
    color_mode: Literal["BW", "RGB", "RGBA"] | None = None
    """Mode to save composited frames in: grayscale, color or color+alpha"""
    exr_codec: EXR_CODECS | None = None
    """Encoding used to compress EXRs, only used when ``file_format='OPEN_EXR'``"""
    bit_depth: int | None = None
    """Bit depth for intensity frames. Usually 8 for pngs, 32 or 16 bits for OPEN_EXR"""


@dataclass
class FramesConfig:
    """Same as :meth:`CompositesConfig`, except with sensible defaults.
    For more information see :meth:`include_frames <visionsim.simulate.service.BlenderService.exposed_include_frames>`."""

    file_format: FILE_FORMATS = "PNG"
    """File format used to save ground truth frames"""
    color_mode: Literal["BW", "RGB", "RGBA"] = "RGB"
    """Mode to save ground truth frames in: grayscale, color or color+alpha"""
    exr_codec: EXR_CODECS = "DWAA"
    """Encoding used to compress EXRs, only used when ``file_format='OPEN_EXR'``"""
    bit_depth: Literal[8, 16, 32] = 8
    """Bit depth for intensity frames. Usually 8 for pngs, 32 or 16 bits for OPEN_EXR"""


@dataclass
class DepthsConfig:
    """For more information see :meth:`include_depths <visionsim.simulate.service.BlenderService.exposed_include_depths>`."""

    preview: bool = True
    """Also save colorized depth maps as PNGs"""
    file_format: Literal["OPEN_EXR", "HDR"] = "OPEN_EXR"
    """File format used to save depth maps"""
    exr_codec: EXR_CODECS = "DWAA"
    """Encoding used to compress EXRs, only used when ``file_format='OPEN_EXR'``"""
    bit_depth: Literal[16, 32] = 32
    """Bit depth used for saving depth maps. Usually 32 or 16 bits for OPEN_EXR and 32 for HDR"""


@dataclass
class NormalsConfig:
    """For more information see :meth:`include_normals <visionsim.simulate.service.BlenderService.exposed_include_normals>`."""

    preview: bool = True
    """Also save colorized normal maps as PNGs"""
    exr_codec: EXR_CODECS = "DWAA"
    """Encoding used to compress EXRs"""
    bit_depth: Literal[16, 32] = 32
    """Bit depth used for saving normal maps"""


@dataclass
class FlowsConfig:
    """For more information see :meth:`include_flows <visionsim.simulate.service.BlenderService.exposed_include_flows>`."""

    preview: bool = True
    """Also save colorized flow maps as PNGs"""
    direction: Literal["forward", "backward", "both"] = "forward"
    """Direction of flow to colorize for preview visualization. Only used when ``preview`` is true"""
    exr_codec: EXR_CODECS = "DWAA"
    """Encoding used to compress EXRs"""
    bit_depth: Literal[16, 32] = 32
    """Bit depth used for saving flow maps"""


@dataclass
class SegmentationsConfig:
    """For more information see :meth:`include_segmentations <visionsim.simulate.service.BlenderService.exposed_include_segmentations>`."""

    preview: bool = True
    """Also save colorized segmentation maps as PNGs"""
    shuffle: bool = True
    """Shuffle preview colors, helps differentiate object instances"""
    seed: int = 1234
    """Random seed used when shuffling colors"""
    exr_codec: EXR_CODECS = "DWAA"
    """Encoding used to compress EXRs"""
    bit_depth: Literal[16, 32] = 32
    """Bit depth used for saving segmentation maps"""


@dataclass
class MaterialsConfig:
    """For more information see :meth:`include_materials <visionsim.simulate.service.BlenderService.exposed_include_materials>`."""

    preview: bool = True
    """Also save colorized material passes as PNGs"""
    shuffle: bool = True
    """Shuffle preview colors, helps differentiate material instances"""
    seed: int = 1234
    """Random seed used when shuffling colors"""
    exr_codec: EXR_CODECS = "DWAA"
    """Encoding used to compress EXRs"""
    bit_depth: Literal[16, 32] = 32
    """Bit depth used for saving material maps"""


@dataclass
class DiffusePassConfig:
    """For more information see :meth:`include_diffuse_pass <visionsim.simulate.service.BlenderService.exposed_include_diffuse_pass>`."""

    file_format: FILE_FORMATS = "OPEN_EXR"
    """File format used to save diffuse passes"""
    color_mode: Literal["BW", "RGB", "RGBA"] = "RGB"
    """Mode to save diffuse passes in: grayscale, color or color+alpha"""
    exr_codec: EXR_CODECS = "DWAA"
    """Encoding used to compress EXRs"""
    bit_depth: Literal[8, 16, 32] = 32
    """Bit depth used for saving diffuse passes"""
    denoise: bool = True
    """If true, apply denoising to the direct and indirect diffuse passes (Cycles only)"""


@dataclass
class SpecularPassConfig:
    """For more information see :meth:`include_specular_pass <visionsim.simulate.service.BlenderService.exposed_include_specular_pass>`."""

    file_format: FILE_FORMATS = "OPEN_EXR"
    """File format used to save specular passes"""
    color_mode: Literal["BW", "RGB", "RGBA"] = "RGB"
    """Mode to save specular passes in: grayscale, color or color+alpha"""
    exr_codec: EXR_CODECS = "DWAA"
    """Encoding used to compress EXRs"""
    bit_depth: Literal[8, 16, 32] = 32
    """Bit depth used for saving specular passes"""
    denoise: bool = True
    """If true, apply denoising to the direct and indirect specular passes (Cycles only)"""


@dataclass
class TransmissionPassConfig:
    """For more information see :meth:`include_transmission_pass <visionsim.simulate.service.BlenderService.exposed_include_transmission_pass>`."""

    file_format: FILE_FORMATS = "OPEN_EXR"
    """File format used to save transmission passes"""
    color_mode: Literal["BW", "RGB", "RGBA"] = "RGB"
    """Mode to save transmission passes in: grayscale, color or color+alpha"""
    exr_codec: EXR_CODECS = "DWAA"
    """Encoding used to compress EXRs"""
    bit_depth: Literal[8, 16, 32] = 32
    """Bit depth used for saving transmission passes"""
    denoise: bool = True
    """If true, apply denoising to the direct and indirect transmission passes (Cycles only)"""


@dataclass
class EmissionPassConfig:
    """For more information see :meth:`include_emission_pass <visionsim.simulate.service.BlenderService.exposed_include_emission_pass>`."""

    file_format: FILE_FORMATS = "OPEN_EXR"
    """File format used to save the emission pass"""
    color_mode: Literal["BW", "RGB", "RGBA"] = "RGB"
    """Mode to save the emission pass in: grayscale, color or color+alpha"""
    exr_codec: EXR_CODECS = "DWAA"
    """Encoding used to compress EXRs"""
    bit_depth: Literal[8, 16, 32] = 32
    """Bit depth used for saving the emission pass"""


@dataclass
class PointsConfig:
    """For more information see :meth:`include_points <visionsim.simulate.service.BlenderService.exposed_include_points>`."""

    preview: bool = True
    """Also save colorized point maps as PNGs"""
    exr_codec: EXR_CODECS = "DWAA"
    """Encoding used to compress EXRs"""
    bit_depth: Literal[16, 32] = 32
    """Bit depth used for saving point maps"""


@dataclass
class CyclesConfig:
    """For more information see :meth:`cycles_settings <visionsim.simulate.service.BlenderService.exposed_cycles_settings>`."""

    device_type: Literal["cpu", "cuda", "optix", "metal"] = "optix"
    """Name of device to use, one of "cpu", "cuda", "optix", "metal", etc"""
    adaptive_threshold: float = 0.05
    """Noise threshold of rendered images, for higher quality frames make this threshold smaller.
    The default value is intentionally a little high to speed up renders"""
    max_samples: int = 256
    """Maximum number of samples per pixel to take"""
    use_denoising: bool = True
    """If enabled, a denoising pass will be used"""

    def __post_init__(self) -> None:
        if isinstance(self.max_samples, bool) or self.max_samples < 1:
            raise ValueError("cycles.max_samples must be a positive integer")


@dataclass
class EeveeConfig:
    """For more information see :meth:`eevee_settings <visionsim.simulate.service.BlenderService.exposed_eevee_settings>`."""

    samples: int = 64
    """TAA render samples per frame."""
    use_raytracing: bool = False
    """Enable screen-space ray tracing."""
    use_shadows: bool = True
    """Enable shadows."""
    use_taa: bool = False
    """Reuse previous frames during TAA. Output can depend on frame order and job
    partitioning."""

    def __post_init__(self) -> None:
        if isinstance(self.samples, bool) or self.samples < 1:
            raise ValueError("eevee.samples must be a positive integer")


@dataclass
class ThermalConfig:
    mode: Literal["STATIC", "TRANSIENT"] = "STATIC"
    """TRANSIENT follows scene animation and preserves temperatures between frames."""
    substeps_per_frame: int = 1
    """Thermal steps per animation frame (TRANSIENT only)."""
    laplacian_update_every_steps: int = 1
    """Rebuild moving heat-transfer connections every N thermal steps."""
    irradiance_bake_mode: Literal["ONCE", "EVERY_N_FRAMES", "EVERY_STEP"] = "EVERY_N_FRAMES"
    irradiance_bake_every_n_frames: int = 1
    simulation_start_frame: int | None = None
    simulation_end_frame: int | None = None
    cache_root: Path | None = None
    """Optional thermal cache destination; transient runs use unique subdirectories."""
    # --- outputs ---
    radiance: bool = True
    """If true, also render the gray-body thermal-camera radiance image (second render pass)"""
    preview: bool = True
    """Also save an inferno-colormap PNG preview of the temperature map"""
    assignments: Path | None = None
    """Path to a thermal material assignment sidecar (``<scene>.thermal.json``). When set, thermal properties
    are resolved per material slot from the sidecar; otherwise authored object values or the global defaults
    below apply. Sidecars are described in the thermal rendering tutorial."""
    # Generic fallback estimates, independent of named material presets.
    # Used where neither a sidecar preset nor an authored object value applies.
    initial_temperature_K: float = 295.0
    """Default initial temperature for meshes without a per-object value"""
    thermal_diffusivity_mm2_s: float = 0.17
    """Default thermal diffusivity (mm^2/s)"""
    density_kg_m3: float = 1330.0
    """Default material density (kg/m^3)"""
    specific_heat_J_kgK: float = 880.0
    """Default specific heat (J/kg*K)"""
    emissivity: float = 0.9
    """Default surface emissivity in [0, 1]"""
    # --- solver ---
    irradiance_scale: float = 1.0
    """Scale factor applied to computed irradiance (heating input)"""
    sim_time_s: float = 1.0
    """Total simulated time in seconds (static scene mode)"""
    timestep_s: float = 0.05
    """Solver timestep in seconds"""
    bake_samples: int = 1024
    """Cycles irradiance bake samples; adaptive sampling is disabled."""
    irradiance_texture_size: int = 512
    """Width and height of the square Cycles albedo and irradiance bakes."""
    device: Literal["cuda", "cpu"] = "cuda"
    """Torch device for the solve; falls back to cpu if cuda is unavailable"""
    # --- thermal atlas (texel-domain render) ---
    render_domain: Literal["AUTO", "VERTEX", "TEXEL"] = "AUTO"
    """AUTO selects texels for coarse surfaces and vertices for suitable dense meshes.

    TEXEL forces atlas sampling; VERTEX forces mesh-vertex sampling.
    """
    atlas_texel_density: float = 1500.0
    """Target solve texels per square metre on atlas-selected surfaces."""
    atlas_tile_min: int = 16
    """Minimum atlas tile side, in texels (per object)."""
    atlas_tile_max: int = 512
    """Maximum atlas tile side, in texels (per object)."""
    atlas_texel_soft_max: int = 500_000
    """Soft ceiling on total atlas texels + retained vertices; exceeding it rescales the
    effective density down uniformly and warns, rather than allocating an unbounded solve."""
    # --- radiance render ---
    recompute: bool = False
    """Bypass reusable thermal solve results and regenerate bakes."""
    radiance_scale: float = 1.0
    """Gray-body emission magnitude knob for the thermal_radiance render"""
    # --- file formats (mirror DepthsConfig) ---
    exr_codec: EXR_CODECS = "ZIP"
    """Encoding used to compress EXRs"""
    bit_depth: Literal[16, 32] = 32
    """Bit depth for temperature/radiance EXRs"""

    def __post_init__(self) -> None:
        if self.mode not in {"STATIC", "TRANSIENT"}:
            raise ValueError("thermal.mode must be STATIC or TRANSIENT")
        if self.irradiance_bake_mode not in {"ONCE", "EVERY_N_FRAMES", "EVERY_STEP"}:
            raise ValueError("Invalid thermal.irradiance_bake_mode")
        for name in ("substeps_per_frame", "laplacian_update_every_steps", "irradiance_bake_every_n_frames"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"thermal.{name} must be a positive integer")
        for name in ("simulation_start_frame", "simulation_end_frame"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                raise ValueError(f"thermal.{name} must be a nonnegative integer")
        if (
            self.simulation_start_frame is not None
            and self.simulation_end_frame is not None
            and self.simulation_end_frame < self.simulation_start_frame
        ):
            raise ValueError("Thermal simulation end precedes start")
        positive = (
            "thermal_diffusivity_mm2_s",
            "density_kg_m3",
            "specific_heat_J_kgK",
            "sim_time_s",
            "timestep_s",
            "atlas_texel_density",
        )
        for name in positive:
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"thermal.{name} must be finite and positive")
        for name in ("initial_temperature_K", "irradiance_scale", "radiance_scale"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"thermal.{name} must be finite and nonnegative")
        if not 0 <= self.emissivity <= 1 or not math.isfinite(self.emissivity):
            raise ValueError("thermal.emissivity must be in [0, 1]")
        if self.render_domain not in {"AUTO", "VERTEX", "TEXEL"}:
            raise ValueError("thermal.render_domain must be AUTO, VERTEX or TEXEL")
        if self.bake_samples < 1 or self.irradiance_texture_size < 1:
            raise ValueError("thermal bake resolution and samples must be positive")
        if not 1 <= self.atlas_tile_min <= self.atlas_tile_max:
            raise ValueError("thermal atlas tile bounds are invalid")
        if self.atlas_texel_soft_max < 1:
            raise ValueError("thermal atlas budget must be positive")


@dataclass
class RenderConfig(ConfigIO):
    executable: Path | None = None
    """Path to blender executable"""
    height: int | None = None
    """Height of rendered frames in pixels"""
    width: int | None = None
    """Width of rendered frames in pixels"""
    resolution_percentage: int = 100
    """Percentage of the original resolution to render at"""
    engine: RENDER_ENGINES | None = None
    """Render engine to use. None inherits the blend file's engine."""
    cycles: CyclesConfig = field(default_factory=CyclesConfig)
    """Cycles render settings."""
    eevee: EeveeConfig = field(default_factory=EeveeConfig)
    """EEVEE render settings."""
    include_composites: bool = False
    """If true, enable composited outputs"""
    composites: CompositesConfig = field(default_factory=CompositesConfig)
    """Composited frames configuration options"""
    include_frames: bool = True
    """If true, enable ground truth frame outputs"""
    frames: FramesConfig = field(default_factory=FramesConfig)
    """Ground truth frames configuration options"""
    include_depths: bool = False
    """If true, enable depth map outputs"""
    depths: DepthsConfig = field(default_factory=DepthsConfig)
    """Depth maps configuration options"""
    include_normals: bool = False
    """If true, enable normal map outputs"""
    normals: NormalsConfig = field(default_factory=NormalsConfig)
    """Normal maps configuration options"""
    include_flows: bool = False
    """If true, enable optical flow outputs"""
    flows: FlowsConfig = field(default_factory=FlowsConfig)
    """Optical flow configuration options"""
    include_segmentations: bool = False
    """If true, enable segmentation map outputs"""
    segmentations: SegmentationsConfig = field(default_factory=SegmentationsConfig)
    """Segmentation maps configuration options"""
    include_materials: bool = False
    """If true, enable material map outputs"""
    materials: MaterialsConfig = field(default_factory=MaterialsConfig)
    """Material maps configuration options"""
    include_diffuse_pass: bool = False
    """If true, enable diffuse light pass outputs"""
    diffuse_pass: DiffusePassConfig = field(default_factory=DiffusePassConfig)
    """Diffuse light passes configuration options"""
    include_specular_pass: bool = False
    """If true, enable specular light pass outputs"""
    specular_pass: SpecularPassConfig = field(default_factory=SpecularPassConfig)
    """Specular light passes configuration options"""
    include_transmission_pass: bool = False
    """If true, enable transmission light pass outputs"""
    transmission_pass: TransmissionPassConfig = field(default_factory=TransmissionPassConfig)
    """Transmission light passes configuration options"""
    include_emission_pass: bool = False
    """If true, enable the emission light pass output"""
    emission_pass: EmissionPassConfig = field(default_factory=EmissionPassConfig)
    """Emission light pass configuration options"""
    include_points: bool = False
    """If true, enable world-space point map outputs"""
    points: PointsConfig = field(default_factory=PointsConfig)
    """Point maps configuration options"""
    include_thermal: bool = False
    """If true, enable thermal outputs (temperature map + thermal-camera radiance)"""
    thermal: ThermalConfig = field(default_factory=ThermalConfig)
    """Thermal modality configuration options"""
    include_all: bool = False
    """If true, enable all ground truth outputs; applied by :meth:`resolved`"""
    previews: bool = True
    """If false, disable all preview visualizations of auxiliary outputs; applied by :meth:`resolved`"""
    keyframe_multiplier: float = 1.0
    """Stretch keyframes by this amount, eg: 2.0 will slow down time"""
    timeout: int = 0
    """Maximum allowed time in seconds to wait to connect to render instance; zero uses the assigned port directly"""
    autoexec: bool = True
    """If true, allow python execution of embedded scripts (warning: potentially dangerous)"""
    log_dir: Path = Path("logs/")
    """Directory to use for logging"""
    allow_skips: bool = True
    """If true, skip rendering a frame if it already exists"""
    unbind_camera: bool = False
    """Free the camera from it's parents, any constraints and animations it may have. 
    Ensures it uses the world's coordinate frame and the provided camera trajectory"""
    use_animations: bool = True
    """Allow any animations to play out, if false, scene will be static"""
    use_motion_blur: bool | None = None
    """Enable realistic motion blur. cannot be used if also rendering optical flow"""
    film_transparent: bool | None = None
    """Enable or disable transparent film. Defaults to the value saved in the blend-file"""
    addons: list[str] | None = None
    """List of extra addons to enable"""
    jobs: int = 1
    """Number of concurrent render jobs"""
    autoscale: bool = False
    """Set number of jobs automatically based on available VRAM and `max_job_vram` when enabled"""
    max_job_vram: MemSize | None = None
    """Maximum allowable VRAM per job in bytes (limit is not enforced, simply used for `autoscale`);
    required when `autoscale` is enabled"""
    camera_offset: tuple[float, float, float] | None = None
    """Camera offset to apply in local coordinates (x, y, z)."""

    def resolved(self) -> RenderConfig:
        """Return a copy with ``include_all`` and ``previews`` applied to the individual pass options.

        The configuration stays declarative: ``include_all`` and ``previews`` are only
        expanded when the render actually starts, so instances parsed by tyro keep the
        values the user expressed. Calling this method repeatedly is safe.

        Returns:
            RenderConfig: Copy of this configuration with all aliases resolved.
        """
        config = deepcopy(self)

        if config.include_all:
            config.include_composites = True
            config.include_frames = True
            config.include_depths = True
            config.include_normals = True
            config.include_flows = True
            config.include_segmentations = True
            config.include_materials = True
            config.include_diffuse_pass = True
            config.include_specular_pass = True
            config.include_transmission_pass = True
            config.include_emission_pass = True
            config.include_points = True
            config.include_thermal = True

        config.depths.preview &= config.previews
        config.normals.preview &= config.previews
        config.flows.preview &= config.previews
        config.segmentations.preview &= config.previews
        config.materials.preview &= config.previews
        config.points.preview &= config.previews
        config.thermal.preview &= config.previews

        return config

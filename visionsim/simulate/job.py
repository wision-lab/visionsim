from __future__ import annotations

import io
import logging
import os
from dataclasses import asdict

from visionsim.simulate.blender import BlenderClient, BlenderClients
from visionsim.simulate.config import RenderConfig
from visionsim.types import UpdateFn

logger = logging.getLogger(__name__)


def _log_config(config: RenderConfig, label: str) -> None:
    if logger.isEnabledFor(logging.DEBUG):
        stream = io.StringIO()
        config.to_stream(stream)
        logger.debug("%s:\n%s", label, stream.getvalue())


def _prepare_render(
    client: BlenderClient | BlenderClients,
    blend_file: str | os.PathLike,
    root: str | os.PathLike,
    config: RenderConfig,
) -> None:
    """Load the blend-file and apply the configuration shared by all render jobs.

    Args:
        client (BlenderClient | BlenderClients): The blender client(s) to configure.
        blend_file (str | os.PathLike): Path to blender file to use.
        root (str | os.PathLike): Location at which to save all outputs.
        config (RenderConfig): Render configuration.
    """
    client.initialize(blend_file, root)
    client.set_resolution(height=config.height, width=config.width, resolution_percentage=config.resolution_percentage)
    client.use_animations(config.use_animations)
    client.load_addons(*(config.addons or []))

    if config.unbind_camera:
        client.unbind_camera()
    if config.use_motion_blur is not None:
        client.use_motion_blur(config.use_motion_blur)
    if config.film_transparent is not None:
        client.set_film_transparent(config.film_transparent)
    if config.camera_offset is not None:
        for frame_number in client.common_animation_range():
            client.set_current_frame(frame_number)
            client.set_camera_keyframe(frame_number)
        for frame_number in client.common_animation_range():
            client.set_current_frame(frame_number)
            client.offset_camera(config.camera_offset)
            client.set_camera_keyframe(frame_number)
    client.move_keyframes(scale=config.keyframe_multiplier)


def _prepare_render_job(
    client: BlenderClient | BlenderClients,
    blend_file: str | os.PathLike,
    root: str | os.PathLike,
    config: RenderConfig,
    *,
    output_blend_file: str | os.PathLike | None = None,
) -> None:
    """Load the blend-file and apply the configuration shared by all render jobs.

    Args:
        client (BlenderClient | BlenderClients): The blender client(s) to configure.
        blend_file (str | os.PathLike): Path to blender file to use.
        root (str | os.PathLike): Location at which to save all outputs.
        config (RenderConfig): Render configuration.
        output_blend_file (str | os.PathLike | None, optional): If set, write the modified blend file to
            this path. Defaults to not saving.
    """
    raw_include_all = config.include_all
    raw_ids = config.include_segmentations or config.include_materials
    config = config.resolved()
    _prepare_render(client, blend_file, root, config)

    engines = client.set_engine(config.engine)
    engines = engines if isinstance(engines, tuple) else (engines,)
    if len(set(engines)) > 1:
        logger.warning("Clients resolved to different render engines: %s.", ", ".join(engines))

    if "EEVEE" in engines:
        if raw_ids:
            raise RuntimeError("EEVEE does not support segmentation or material maps; use Cycles.")
        if raw_include_all:
            logger.warning("EEVEE does not support segmentation or material maps; skipping them.")
            config.include_segmentations = False
            config.include_materials = False

    _log_config(config, "Resolved configuration")
    client.cycles_settings(**asdict(config.cycles), use_cpu=True)
    client.eevee_settings(**asdict(config.eevee))

    if config.include_composites:
        client.include_composites(**asdict(config.composites))
    if config.include_frames:
        client.include_frames(**asdict(config.frames))
    if config.include_depths:
        client.include_depths(**asdict(config.depths))
    if config.include_normals:
        client.include_normals(**asdict(config.normals))
    if config.include_flows:
        client.include_flows(**asdict(config.flows))
    if config.include_segmentations:
        client.include_segmentations(**asdict(config.segmentations))
    if config.include_materials:
        client.include_materials(**asdict(config.materials))
    if config.include_diffuse_pass:
        client.include_diffuse_pass(**asdict(config.diffuse_pass))
    if config.include_specular_pass:
        client.include_specular_pass(**asdict(config.specular_pass))
    if config.include_transmission_pass:
        client.include_transmission_pass(**asdict(config.transmission_pass))
    if config.include_emission_pass:
        client.include_emission_pass(**asdict(config.emission_pass))
    if config.include_points:
        client.include_points(**asdict(config.points))
    if config.include_thermal:
        if config.thermal.mode == "TRANSIENT" and isinstance(client, BlenderClients) and len(client) > 1:
            trajectory = client[0].prepare_transient(asdict(config.thermal))
            for worker in client[1:]:
                worker.prepare_transient(asdict(config.thermal), trajectory=trajectory)
        else:
            client.configure_thermal(asdict(config.thermal))

    if output_blend_file is not None:
        client.save_file(output_blend_file)


def render_job(
    client: BlenderClient | BlenderClients,
    blend_file: str | os.PathLike,
    root: str | os.PathLike,
    config: RenderConfig,
    *,
    frame_start: int | None = None,
    frame_end: int | None = None,
    frame_step: int | None = None,
    output_blend_file: str | os.PathLike | None = None,
    dry_run: bool = False,
    update_fn: UpdateFn | None = None,
) -> None:
    """Render a sequence from a given blender-file.

    Args:
        client (BlenderClient | BlenderClients): The blender client(s) which will be used for rendering.
            These should already be connected to a ``BlenderServer``, and will get automagically passed
            in when using this function with ``BlenderClients.pool`` or similar.
        blend_file (str | os.PathLike): Path to blender file to use.
        root (str | os.PathLike): Location at which to save all outputs.
        config (RenderConfig): Render configuration.
        frame_start (int | None, optional): Frame index to start capture at (inclusive).
            If None, use start of animation range.
        frame_end (int | None, optional): frame number to stop capture at (inclusive).
            If None, use end of animation range.
        frame_step (int | None, optional): Step with which to capture frames.
            If None, use step of animation range.
        output_blend_file (str | os.PathLike | None, optional): If set, write the modified blend file to
            this path. Helpful for troubleshooting. Defaults to not saving.
        dry_run (bool, optional): If enabled, do not render any frames or ground truth annotations.
        update_fn (UpdateFn | None, optional): callback function to track render progress.
            Will first be called with ``total`` kwarg, indicating number of steps to be taken,
            then will be called with ``advance=1`` at every step. Closely mirrors the `rich.Progress
            API <https://rich.readthedocs.io/en/stable/reference/progress.html#rich.progress.Progress.update>`_.
    """
    _prepare_render_job(client, blend_file, root, config, output_blend_file=output_blend_file)

    client.render_animation(
        frame_start=frame_start,
        frame_end=frame_end,
        frame_step=frame_step,
        allow_skips=config.allow_skips,
        dry_run=dry_run,
        update_fn=update_fn,
    )


def frame_job(
    client: BlenderClient,
    blend_file: str | os.PathLike,
    root: str | os.PathLike,
    config: RenderConfig,
    *,
    frame_number: int,
    output_blend_file: str | os.PathLike | None = None,
    dry_run: bool = False,
) -> None:
    """Render a single frame from a given blender-file.

    Args:
        client (BlenderClient): The blender client which will be used for rendering. It should already be
            connected to a ``BlenderServer``.
        blend_file (str | os.PathLike): Path to blender file to use.
        root (str | os.PathLike): Location at which to save all outputs.
        config (RenderConfig): Render configuration.
        frame_number (int): Index of the frame to render.
        output_blend_file (str | os.PathLike | None, optional): If set, write the modified blend file to
            this path. Helpful for troubleshooting. Defaults to not saving.
        dry_run (bool, optional): If enabled, do not render the frame or ground truth annotations.
    """
    _prepare_render_job(client, blend_file, root, config, output_blend_file=output_blend_file)

    client.render_frame(frame_number, allow_skips=config.allow_skips, dry_run=dry_run)


def playblast_job(
    client: BlenderClient,
    blend_file: str | os.PathLike,
    root: str | os.PathLike,
    config: RenderConfig,
    *,
    frame_start: int | None = None,
    frame_end: int | None = None,
    frame_step: int | None = None,
    video: bool = True,
    output_blend_file: str | os.PathLike | None = None,
    dry_run: bool = False,
    update_fn: UpdateFn | None = None,
) -> None:
    """Render a fast preview (playblast) of a sequence from a given blender-file.

    Unlike :func:`render_job`, this uses Blender's viewport/OpenGL renderer and produces no
    ground truth annotations. Only the color preview is written, either as a video file or a
    PNG frame sequence (see :meth:`render_playblast <visionsim.simulate.service.BlenderService.exposed_render_playblast>`).

    Args:
        client (BlenderClient): The blender client which will be used for rendering. It should already
            be connected to a ``BlenderServer``, and must not be running in background mode.
        blend_file (str | os.PathLike): Path to blender file to use.
        root (str | os.PathLike): Location at which to save all outputs.
        config (RenderConfig): Render configuration.
        frame_start (int | None, optional): Frame index to start capture at (inclusive).
            If None, use start of animation range.
        frame_end (int | None, optional): frame number to stop capture at (inclusive).
            If None, use end of animation range.
        frame_step (int | None, optional): Step with which to capture frames.
            If None, use step of animation range.
        video (bool, optional): If true, encode the preview as a single video file, otherwise
            save a PNG frame sequence along with a metadata database. Defaults to True.
        output_blend_file (str | os.PathLike | None, optional): If set, write the modified blend file to
            this path. Helpful for troubleshooting. Defaults to not saving.
        dry_run (bool, optional): If enabled, do not render any frames.
        update_fn (UpdateFn | None, optional): callback function to track render progress.
            Will first be called with ``total`` kwarg, indicating number of steps to be taken,
            then will be called with ``advance=1`` at every step. Closely mirrors the `rich.Progress
            API <https://rich.readthedocs.io/en/stable/reference/progress.html#rich.progress.Progress.update>`_.
    """
    _log_config(config, "Playblast configuration")
    _prepare_render(client, blend_file, root, config)

    if output_blend_file is not None:
        client.save_file(output_blend_file)

    client.render_playblast(
        frame_start=frame_start,
        frame_end=frame_end,
        frame_step=frame_step,
        video=video,
        allow_skips=config.allow_skips,
        dry_run=dry_run,
        update_fn=update_fn,
    )

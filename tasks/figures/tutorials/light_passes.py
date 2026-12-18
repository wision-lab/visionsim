"""Light passes figures: ``docs/source/tutorials/light-passes.rst``."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from visionsim.dataset import Dataset

from .._page import Node, _command_recipe, cached, encode_webp, page_task, static

FRAME = 31
FRAME_NAME = f"{FRAME:03d}"
SERVICE = f"{Path(__file__).resolve().parents[1] / 'light_passes_service.py'}:LightPassService"
ENVIRONMENT_SERVICE = f"{Path(__file__).resolve().parents[1] / 'light_passes_service.py'}:EnvironmentPassService"
STILLS = "blender/light-passes"
CYCLES_PASSES = (
    "diffuse/direct",
    "diffuse/indirect",
    "diffuse/color",
    "specular/direct",
    "specular/indirect",
    "specular/color",
    "transmission/direct",
    "transmission/indirect",
    "transmission/color",
    "emission",
)
EEVEE_PASSES = (
    "diffuse/light",
    "diffuse/color",
    "specular/light",
    "specular/color",
    "emission",
)
RENDERS = (
    ("light-passes", CYCLES_PASSES, ""),
    ("light-passes-eevee", EEVEE_PASSES, "eevee-"),
)
ENVIRONMENT_RENDERS = (
    ("light-passes-environment", "environment", ""),
    ("light-passes-environment-eevee", "environment", "eevee-"),
)


def _pass_name(prefix: str, name: str) -> str:
    return f"{prefix}{name.replace('/', '-')}"


def _render(executable: str | None, force: bool = False) -> None:
    """Render the kitchen passes and an environment pass from the same kitchen.

    Args:
        executable: Blender executable to use, or None for the one on PATH.
        force: Ignored; rendering overwrites the frame outputs.
    """
    from visionsim.simulate.blender import BlenderClient
    from visionsim.simulate.config import CyclesConfig, EeveeConfig, RenderConfig
    from visionsim.simulate.job import frame_job

    base = RenderConfig(
        allow_skips=False,
        include_diffuse_pass=True,
        include_specular_pass=True,
        include_emission_pass=True,
    )
    configs = (
        replace(base, include_transmission_pass=True),
        replace(base, engine="EEVEE", eevee=EeveeConfig(use_raytracing=True)),
    )
    with BlenderClient.spawn(service=SERVICE, executable=executable, log=cached("logs")) as client:
        for (output, _, _), config in zip(RENDERS, configs, strict=True):
            frame_job(client, cached("country-kitchen.blend"), cached(output), config, frame_number=FRAME)

    environment_configs = (
        RenderConfig(
            allow_skips=False,
            include_frames=False,
            include_environment_pass=True,
            cycles=CyclesConfig(max_samples=64, use_denoising=False),
        ),
        RenderConfig(allow_skips=False, include_frames=False, include_environment_pass=True, engine="EEVEE"),
    )
    with BlenderClient.spawn(service=ENVIRONMENT_SERVICE, executable=executable, log=cached("logs")) as client:
        for (output, _, _), config in zip(ENVIRONMENT_RENDERS, environment_configs, strict=True):
            frame_job(client, cached("country-kitchen.blend"), cached(output), config, frame_number=FRAME)


def _save_pass(output: str, name: str, prefix: str) -> None:
    data = Dataset.load_data(
        cached(output, *name.split("/"), "0000", f"{FRAME_NAME}.exr"),
        auto_collapse=False,
    )
    assert isinstance(data, np.ndarray)
    if data.shape[-1] == 1:
        data = np.repeat(data, 3, axis=-1)
    np.save(cached("light-passes-named") / f"{_pass_name(prefix, name)}.npy", data)


def _stills(executable: str | None, force: bool = False) -> None:
    """Write the page's stills: the combined frames and each tonemapped pass.

    Args:
        executable: Ignored; this step needs no Blender.
        force: Ignored; the copies and the tonemap overwrite unconditionally.
    """
    # tonemap-frames flattens output to <output-dir>/<stem>.<ext>, so every pass gets
    # its own stem. Numpy carries the three-channel data so equal-channel passes do
    # not collapse before tonemapping.
    cached("light-passes-named").mkdir(parents=True, exist_ok=True)
    for output, passes, prefix in RENDERS:
        for name in passes:
            _save_pass(output, name, prefix)
    for output, name, prefix in ENVIRONMENT_RENDERS:
        _save_pass(output, name, prefix)

    _command_recipe(
        "light-passes-stills",
        # The output directory is absolute because `cache/` may be a symlink into
        # another checkout (see the development page), and `../docs/...` would then
        # write the stills into that checkout instead of this one.
        "visionsim transforms.tonemap-frames --input-dir light-passes-named"
        f" --output-dir {static(STILLS)} --pattern '*.npy' --ext .webp",
    )(executable, force)

    # The combined frames are already sRGB PNGs.
    encode_webp(
        cached("light-passes", "frames", "0000", f"{FRAME_NAME}.png"),
        static(f"{STILLS}/combined.webp"),
    )
    encode_webp(
        cached("light-passes-eevee", "frames", "0000", f"{FRAME_NAME}.png"),
        static(f"{STILLS}/combined-eevee.webp"),
    )


NODES = (
    Node(
        name="light-passes-render",
        files=tuple(
            path
            for output, passes, _ in RENDERS
            for path in (
                cached(output, "frames", "0000", f"{FRAME_NAME}.png"),
                *(cached(output, *name.split("/"), "0000", f"{FRAME_NAME}.exr") for name in passes),
            )
        )
        + tuple(cached(output, name, "0000", f"{FRAME_NAME}.exr") for output, name, _ in ENVIRONMENT_RENDERS),
        recipe=_render,
    ),
    Node(
        name="light-passes-stills",
        files=(
            static(f"{STILLS}/combined.webp"),
            static(f"{STILLS}/combined-eevee.webp"),
            *(static(f"{STILLS}/{_pass_name(prefix, name)}.webp") for _, passes, prefix in RENDERS for name in passes),
            *(static(f"{STILLS}/{_pass_name(prefix, name)}.webp") for _, name, prefix in ENVIRONMENT_RENDERS),
        ),
        is_figure=True,
        requires=("light-passes-render",),
        recipe=_stills,
    ),
)

build = page_task(NODES, "light_passes", "Regenerate the light pass example figures.")

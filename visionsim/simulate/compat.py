from __future__ import annotations

import os
from pathlib import Path

import bpy

from visionsim.types import RENDER_ENGINES

_ENGINE_FAMILIES: dict[str, RENDER_ENGINES] = {
    "CYCLES": "CYCLES",
    "BLENDER_EEVEE": "EEVEE",
    "BLENDER_EEVEE_NEXT": "EEVEE",
}
_PASS_SOCKETS = {
    "Diffuse Direct": "DiffDir",
    "Diffuse Indirect": "DiffInd",
    "Diffuse Color": "DiffCol",
    "Glossy Direct": "GlossDir",
    "Glossy Indirect": "GlossInd",
    "Glossy Color": "GlossCol",
    "Transmission Direct": "TransDir",
    "Transmission Indirect": "TransInd",
    "Transmission Color": "TransCol",
    "Emission": "Emit",
    "Environment": "Env",
    "Object Index": "IndexOB",
    "Material Index": "IndexMA",
}
_LEGACY_PASS_SOCKETS = {legacy: name for name, legacy in _PASS_SOCKETS.items()}


def pass_socket(name: str) -> str:
    """Resolve a render-pass socket name for the running Blender version.

    Args:
        name (str): Render-layer socket name, either pre-5.0 or 5.0+.

    Returns:
        str: Socket name for the running Blender version.
    """
    name = _LEGACY_PASS_SOCKETS.get(name, name)
    return name if bpy.app.version >= (5, 0, 0) else _PASS_SOCKETS.get(name, name)


def _eevee_identifier() -> str:
    if bpy.app.version >= (5, 0, 0):
        return "BLENDER_EEVEE"
    if bpy.app.version >= (4, 2, 0):
        return "BLENDER_EEVEE_NEXT"
    raise RuntimeError(f"EEVEE Next requires Blender >= 4.2, found {'.'.join(map(str, bpy.app.version))}.")


def resolve_engine(engine: RENDER_ENGINES | None, current: str) -> tuple[RENDER_ENGINES | None, str]:
    """Resolve a requested engine to a Blender engine family and identifier.

    Args:
        engine (RENDER_ENGINES | None): Requested engine. None inherits ``current``.
        current (str): Current Blender engine identifier.

    Raises:
        RuntimeError: raised when EEVEE Next is requested on Blender < 4.2.
        ValueError: raised for an unknown requested engine.

    Returns:
        tuple[RENDER_ENGINES | None, str]: Engine family and Blender identifier. The family
            is None when an inherited engine is unknown.
    """
    if engine is None:
        family = _ENGINE_FAMILIES.get(current.upper())
        resolved = _eevee_identifier() if family == "EEVEE" else current
    elif engine == "CYCLES":
        resolved, family = "CYCLES", "CYCLES"
    elif engine == "EEVEE":
        resolved, family = _eevee_identifier(), "EEVEE"
    else:
        raise ValueError(f"Unknown render engine: {engine}.")

    return family, resolved


def file_output_node(
    tree: bpy.types.CompositorNodeTree,
    directory: str | os.PathLike,
    slot_names: tuple[str | tuple[str, str]] = ("####",),
    label: str = "File Output",
    media_type: str = "IMAGE",
    preview: bool = False,
    color_mode: str = "RGB",
) -> tuple[
    bpy.types.CompositorNodeOutputFile,
    list[bpy.types.NodeSocket],
    list[bpy.types.NodeOutputFileSlotFile | bpy.types.NodeCompositorFileOutputItem],
]:
    # See: https://developer.blender.org/docs/release_notes/5.0/python_api/#nodes
    slot_info = [slot if isinstance(slot, tuple) else (slot, "RGBA") for slot in slot_names]
    node = tree.nodes.new(type="CompositorNodeOutputFile")
    node.label = label

    if bpy.app.version >= (5, 0, 0):
        node.directory = str(directory)
        node.format.media_type = media_type
        node.file_output_items.clear()
        node.file_name = ""

        slots = [node.file_output_items.new(socket_type, slot) for slot, socket_type in slot_info]
    else:
        node.base_path = str(directory)
        node.file_slots.clear()

        slots = [node.file_slots.new(slot) for slot, _ in slot_info]

    # Apply presets if the this output node is a preview node
    if preview:
        node.format.file_format = "PNG"
        node.format.compression = 90
        node.format.color_depth = "8"
        node.format.color_mode = color_mode

        for slot in slots:
            slot.name = str(Path(slot.name).with_suffix(".png"))

        # Important! Set the view settings to raw otherwise result is tonemapped
        if bpy.app.version >= (3, 2, 0):
            node.format.color_management = "OVERRIDE"
        node.format.view_settings.view_transform = "Raw"
        node.format.view_settings.look = "None"
        node.format.view_settings.gamma = 0
        node.format.view_settings.exposure = 1
        node.format.view_settings.use_curve_mapping = False

        if bpy.app.version >= (4, 3, 0):
            node.format.view_settings.use_white_balance = False

    # Trim out empty 'extra' slot
    return node, node.inputs[: len(slot_info)], slots

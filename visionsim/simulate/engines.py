from __future__ import annotations

from visionsim.types import RENDER_ENGINES

_ENGINE_FAMILIES: dict[str, RENDER_ENGINES] = {
    "CYCLES": "CYCLES",
    "BLENDER_EEVEE": "EEVEE",
    "BLENDER_EEVEE_NEXT": "EEVEE",
}
_SOFTWARE_RENDERERS = ("llvmpipe", "softpipe", "swrast", "software")


def is_software_renderer(renderer: str) -> bool:
    """Return whether a Blender GPU renderer string is a software rasterizer.

    Args:
        renderer (str): Value from ``gpu.platform.renderer_get()``.

    Returns:
        bool: True for llvmpipe and similar software renderers.
    """
    renderer = renderer.lower()
    return any(name in renderer for name in _SOFTWARE_RENDERERS)


def _eevee_identifier(version: tuple[int, ...]) -> str:
    if version >= (5, 0, 0):
        return "BLENDER_EEVEE"
    if version >= (4, 2, 0):
        return "BLENDER_EEVEE_NEXT"
    raise RuntimeError(f"EEVEE Next requires Blender >= 4.2, found {'.'.join(map(str, version[:3]))}.")


def resolve_engine(
    engine: RENDER_ENGINES | None, current: str, version: tuple[int, ...]
) -> tuple[str, RENDER_ENGINES | None]:
    """Resolve a requested engine to a Blender identifier and engine family.

    Args:
        engine (RENDER_ENGINES | None): Requested engine. None inherits ``current``.
        current (str): Current Blender engine identifier.
        version (tuple[int, ...]): Blender version tuple.

    Raises:
        RuntimeError: raised when EEVEE Next is requested on Blender < 4.2.
        ValueError: raised for an unknown requested engine.

    Returns:
        tuple[str, RENDER_ENGINES | None]: Blender identifier and family. The family is
            None when an inherited engine is unknown.
    """
    if engine is None:
        family = _ENGINE_FAMILIES.get(current.upper())
        resolved = _eevee_identifier(version) if family == "EEVEE" else current
    elif engine == "CYCLES":
        resolved, family = "CYCLES", "CYCLES"
    elif engine == "EEVEE":
        resolved, family = _eevee_identifier(version), "EEVEE"
    else:
        raise ValueError(f"Unknown render engine: {engine}.")

    return resolved, family

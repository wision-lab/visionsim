from __future__ import annotations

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

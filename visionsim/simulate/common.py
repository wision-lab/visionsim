from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable

# Nice to haves, but not always required
try:
    from rich.logging import RichHandler

    handlers: Iterable[logging.Handler] | None = [RichHandler(level="NOTSET")]
except ImportError:
    handlers = None

# Enable server-side logging
logging.basicConfig(level=logging.WARNING, format="%(message)s", datefmt="[%X]", handlers=handlers)
server_log: logging.Logger = logging.getLogger(__name__)
server_log.setLevel(logging.INFO)

EXPOSED_PREFIX: str = "exposed_"
ITEMS_PER_SUBFOLDER: int = 1000
INDEX_PADDING: int = np.ceil(np.log10(ITEMS_PER_SUBFOLDER)).astype(int)


# Taken from blender/scripts/addons_core/node_wrangler/operators/save_viewer_image.py
FORMATS: dict[str, str] = {
    "BMP": ".bmp",
    "IRIS": ".rgb",
    "PNG": ".png",
    "JPEG": ".jpeg",
    "JPEG2000": ".jp2",
    "TARGA": ".tga",
    "CINEON": ".cin",
    "DPX": ".dpx",
    "OPEN_EXR": ".exr",
    "HDR": ".hdr",
    "TIFF": ".tif",
    "WEBP": ".webp",
}
COLOR_MODE_CHANNELS = {"BW": 1, "RGB": 3, "RGBA": 4}

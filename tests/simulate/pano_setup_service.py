from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from visionsim.simulate.blender import BlenderService

SERVICE_PATH = f"{Path(__file__).resolve()}:PanoSetupService"


class PanoSetupService(BlenderService):
    """Test-only hooks for generating panorama fixtures.

    ``BlenderService`` has no production setters for camera type or render engine;
    these configure the fixture before it is saved.
    """

    def exposed_set_panorama(self, panorama_type: str, settings: dict[str, Any]) -> None:
        camera = self.camera.data
        camera.type = "PANO"
        target = camera if hasattr(camera, "panorama_type") else camera.cycles
        target.panorama_type = panorama_type
        for key, value in settings.items():
            target = camera if hasattr(camera, key) else camera.cycles
            setattr(target, key, value)

    def exposed_set_engine(self, engine: str) -> None:
        """Set the render engine for fixtures that exercise engine-specific behavior."""
        self.scene.render.engine = engine

    def exposed_animate_lens(self, values: list[float], frames: list[int]) -> None:
        """Keyframe the lens to test that focal-length animation remains allowed."""
        camera = self.camera.data
        for frame, value in zip(frames, values):
            camera.lens = value
            camera.keyframe_insert(data_path="lens", frame=frame)

    def exposed_set_camera_type(self, camera_type: str) -> None:
        """Change the camera type after initialization to test constancy checks."""
        self.camera.data.type = camera_type

    def exposed_rotate_camera(self, degrees: float) -> None:
        """Clear camera animation and pitch it off-axis for engine-projection comparisons."""
        camera = self.camera
        camera.animation_data_clear()
        camera.rotation_euler.x += math.radians(degrees)

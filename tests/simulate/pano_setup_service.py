from __future__ import annotations

from typing import Any

from visionsim.simulate.blender import BlenderService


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

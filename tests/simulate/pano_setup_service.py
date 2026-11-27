from __future__ import annotations

from typing import Any

from visionsim.simulate.blender import BlenderService


class PanoSetupService(BlenderService):
    """Test service that configures a panorama camera without a production setter."""

    def exposed_set_panorama(self, panorama_type: str, settings: dict[str, Any]) -> None:
        camera = self.camera.data
        camera.type = "PANO"
        target = camera if hasattr(camera, "panorama_type") else camera.cycles
        target.panorama_type = panorama_type
        for key, value in settings.items():
            target = camera if hasattr(camera, key) else camera.cycles
            setattr(target, key, value)

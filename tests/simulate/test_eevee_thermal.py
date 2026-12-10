import sys
from pathlib import Path

import numpy as np
import pytest

from visionsim.dataset import Dataset
from visionsim.simulate.blender import BlenderClient

SCENE = Path(__file__).parent.parent / "test_files" / "scenes" / "cube.blend"


def test_eevee_thermal_restores_engine(tmp_path, executable):
    if sys.platform == "win32":
        pytest.skip("Headless EEVEE rendering is not supported on Windows")

    with BlenderClient.spawn(executable=executable, timeout=30, log=tmp_path / "logs") as client:
        client.initialize(SCENE, tmp_path)
        try:
            assert client.set_engine("EEVEE") == "EEVEE"
        except RuntimeError as exc:
            pytest.skip(str(exc))

        client.set_resolution(32, 32)
        client.set_current_frame(1)
        client.prepare_thermal(device="cpu", bake_samples=4, irradiance_texture_size=32)
        assert client.set_engine(None) == "EEVEE"

        client.include_thermal(radiance=True, preview=True)
        client.render_current_frame()

    for subdir in ("temperature", "thermal_radiance"):
        files = list((tmp_path / subdir).rglob("*.exr"))
        assert files, f"{subdir} output is missing"
        for path in files:
            data = Dataset.load_data(path)
            assert data.shape == (32, 32, 1)
            assert np.isfinite(data).all()

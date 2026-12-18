from pathlib import Path

import numpy as np

from tests.simulate.lightpass_setup_service import SERVICE_PATH
from visionsim.dataset import Dataset
from visionsim.simulate.blender import BlenderClient

SCENE = Path(__file__).parent.parent / "test_files" / "scenes" / "cube.blend"


def test_light_passes_carry_light(tmp_path, executable):
    with BlenderClient.spawn(executable=executable, service=SERVICE_PATH, timeout=30, log=tmp_path / "logs") as client:
        client.initialize(SCENE.resolve(), tmp_path.resolve())
        client.set_resolution(32, 32)
        client.set_current_frame(10)
        client.cycles_settings(
            device_type="cpu", use_cpu=True, max_samples=8, adaptive_threshold=0.0, use_denoising=False
        )
        client.add_glass_probe()
        client.include_emission_pass()
        client.include_environment_pass()
        client.include_transmission_pass(denoise=False)
        client.render_current_frame()

    for subdir in ("emission", "environment", "transmission/direct", "transmission/indirect", "transmission/color"):
        files = list((tmp_path / subdir).rglob("*.exr"))
        assert files, f"{subdir} output is missing"
        assert any(np.any(Dataset.load_data(path) != 0) for path in files), f"{subdir} is all black"

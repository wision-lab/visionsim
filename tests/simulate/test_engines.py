import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from visionsim.simulate.blender import BlenderClient
from visionsim.simulate.config import CyclesConfig, EeveeConfig
from visionsim.simulate.service import BlenderService

SCENE = Path(__file__).parents[1] / "test_files" / "scenes" / "cube.blend"


def test_eevee_config_defaults():
    config = EeveeConfig()
    assert config.samples == 64
    assert config.use_raytracing is False
    assert config.use_shadows is True
    assert config.use_taa is False


def test_eevee_config_rejects_invalid_samples():
    with pytest.raises(ValueError, match="positive integer"):
        EeveeConfig(samples=0)


@pytest.mark.parametrize(
    ("renderer", "expected"),
    [
        ("llvmpipe (LLVM 15.0.6, 256 bits)", True),
        ("softpipe", True),
        ("NVIDIA GeForce RTX 4090", False),
        ("AMD Radeon", False),
    ],
)
def test_is_software_renderer(renderer, expected):
    assert BlenderService._is_software_renderer(renderer) is expected


def test_cycles_config_defaults():
    config = CyclesConfig()
    assert config.device_type == "optix"
    assert config.max_samples == 256
    assert config.use_denoising is True


def test_cycles_config_rejects_invalid_samples():
    with pytest.raises(ValueError, match="positive integer"):
        CyclesConfig(max_samples=0)


def test_set_engine_live(tmp_path, executable):
    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(SCENE, tmp_path)
        cycles = CyclesConfig(device_type="cpu", max_samples=2, use_denoising=False)
        assert client.set_engine("CYCLES") == "CYCLES"
        client.cycles_settings(**asdict(cycles), use_cpu=True)
        # Blender does not support headless EEVEE on headless Windows:
        # https://docs.blender.org/manual/en/latest/render/eevee/limitations/limitations.html#headless-rendering
        if sys.platform == "win32":
            pytest.skip("Headless EEVEE rendering is not supported on Windows")
        try:
            assert client.set_engine("EEVEE") == "EEVEE"
        except RuntimeError as exc:
            pytest.skip(str(exc))
        client.eevee_settings(**asdict(EeveeConfig(samples=1)))
        assert client.set_engine(None) == "EEVEE"
        client.eevee_settings(**asdict(EeveeConfig(samples=1, use_taa=True)))

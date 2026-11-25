from dataclasses import asdict
from pathlib import Path

import pytest

from visionsim.simulate.blender import BlenderClient
from visionsim.simulate.config import CyclesConfig, EeveeConfig
from visionsim.simulate.engines import is_software_renderer, resolve_engine

SCENE = Path(__file__).parents[1] / "test_files" / "scenes" / "cube.blend"


@pytest.mark.parametrize(
    ("engine", "version", "expected"),
    [
        ("CYCLES", (5, 2, 0), ("CYCLES", "CYCLES")),
        ("EEVEE", (4, 2, 0), ("BLENDER_EEVEE_NEXT", "EEVEE")),
        ("EEVEE", (4, 5, 0), ("BLENDER_EEVEE_NEXT", "EEVEE")),
        ("EEVEE", (5, 0, 0), ("BLENDER_EEVEE", "EEVEE")),
        ("EEVEE", (5, 2, 0), ("BLENDER_EEVEE", "EEVEE")),
    ],
)
def test_resolve_engine(engine, version, expected):
    assert resolve_engine(engine, "CYCLES", version) == expected


@pytest.mark.parametrize(
    ("current", "version", "expected"),
    [
        ("CYCLES", (5, 2, 0), ("CYCLES", "CYCLES")),
        ("BLENDER_EEVEE", (5, 2, 0), ("BLENDER_EEVEE", "EEVEE")),
        ("BLENDER_EEVEE_NEXT", (4, 5, 0), ("BLENDER_EEVEE_NEXT", "EEVEE")),
        ("BLENDER_EEVEE_NEXT", (5, 2, 0), ("BLENDER_EEVEE", "EEVEE")),
        ("BLENDER_WORKBENCH", (5, 2, 0), ("BLENDER_WORKBENCH", None)),
    ],
)
def test_resolve_engine_inherits_blend(current, version, expected):
    assert resolve_engine(None, current, version) == expected


def test_resolve_engine_rejects_legacy_eevee():
    with pytest.raises(RuntimeError, match="Blender >= 4.2"):
        resolve_engine("EEVEE", "CYCLES", (3, 6, 0))
    with pytest.raises(RuntimeError, match="Blender >= 4.2"):
        resolve_engine(None, "BLENDER_EEVEE", (3, 6, 0))


def test_eevee_config_defaults():
    config = EeveeConfig()
    assert config.samples == 64
    assert config.use_raytracing is False
    assert config.use_shadows is True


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
    assert is_software_renderer(renderer) is expected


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
        try:
            assert client.set_engine("EEVEE") == "EEVEE"
        except RuntimeError as exc:
            pytest.skip(str(exc))
        client.eevee_settings(**asdict(EeveeConfig(samples=1)))
        assert client.set_engine(None) == "EEVEE"

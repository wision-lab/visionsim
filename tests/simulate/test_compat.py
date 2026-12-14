import importlib
import sys
import types

import pytest


@pytest.fixture
def load_compat(monkeypatch):
    def load(version):
        bpy = types.ModuleType("bpy")
        bpy.app = types.SimpleNamespace(version=version)
        monkeypatch.setitem(sys.modules, "bpy", bpy)
        monkeypatch.delitem(sys.modules, "visionsim.simulate.compat", raising=False)
        return importlib.import_module("visionsim.simulate.compat")

    yield load
    monkeypatch.delitem(sys.modules, "visionsim.simulate.compat", raising=False)


@pytest.mark.parametrize(
    ("version", "name", "expected"),
    [
        ((4, 5, 0), "Diffuse Direct", "DiffDir"),
        ((4, 5, 0), "DiffDir", "DiffDir"),
        ((4, 5, 0), "Object Index", "IndexOB"),
        ((5, 0, 0), "DiffDir", "Diffuse Direct"),
        ((5, 2, 0), "Diffuse Direct", "Diffuse Direct"),
        ((5, 2, 0), "Diffuse Color", "Diffuse Color"),
        ((5, 2, 0), "Glossy Direct", "Glossy Direct"),
        ((4, 5, 0), "Transmission Direct", "TransDir"),
        ((4, 5, 0), "TransDir", "TransDir"),
        ((5, 2, 0), "Transmission Direct", "Transmission Direct"),
        ((5, 2, 0), "Transmission Color", "Transmission Color"),
        ((4, 5, 0), "Emission", "Emit"),
        ((4, 5, 0), "Emit", "Emit"),
        ((5, 2, 0), "Emission", "Emission"),
        ((5, 2, 0), "Material Index", "Material Index"),
        ((5, 2, 0), "Position", "Position"),
    ],
)
def test_pass_socket(load_compat, version, name, expected):
    assert load_compat(version).pass_socket(name) == expected


@pytest.mark.parametrize(
    ("version", "engine", "expected"),
    [
        ((5, 2, 0), "CYCLES", ("CYCLES", "CYCLES")),
        ((4, 2, 0), "EEVEE", ("EEVEE", "BLENDER_EEVEE_NEXT")),
        ((4, 5, 0), "EEVEE", ("EEVEE", "BLENDER_EEVEE_NEXT")),
        ((5, 0, 0), "EEVEE", ("EEVEE", "BLENDER_EEVEE")),
        ((5, 2, 0), "EEVEE", ("EEVEE", "BLENDER_EEVEE")),
    ],
)
def test_resolve_engine(load_compat, version, engine, expected):
    assert load_compat(version).resolve_engine(engine, "CYCLES") == expected


@pytest.mark.parametrize(
    ("version", "current", "expected"),
    [
        ((5, 2, 0), "CYCLES", ("CYCLES", "CYCLES")),
        ((5, 2, 0), "BLENDER_EEVEE", ("EEVEE", "BLENDER_EEVEE")),
        ((4, 5, 0), "BLENDER_EEVEE_NEXT", ("EEVEE", "BLENDER_EEVEE_NEXT")),
        ((5, 2, 0), "BLENDER_EEVEE_NEXT", ("EEVEE", "BLENDER_EEVEE")),
        ((5, 2, 0), "BLENDER_WORKBENCH", (None, "BLENDER_WORKBENCH")),
    ],
)
def test_resolve_engine_inherits_blend(load_compat, version, current, expected):
    assert load_compat(version).resolve_engine(None, current) == expected


@pytest.mark.parametrize("version", [(3, 6, 0)])
def test_resolve_engine_rejects_legacy_eevee(load_compat, version):
    compat = load_compat(version)
    with pytest.raises(RuntimeError, match="Blender >= 4.2"):
        compat.resolve_engine("EEVEE", "CYCLES")
    with pytest.raises(RuntimeError, match="Blender >= 4.2"):
        compat.resolve_engine(None, "BLENDER_EEVEE")

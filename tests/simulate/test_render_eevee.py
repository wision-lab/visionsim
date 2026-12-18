import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from visionsim.dataset import Dataset
from visionsim.simulate.blender import BlenderClient
from visionsim.simulate.config import RenderConfig
from visionsim.simulate.job import _prepare_render_job

SCENE = Path(__file__).parent.parent / "test_files" / "scenes" / "cube.blend"


@pytest.mark.parametrize(
    "gt_type",
    [
        "frames",
        "depths",
        "normals",
        "flows",
        "diffuse/light",
        "diffuse/color",
        "specular/light",
        "specular/color",
        "emission",
        "environment",
        "points",
        "previews/depths",
        "previews/normals",
        "previews/flows/forward",
        "previews/points",
    ],
)
def test_eevee_layout(eevee_dataset, gt_type):
    subdir = eevee_dataset / gt_type
    assert subdir.exists()
    assert (subdir / "transforms.db").exists()

    suffix = "*.png" if gt_type == "frames" or "previews" in gt_type else "*.exr"
    assert len(list(subdir.glob(f"**/{suffix}"))) == 5


@pytest.mark.parametrize(
    ("subdir", "shape", "auto_collapse"),
    [
        ("depths", (50, 50, 1), True),
        ("normals", (50, 50, 3), False),
        ("flows", (50, 50, 4), False),
        ("diffuse/light", (50, 50, 3), False),
        ("specular/light", (50, 50, 3), False),
        ("emission", (50, 50, 3), False),
        ("environment", (50, 50, 3), False),
        ("points", (50, 50, 3), False),
    ],
)
def test_eevee_exr_shapes(eevee_dataset, subdir, shape, auto_collapse):
    for file in (eevee_dataset / subdir).glob("**/*.exr"):
        assert Dataset.load_data(file, auto_collapse=auto_collapse).shape == shape


def test_eevee_emission_pass_carries_light(eevee_dataset):
    files = list((eevee_dataset / "emission").rglob("*.exr"))
    assert files, "emission output is missing"
    assert any(np.any(Dataset.load_data(path) != 0) for path in files), "emission is all black"


def test_eevee_environment_pass_carries_light(eevee_dataset):
    files = list((eevee_dataset / "environment").rglob("*.exr"))
    assert files, "environment output is missing"
    assert any(np.any(Dataset.load_data(path) != 0) for path in files), "environment is all black"


def test_eevee_explicit_ids_raise_on_client(tmp_path, executable):
    if sys.platform == "win32":
        pytest.skip("Headless EEVEE rendering is not supported on Windows")

    with BlenderClient.spawn(executable=executable, timeout=30) as client:
        client.initialize(SCENE.resolve(), tmp_path)
        try:
            client.set_engine("EEVEE")
        except RuntimeError as exc:
            pytest.skip(str(exc))

        with pytest.raises(RuntimeError, match="EEVEE does not support"):
            client.include_segmentations()


def test_eevee_explicit_ids_raise(tmp_path):
    client = MagicMock()
    client.set_engine.return_value = "EEVEE"
    config = RenderConfig(engine="EEVEE", include_segmentations=True)

    with pytest.raises(RuntimeError, match="EEVEE does not support"):
        _prepare_render_job(client, Path("scene.blend"), tmp_path, config)


def test_eevee_include_all_skips_unsupported_passes(tmp_path):
    client = MagicMock()
    client.set_engine.return_value = "EEVEE"
    config = RenderConfig(engine="EEVEE", include_all=True)

    _prepare_render_job(client, Path("scene.blend"), tmp_path, config)

    client.include_segmentations.assert_not_called()
    client.include_materials.assert_not_called()
    client.include_transmission_pass.assert_not_called()


@pytest.mark.parametrize("include_all", [False, True])
def test_eevee_explicit_transmission_raises(tmp_path, include_all):
    client = MagicMock()
    client.set_engine.return_value = "EEVEE"
    config = RenderConfig(engine="EEVEE", include_all=include_all, include_transmission_pass=True)

    with pytest.raises(RuntimeError, match="EEVEE does not support"):
        _prepare_render_job(client, Path("scene.blend"), tmp_path, config)


def test_eevee_explicit_ids_with_include_all_raise(tmp_path):
    client = MagicMock()
    client.set_engine.return_value = "EEVEE"
    config = RenderConfig(engine="EEVEE", include_all=True, include_segmentations=True)

    with pytest.raises(RuntimeError, match="EEVEE does not support"):
        _prepare_render_job(client, Path("scene.blend"), tmp_path, config)


def test_engine_selected_before_settings(tmp_path):
    client = MagicMock()
    client.set_engine.return_value = "EEVEE"
    config = RenderConfig(engine="EEVEE", include_frames=True)

    _prepare_render_job(client, Path("scene.blend"), tmp_path, config)

    names = [call[0] for call in client.method_calls]
    assert names.index("set_engine") < names.index("cycles_settings")
    assert names.index("set_engine") < names.index("eevee_settings")
    assert names.index("set_engine") < names.index("include_frames")

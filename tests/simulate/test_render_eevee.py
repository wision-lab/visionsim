from pathlib import Path
from unittest.mock import MagicMock

import pytest

from visionsim.dataset import Dataset
from visionsim.simulate.config import RenderConfig
from visionsim.simulate.job import _prepare_render_job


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
        ("points", (50, 50, 3), False),
    ],
)
def test_eevee_exr_shapes(eevee_dataset, subdir, shape, auto_collapse):
    for file in (eevee_dataset / subdir).glob("**/*.exr"):
        assert Dataset.load_data(file, auto_collapse=auto_collapse).shape == shape


def test_eevee_has_no_id_outputs(eevee_dataset):
    assert not (eevee_dataset / "segmentations").exists()
    assert not (eevee_dataset / "materials").exists()


def test_eevee_explicit_ids_raise(tmp_path):
    client = MagicMock()
    client.set_engine.return_value = "EEVEE"
    config = RenderConfig(engine="EEVEE", include_segmentations=True)

    with pytest.raises(RuntimeError, match="EEVEE does not support"):
        _prepare_render_job(client, Path("scene.blend"), tmp_path, config)


def test_eevee_include_all_skips_ids(tmp_path):
    client = MagicMock()
    client.set_engine.return_value = "EEVEE"
    config = RenderConfig(engine="EEVEE", include_all=True)

    _prepare_render_job(client, Path("scene.blend"), tmp_path, config)

    client.include_segmentations.assert_not_called()
    client.include_materials.assert_not_called()

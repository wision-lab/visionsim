import logging
import sqlite3

from peewee import SqliteDatabase

from visionsim.simulate import schema


def _columns(path) -> set[str]:
    with sqlite3.connect(path) as conn:
        return {row[1] for row in conn.execute(f"PRAGMA table_info({schema._Camera._meta.table_name})")}


def test_migrate_adds_missing_camera_columns(tmp_path, caplog):
    path = tmp_path / "transforms.db"
    db = SqliteDatabase(str(path), pragmas=schema._DEFAULT_PRAGMAS)
    with db.connection_context(), db.bind_ctx(schema._MODELS):
        db.create_tables(schema._MODELS, safe=True)

    added = {"camera_model", "k1", "k2", "k3", "k4", "provenance"}
    assert added <= _columns(path)

    with sqlite3.connect(path) as conn:
        for name in added:
            conn.execute(f"ALTER TABLE {schema._Camera._meta.table_name} DROP COLUMN {name}")
    assert not (added & _columns(path))

    with caplog.at_level(logging.WARNING, logger="visionsim.simulate.schema"):
        schema._Metadata.load(path)
    assert "adding missing camera columns" in caplog.text
    assert added <= _columns(path)

    # Migration is idempotent and only logs when it changes the file.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="visionsim.simulate.schema"):
        schema._Metadata.load(path)
    assert not caplog.records
    assert added <= _columns(path)


def test_migrate_ignores_missing_camera_table(tmp_path):
    path = tmp_path / "transforms.db"

    schema._Metadata.load(path)

    assert path.exists()
    assert _columns(path) == set()


def test_camera_model_and_provenance_roundtrip(tmp_path):
    path = tmp_path / "transforms.db"
    provenance = {"source": "blender", "blender_camera": {"panorama_type": "FISHEYE_LENS_POLYNOMIAL"}}
    transform = {
        "path": "0000.png",
        "transform_matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        "camera_model": "OPENCV_FISHEYE",
        "k1": 0.1,
        "k2": 0.2,
        "k3": 0.3,
        "k4": 0.4,
        "provenance": provenance,
        "h": 10,
        "w": 10,
        "fl_x": 5.0,
        "fl_y": 5.0,
        "cx": 5.0,
        "cy": 5.0,
    }

    schema._Metadata.from_dense_transforms(path, iter([transform]))
    cameras = schema._Metadata.load(path).cameras

    assert len(cameras) == 1
    assert cameras[0]["camera_model"] == "OPENCV_FISHEYE"
    assert (cameras[0]["k1"], cameras[0]["k2"], cameras[0]["k3"], cameras[0]["k4"]) == (0.1, 0.2, 0.3, 0.4)
    assert cameras[0]["provenance"] == provenance

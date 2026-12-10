from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Iterator
from functools import cached_property
from pathlib import Path
from typing import Any, cast

from peewee import (
    FloatField,
    ForeignKeyField,
    IntegerField,
    Model,
    SqliteDatabase,
    TextField,
)
from playhouse.migrate import SqliteMigrator, migrate
from playhouse.shortcuts import ThreadSafeDatabaseMetadata
from playhouse.sqlite_ext import JSONField
from typing_extensions import Self

logger = logging.getLogger(__name__)

# https://docs.peewee-orm.com/en/latest/peewee/database.html#recommended-settings
_DEFAULT_PRAGMAS = {
    "journal_mode": "wal",
    "cache_size": -1 * 64000,
    "foreign_keys": 1,
    "ignore_check_constraints": 0,
    "synchronous": 0,
}
_CONNECTION_PRAGMAS = {key: value for key, value in _DEFAULT_PRAGMAS.items() if key != "journal_mode"}
_SQLITE_TIMEOUT_SECONDS: int = 30


def _sqlite_database(path: str | Path) -> SqliteDatabase:
    """Open a SQLite database and put it in WAL mode once."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = SqliteDatabase(str(path), pragmas=_CONNECTION_PRAGMAS, timeout=_SQLITE_TIMEOUT_SECONDS)
    with db.connection_context():
        db.execute_sql("PRAGMA journal_mode=wal")
    return db


class _BaseModel(Model):
    class Meta:
        model_metadata_class = ThreadSafeDatabaseMetadata


class _Camera(_BaseModel):
    """A database model that mirrors :class:`models.Camera <visionsim.dataset.models.Camera>` with added blender-specific fields."""

    angle = FloatField(null=True)
    angle_x = FloatField(null=True)
    angle_y = FloatField(null=True)

    clip_start = FloatField(null=True)
    clip_end = FloatField(null=True)

    lens = FloatField(null=True)
    lens_unit = TextField(null=True)

    sensor_height = FloatField(null=True)
    sensor_width = FloatField(null=True)
    sensor_fit = TextField(null=True)

    shift_x = FloatField(null=True)
    shift_y = FloatField(null=True)

    type = TextField(null=True)

    h = IntegerField()
    w = IntegerField()
    c = IntegerField(null=True)

    fl_x = FloatField()
    fl_y = FloatField()

    cx = FloatField()
    cy = FloatField()
    fps = FloatField(null=True)
    keyframe_scale = FloatField(null=True)

    camera_model = TextField(null=True)
    k1 = FloatField(null=True)
    k2 = FloatField(null=True)
    k3 = FloatField(null=True)
    k4 = FloatField(null=True)
    provenance = JSONField(null=True)


class _Data(_BaseModel):
    """A database model that mirrors :class:`models.Data <visionsim.dataset.models.Data>`."""

    path = TextField()
    bitpack_dim = IntegerField(null=True)


class _Frame(_BaseModel):
    """A database model that mirrors :class:`models.Frame <visionsim.dataset.models.Frame>`."""

    data = ForeignKeyField(_Data, backref="frames", on_delete="CASCADE", index=True)
    camera = ForeignKeyField(_Camera, backref="frames", on_delete="CASCADE", index=True)
    transform_matrix = JSONField()
    offset = IntegerField(null=True)


_MODELS: tuple[type[_BaseModel], ...] = (_Camera, _Data, _Frame)


class _Metadata:
    """The ``.db`` equivalent of :class:`models.Metadata <visionsim.dataset.models.Metadata>`"""

    def __init__(self, path: str | os.PathLike) -> None:
        """Initialize a metadata instance.

        Args:
            path (str | os.PathLike): Metadata dataset path
        """
        self.path = Path(path).resolve()

    @classmethod
    def load(cls, path: str | os.PathLike) -> Self:
        """Same as :meth:`__init__`, added to better mirror :class:`models.Metadata <visionsim.dataset.models.Metadata>`"""
        instance = cls(path)
        instance._migrate()
        return instance

    def _migrate(self) -> None:
        """Add any ``_Camera`` columns missing from an older database file."""
        db = SqliteDatabase(str(self.path), pragmas=_DEFAULT_PRAGMAS)
        with db.connection_context():
            table = _Camera._meta.table_name
            if not db.table_exists(table):
                return

            columns = {column.name for column in db.get_columns(table)}
            missing = [
                field
                for field in _Camera._meta.sorted_fields
                if field.name not in columns and field is not _Camera._meta.primary_key
            ]
            if not missing:
                return

            logger.warning(f"{self.path}: adding missing camera columns ({', '.join(field.name for field in missing)}).")
            migrator = SqliteMigrator(db)
            with db.atomic():
                for field in missing:
                    migrate(migrator.add_column(table, field.name, field))

    @classmethod
    def from_dense_transforms(cls, path: str | os.PathLike, transforms: Iterator[dict[str, Any]]) -> Self:
        """Instantiate a new dataset from the provided dense transforms, persisting all data to disk.

        Warning:
            This will overwrite any pre-existing dataset found at ``path``.

        Warning:
            This method can be slow, as it inserts rows into the database on at a time which is suboptimal.
            However, it ensures correctness as camera and data rows are checked for uniqueness.

        Args:
            path (str | os.PathLike): Metadata dataset path
            transforms (Iterator[dict[str, Any]]): Dictionary containing frame and camera data. Keys are filtered
                before inserting rows, so only keys that correspond to valid columns will be saved.

        Returns:
            Self: new metadata database object, with all data persisting on disk.
        """
        if Path(path).exists():
            Path(path).unlink()

        db = SqliteDatabase(str(path), pragmas=_DEFAULT_PRAGMAS)

        with db.connection_context(), db.atomic(), db.bind_ctx(_MODELS):
            db.create_tables(_MODELS, safe=True)

            for index, transform in enumerate(transforms):
                camera, _ = _Camera.get_or_create(
                    **{k: v for k, v in transform.items() if k in _Camera._meta.fields}  # type: ignore
                )
                data, _ = _Data.get_or_create(**{k: v for k, v in transform.items() if k in _Data._meta.fields})  # type: ignore
                _Frame.create(
                    id=index,
                    camera=camera,
                    data=data,
                    **{k: v for k, v in transform.items() if k in _Frame._meta.fields},  # type: ignore
                )
        return cls(path)

    def iter_dense_transforms(self, rename_to: str = "file_path", exclude_none: bool = True) -> Iterator[dict[str, Any]]:
        """Yield dictionaries containing all frame and camera information, one per frame.

        Args:
            rename_to (str, optional): What to rename "path" key to. Defaults to "file_path".
            exclude_none (bool, optional): If true, exclude columns that have a null value. Defaults to True.

        Yields:
            Iterator[dict[str, Any]]: Dictionaries containing all relevant frame data
        """
        db = SqliteDatabase(str(self.path), pragmas=_DEFAULT_PRAGMAS)
        with db.connection_context(), db.bind_ctx(_MODELS):
            query = cast(
                "Iterable[dict[str, Any]]", _Frame.select(*_MODELS).join(_Camera).switch(_Frame).join(_Data).dicts()
            )
            for transform in query:
                # Remove database-specific IDs and Foreign Keys
                transform.pop("id")
                transform.pop("camera")
                transform.pop("data")

                # peewee aliases duplicate "id" columns from joined models as
                # "id_2", "id_3", … (version-dependent), so strip them too.
                for k in [k for k in transform if k.startswith("id_")]:
                    transform.pop(k)

                if exclude_none:
                    none_keys = [k for k, v in transform.items() if v is None]
                    for k in none_keys:
                        transform.pop(k)

                transform[rename_to] = transform.pop("path")
                yield transform

    def to_dense_transforms(self, *args, **kwargs) -> list[dict[str, Any]]:
        """Same as :meth:`iter_dense_transforms` but returns a list instead of a generator."""
        return list(self.iter_dense_transforms(*args, **kwargs))

    @cached_property
    def cameras(self) -> list[dict[str, Any]]:
        """List of defined cameras."""
        db = SqliteDatabase(str(self.path), pragmas=_DEFAULT_PRAGMAS)
        with db.connection_context(), db.bind_ctx(_MODELS):
            query = cast("Iterable[dict[str, Any]]", _Camera.select().dicts())
            return list(query)

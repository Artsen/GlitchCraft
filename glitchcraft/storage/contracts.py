"""Strict schema-version-1 contracts for persistent image storage."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from glitchcraft.contracts.effects import Recipe
from glitchcraft.version import MANIFEST_SCHEMA_VERSION

PositiveDimension = Annotated[int, Field(ge=1, le=1_000_000)]
OpaqueId = Annotated[str, Field(min_length=16, max_length=256, pattern=r"^[A-Za-z0-9_-]+$")]
SOURCE_FORMATS = {
    "PNG": ("image/png", {".png"}),
    "JPEG": ("image/jpeg", {".jpg", ".jpeg"}),
    "BMP": ("image/bmp", {".bmp"}),
    "TIFF": ("image/tiff", {".tif", ".tiff"}),
}


class StorageModel(BaseModel):
    """Strict, immutable persistence model with stable JSON aliases."""

    model_config = ConfigDict(
        alias_generator=lambda value: "".join(
            [value.split("_")[0], *[part.title() for part in value.split("_")[1:]]]
        ),
        populate_by_name=True,
        extra="forbid",
        frozen=True,
    )


def validate_managed_path(value: str) -> str:
    """Accept only normalized relative POSIX paths without traversal."""

    if not value or "\\" in value:
        raise ValueError("managed paths must use relative POSIX syntax")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "." in path.parts:
        raise ValueError("managed paths must not be absolute or contain traversal")
    if str(path) != value:
        raise ValueError("managed paths must be normalized")
    return value


class ImageSourceRecord(StorageModel):
    id: OpaqueId
    kind: Literal["image"] = "image"
    original_name: Annotated[str, Field(min_length=1, max_length=255)]
    stored_name: Annotated[str, Field(min_length=1, max_length=512)]
    format: Literal["PNG", "JPEG", "BMP", "TIFF"]
    mime_type: Literal["image/png", "image/jpeg", "image/bmp", "image/tiff"]
    width: PositiveDimension
    height: PositiveDimension
    seed: Annotated[int, Field(ge=0, le=(1 << 63) - 1)]
    created_at: datetime

    @field_validator("stored_name")
    @classmethod
    def validate_path(cls, value: str) -> str:
        value = validate_managed_path(value)
        if not value.startswith("sources/images/"):
            raise ValueError("source paths must be inside sources/images")
        return value

    @field_validator("created_at")
    @classmethod
    def validate_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ValueError("createdAt must use UTC")
        return value

    @model_validator(mode="after")
    def validate_format_metadata(self) -> ImageSourceRecord:
        expected_mime, extensions = SOURCE_FORMATS[self.format]
        if self.mime_type != expected_mime:
            raise ValueError("source format and MIME type are inconsistent")
        if PurePosixPath(self.stored_name).suffix.lower() not in extensions:
            raise ValueError("source format and stored extension are inconsistent")
        return self


class ImageOutputRecord(StorageModel):
    id: OpaqueId
    kind: Literal["image"] = "image"
    source_id: OpaqueId
    file_name: Annotated[str, Field(min_length=1, max_length=255)]
    stored_name: Annotated[str, Field(min_length=1, max_length=512)]
    mime_type: Literal["image/png"] = "image/png"
    width: PositiveDimension
    height: PositiveDimension
    recipe: Recipe
    created_at: datetime

    @field_validator("stored_name")
    @classmethod
    def validate_path(cls, value: str) -> str:
        value = validate_managed_path(value)
        if not value.startswith("outputs/images/"):
            raise ValueError("output paths must be inside outputs/images")
        return value

    @field_validator("created_at")
    @classmethod
    def validate_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ValueError("createdAt must use UTC")
        return value

    @model_validator(mode="after")
    def validate_output_extension(self) -> ImageOutputRecord:
        if PurePosixPath(self.stored_name).suffix.lower() != ".png":
            raise ValueError("image outputs must use the PNG extension")
        return self

    @property
    def seed(self) -> int:
        return self.recipe.seed


class ManifestDocument(StorageModel):
    schema_version: Annotated[int, Field(ge=MANIFEST_SCHEMA_VERSION, le=MANIFEST_SCHEMA_VERSION)]
    sources: dict[str, ImageSourceRecord] = Field(default_factory=dict)
    outputs: dict[str, ImageOutputRecord] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_record_keys(self) -> ManifestDocument:
        if any(key != record.id for key, record in self.sources.items()):
            raise ValueError("source record keys must match record IDs")
        if any(key != record.id for key, record in self.outputs.items()):
            raise ValueError("output record keys must match record IDs")
        return self


class ReconciliationReport(StorageModel):
    state: Literal["clean", "changed", "recovered", "unavailable"]
    recovered_from_backup: bool = False
    missing_sources: int = 0
    missing_outputs: int = 0
    orphan_sources: int = 0
    orphan_outputs: int = 0
    manifest_changed: bool = False
    occurred_at: datetime


class CleanupRequest(StorageModel):
    dry_run: bool = True
    remove_temporary: bool = True
    remove_orphans: bool = False
    orphan_minimum_age_hours: Annotated[float, Field(ge=1, le=24 * 365)] = 24


class CleanupResult(StorageModel):
    dry_run: bool
    temporary_files: int
    temporary_bytes: int
    orphan_files: int
    orphan_bytes: int

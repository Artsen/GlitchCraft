"""Strict persistent-media manifest contracts and job transitions."""

from __future__ import annotations

from datetime import datetime, timedelta
from enum import StrEnum
from math import isfinite
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from glitchcraft.contracts.effects import Recipe, RecipeDocument
from glitchcraft.jobs.telemetry import (
    VideoJobMilestone,
    VideoJobPhase,
    VideoJobTimingSummary,
)

PositiveDimension = Annotated[int, Field(ge=1, le=1_000_000)]
OpaqueId = Annotated[str, Field(min_length=16, max_length=256, pattern=r"^[A-Za-z0-9_-]+$")]
SOURCE_FORMATS = {
    "PNG": ("image/png", {".png"}),
    "JPEG": ("image/jpeg", {".jpg", ".jpeg"}),
    "BMP": ("image/bmp", {".bmp"}),
    "TIFF": ("image/tiff", {".tif", ".tiff"}),
}
VIDEO_CONTAINERS = {
    "mp4": ("video/mp4", ".mp4"),
    "mov": ("video/quicktime", ".mov"),
    "mkv": ("video/x-matroska", ".mkv"),
    "avi": ("video/x-msvideo", ".avi"),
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


def validate_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError("timestamps must use UTC")
    return value


def validate_rate(value: str) -> str:
    parts = value.split("/")
    if len(parts) != 2:
        raise ValueError("frame rates must use numerator/denominator form")
    try:
        numerator, denominator = (int(part) for part in parts)
    except ValueError as exc:
        raise ValueError("frame rates must contain integers") from exc
    if numerator <= 0 or denominator <= 0:
        raise ValueError("frame rates must be positive")
    rate = numerator / denominator
    if not isfinite(rate) or rate > 240:
        raise ValueError("frame rate is outside the supported range")
    return f"{numerator}/{denominator}"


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
        return validate_utc(value)

    @model_validator(mode="after")
    def validate_format_metadata(self) -> ImageSourceRecord:
        expected_mime, extensions = SOURCE_FORMATS[self.format]
        if self.mime_type != expected_mime:
            raise ValueError("source format and MIME type are inconsistent")
        if PurePosixPath(self.stored_name).suffix.lower() not in extensions:
            raise ValueError("source format and stored extension are inconsistent")
        return self


class VideoSourceRecord(StorageModel):
    id: OpaqueId
    kind: Literal["video"] = "video"
    original_name: Annotated[str, Field(min_length=1, max_length=255)]
    stored_name: Annotated[str, Field(min_length=1, max_length=512)]
    container: Literal["mp4", "mov", "mkv", "avi"]
    mime_type: Literal["video/mp4", "video/quicktime", "video/x-matroska", "video/x-msvideo"]
    width: PositiveDimension
    height: PositiveDimension
    duration_seconds: Annotated[float, Field(gt=0, le=24 * 60 * 60)]
    frame_rate: str
    frame_count: Annotated[int, Field(ge=1)] | None = None
    video_codec: Annotated[str, Field(min_length=1, max_length=64)]
    has_audio: bool
    audio_codec: Annotated[str, Field(min_length=1, max_length=64)] | None = None
    file_size: Annotated[int, Field(ge=1)]
    seed: Annotated[int, Field(ge=0, le=(1 << 63) - 1)]
    pixel_format: Annotated[str, Field(min_length=1, max_length=64)] | None = None
    rotation: Literal[0] = 0
    created_at: datetime

    @field_validator("stored_name")
    @classmethod
    def validate_path(cls, value: str) -> str:
        value = validate_managed_path(value)
        if not value.startswith("sources/videos/"):
            raise ValueError("video source paths must be inside sources/videos")
        return value

    @field_validator("created_at")
    @classmethod
    def validate_timestamp(cls, value: datetime) -> datetime:
        return validate_utc(value)

    @field_validator("duration_seconds")
    @classmethod
    def validate_duration(cls, value: float) -> float:
        if not isfinite(value):
            raise ValueError("duration must be finite")
        return value

    @field_validator("frame_rate")
    @classmethod
    def validate_frame_rate(cls, value: str) -> str:
        return validate_rate(value)

    @model_validator(mode="after")
    def validate_video_metadata(self) -> VideoSourceRecord:
        expected_mime, suffix = VIDEO_CONTAINERS[self.container]
        if self.mime_type != expected_mime:
            raise ValueError("video container and MIME type are inconsistent")
        if PurePosixPath(self.stored_name).suffix.lower() != suffix:
            raise ValueError("video container and stored extension are inconsistent")
        if self.has_audio != (self.audio_codec is not None):
            raise ValueError("audio presence and codec are inconsistent")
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
        return validate_utc(value)

    @model_validator(mode="after")
    def validate_output_extension(self) -> ImageOutputRecord:
        if PurePosixPath(self.stored_name).suffix.lower() != ".png":
            raise ValueError("image outputs must use the PNG extension")
        return self

    @property
    def seed(self) -> int:
        return self.recipe.seed


class AudioMode(StrEnum):
    PRESERVE = "preserve"
    REMOVE = "remove"


class VideoOutputRecord(StorageModel):
    id: OpaqueId
    kind: Literal["video"] = "video"
    source_id: OpaqueId
    job_id: OpaqueId
    file_name: Annotated[str, Field(min_length=1, max_length=255)]
    stored_name: Annotated[str, Field(min_length=1, max_length=512)]
    mime_type: Literal["video/mp4"] = "video/mp4"
    width: PositiveDimension
    height: PositiveDimension
    duration_seconds: Annotated[float, Field(gt=0, le=24 * 60 * 60)]
    frame_rate: str
    video_codec: Literal["h264"] = "h264"
    pixel_format: Literal["yuv420p"] = "yuv420p"
    audio_mode: AudioMode
    has_audio: bool
    audio_codec: Literal["aac"] | None = None
    file_size: Annotated[int, Field(ge=1)]
    recipe: RecipeDocument
    created_at: datetime

    @field_validator("stored_name")
    @classmethod
    def validate_path(cls, value: str) -> str:
        value = validate_managed_path(value)
        if not value.startswith("outputs/videos/") or not value.endswith(".mp4"):
            raise ValueError("video outputs must be MP4 files inside outputs/videos")
        return value

    @field_validator("created_at")
    @classmethod
    def validate_timestamp(cls, value: datetime) -> datetime:
        return validate_utc(value)

    @field_validator("duration_seconds")
    @classmethod
    def validate_duration(cls, value: float) -> float:
        if not isfinite(value):
            raise ValueError("duration must be finite")
        return value

    @field_validator("frame_rate")
    @classmethod
    def validate_frame_rate(cls, value: str) -> str:
        return validate_rate(value)

    @model_validator(mode="after")
    def validate_audio(self) -> VideoOutputRecord:
        if self.has_audio != (self.audio_codec is not None):
            raise ValueError("output audio presence and codec are inconsistent")
        if self.audio_mode == AudioMode.REMOVE and self.has_audio:
            raise ValueError("remove-audio outputs cannot contain audio")
        return self

    @property
    def seed(self) -> int:
        return self.recipe.seed


class VideoJobState(StrEnum):
    QUEUED = "queued"
    PREPARING = "preparing"
    PROCESSING = "processing"
    MUXING = "muxing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"

    @property
    def terminal(self) -> bool:
        return self in {self.COMPLETED, self.FAILED, self.CANCELED}


JOB_TRANSITIONS: dict[VideoJobState, frozenset[VideoJobState]] = {
    VideoJobState.QUEUED: frozenset(
        {VideoJobState.PREPARING, VideoJobState.CANCELED, VideoJobState.FAILED}
    ),
    VideoJobState.PREPARING: frozenset(
        {VideoJobState.PROCESSING, VideoJobState.CANCELED, VideoJobState.FAILED}
    ),
    VideoJobState.PROCESSING: frozenset(
        {VideoJobState.MUXING, VideoJobState.CANCELED, VideoJobState.FAILED}
    ),
    VideoJobState.MUXING: frozenset(
        {VideoJobState.COMPLETED, VideoJobState.CANCELED, VideoJobState.FAILED}
    ),
    VideoJobState.COMPLETED: frozenset(),
    VideoJobState.FAILED: frozenset(),
    VideoJobState.CANCELED: frozenset(),
}


def validate_job_transition(current: VideoJobState, target: VideoJobState) -> None:
    if target not in JOB_TRANSITIONS[current]:
        raise ValueError(f"invalid video job transition: {current} -> {target}")


class VideoJobRecord(StorageModel):
    id: OpaqueId
    source_id: OpaqueId
    output_id: OpaqueId | None = None
    recipe: RecipeDocument
    audio_mode: AudioMode = AudioMode.PRESERVE
    state: VideoJobState = VideoJobState.QUEUED
    phase: VideoJobPhase = VideoJobPhase.WAITING
    progress: Annotated[int, Field(ge=0, le=100)] = 0
    stage: Annotated[str, Field(min_length=1, max_length=64)] = "queued"
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    attempt: Annotated[int, Field(ge=0, le=100)] = 0
    recovered_after_restart: bool = False
    cancellation_requested: bool = False
    milestones: tuple[VideoJobMilestone, ...] = ()
    timing_summary: VideoJobTimingSummary | None = None
    last_frames_processed: Annotated[int, Field(ge=0)] | None = None
    last_total_frames: Annotated[int, Field(ge=1)] | None = None
    error_code: Annotated[str, Field(min_length=1, max_length=64)] | None = None
    error_message: Annotated[str, Field(min_length=1, max_length=256)] | None = None

    @model_validator(mode="before")
    @classmethod
    def infer_legacy_phase(cls, value: Any) -> Any:
        if isinstance(value, dict) and "phase" not in value:
            state = value.get("state", VideoJobState.QUEUED)
            value = {
                **value,
                "phase": {
                    VideoJobState.QUEUED: VideoJobPhase.WAITING,
                    VideoJobState.PREPARING: VideoJobPhase.PREPARING_SOURCE,
                    VideoJobState.PROCESSING: VideoJobPhase.APPLYING_EFFECTS,
                    VideoJobState.MUXING: VideoJobPhase.FINALIZING_OUTPUT,
                    VideoJobState.COMPLETED: VideoJobPhase.COMPLETED,
                    VideoJobState.FAILED: VideoJobPhase.FAILED,
                    VideoJobState.CANCELED: VideoJobPhase.CANCELED,
                }[VideoJobState(state)],
            }
        return value

    @field_validator("created_at", "updated_at", "started_at", "completed_at")
    @classmethod
    def validate_timestamp(cls, value: datetime | None) -> datetime | None:
        return None if value is None else validate_utc(value)

    @model_validator(mode="after")
    def validate_state_fields(self) -> VideoJobRecord:
        if len(self.milestones) > 32:
            raise ValueError("video job milestone history is bounded to 32 entries")
        if (
            self.last_frames_processed is not None
            and self.last_total_frames is not None
            and self.last_frames_processed > self.last_total_frames
        ):
            raise ValueError("processed frames cannot exceed total frames")
        if self.state == VideoJobState.COMPLETED and (
            self.output_id is None or self.progress != 100 or self.completed_at is None
        ):
            raise ValueError("completed jobs require an output, 100 progress, and completion time")
        if self.state in {VideoJobState.FAILED, VideoJobState.CANCELED} and (
            self.output_id is not None or self.completed_at is None
        ):
            raise ValueError("failed and canceled jobs require terminal time and no output")
        if self.state == VideoJobState.FAILED and (
            self.error_code is None or self.error_message is None
        ):
            raise ValueError("failed jobs require a controlled error")
        if self.state != VideoJobState.FAILED and (
            self.error_code is not None or self.error_message is not None
        ):
            raise ValueError("only failed jobs may contain errors")
        return self


SourceRecord = Annotated[ImageSourceRecord | VideoSourceRecord, Field(discriminator="kind")]
OutputRecord = Annotated[ImageOutputRecord | VideoOutputRecord, Field(discriminator="kind")]


class ManifestDocumentV1(StorageModel):
    schema_version: Literal[1] = 1
    sources: dict[str, ImageSourceRecord] = Field(default_factory=dict)
    outputs: dict[str, ImageOutputRecord] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_record_keys(self) -> ManifestDocumentV1:
        if any(key != record.id for key, record in self.sources.items()):
            raise ValueError("source record keys must match record IDs")
        if any(key != record.id for key, record in self.outputs.items()):
            raise ValueError("output record keys must match record IDs")
        return self


class ManifestDocumentV2(StorageModel):
    schema_version: Literal[2] = 2
    sources: dict[str, SourceRecord] = Field(default_factory=dict)
    outputs: dict[str, OutputRecord] = Field(default_factory=dict)
    jobs: dict[str, VideoJobRecord] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_record_keys(self) -> ManifestDocumentV2:
        if any(key != record.id for key, record in self.sources.items()):
            raise ValueError("source record keys must match record IDs")
        if any(key != record.id for key, record in self.outputs.items()):
            raise ValueError("output record keys must match record IDs")
        if any(key != record.id for key, record in self.jobs.items()):
            raise ValueError("job record keys must match record IDs")
        return self


ManifestDocument = ManifestDocumentV2


class ReconciliationReport(StorageModel):
    state: Literal["clean", "changed", "recovered", "migrated", "unavailable"]
    recovered_from_backup: bool = False
    migrated_from_schema_version: int | None = None
    missing_sources: int = 0
    missing_outputs: int = 0
    orphan_image_sources: int = 0
    orphan_video_sources: int = 0
    orphan_image_outputs: int = 0
    orphan_video_outputs: int = 0
    recovered_jobs: int = 0
    failed_jobs: int = 0
    manifest_changed: bool = False
    occurred_at: datetime

    @property
    def orphan_sources(self) -> int:
        return self.orphan_image_sources + self.orphan_video_sources

    @property
    def orphan_outputs(self) -> int:
        return self.orphan_image_outputs + self.orphan_video_outputs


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

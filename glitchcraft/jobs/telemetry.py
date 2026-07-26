"""Typed, bounded runtime telemetry for persistent video jobs."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from math import isfinite
from threading import Lock

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utc_now() -> datetime:
    return datetime.now(UTC)


class TelemetryModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class VideoJobPhase(StrEnum):
    WAITING = "waiting"
    PREPARING_SOURCE = "preparing_source"
    APPLYING_EFFECTS = "applying_effects"
    FINALIZING_OUTPUT = "finalizing_output"
    VERIFYING_OUTPUT = "verifying_output"
    SAVING_OUTPUT = "saving_output"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"

    @property
    def label(self) -> str:
        return {
            self.WAITING: "Waiting",
            self.PREPARING_SOURCE: "Preparing source",
            self.APPLYING_EFFECTS: "Applying effects",
            self.FINALIZING_OUTPUT: "Finalizing MP4",
            self.VERIFYING_OUTPUT: "Verifying output",
            self.SAVING_OUTPUT: "Saving output",
            self.COMPLETED: "Complete",
            self.FAILED: "Failed",
            self.CANCELED: "Canceled",
        }[self]

    @property
    def terminal(self) -> bool:
        return self in {self.COMPLETED, self.FAILED, self.CANCELED}


class FrameProgressSnapshot(TelemetryModel):
    frames_processed: int = Field(alias="framesProcessed", ge=0)
    total_frames: int | None = Field(default=None, alias="totalFrames", ge=1)
    current_frame_index: int = Field(alias="currentFrameIndex", ge=0)
    source_frame_rate: float | None = Field(default=None, alias="sourceFrameRate", gt=0)
    processed_duration_seconds: float | None = Field(
        default=None, alias="processedDurationSeconds", ge=0
    )

    @field_validator("source_frame_rate", "processed_duration_seconds")
    @classmethod
    def finite_optional(cls, value: float | None) -> float | None:
        if value is not None and not isfinite(value):
            raise ValueError("telemetry values must be finite")
        return value


class FinalizationProgressSnapshot(TelemetryModel):
    encoded_frame: int | None = Field(default=None, alias="encodedFrame", ge=0)
    encoded_frames_per_second: float | None = Field(
        default=None, alias="encodedFramesPerSecond", ge=0
    )
    encoded_duration_seconds: float | None = Field(
        default=None, alias="encodedDurationSeconds", ge=0
    )
    encode_speed: float | None = Field(default=None, alias="encodeSpeed", gt=0)
    output_bytes: int | None = Field(default=None, alias="outputBytes", ge=0)

    @field_validator("encoded_frames_per_second", "encoded_duration_seconds", "encode_speed")
    @classmethod
    def finite_optional(cls, value: float | None) -> float | None:
        if value is not None and not isfinite(value):
            raise ValueError("telemetry values must be finite")
        return value


class VideoJobMilestone(TelemetryModel):
    phase: VideoJobPhase
    timestamp: datetime
    progress: int = Field(ge=0, le=100)

    @field_validator("timestamp")
    @classmethod
    def utc_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("milestone timestamps must include a UTC offset")
        return value.astimezone(UTC)


class VideoJobTimingSummary(TelemetryModel):
    frames_processed: int | None = Field(default=None, alias="framesProcessed", ge=0)
    processing_duration_seconds: float | None = Field(
        default=None, alias="processingDurationSeconds", ge=0
    )
    average_processing_frames_per_second: float | None = Field(
        default=None, alias="averageProcessingFramesPerSecond", ge=0
    )
    finalization_duration_seconds: float | None = Field(
        default=None, alias="finalizationDurationSeconds", ge=0
    )
    verification_duration_seconds: float | None = Field(
        default=None, alias="verificationDurationSeconds", ge=0
    )
    total_duration_seconds: float | None = Field(default=None, alias="totalDurationSeconds", ge=0)
    output_bytes: int | None = Field(default=None, alias="outputBytes", ge=0)
    terminal_phase: VideoJobPhase = Field(alias="terminalPhase")
    ended_during_phase: VideoJobPhase | None = Field(default=None, alias="endedDuringPhase")
    error_code: str | None = Field(default=None, alias="errorCode", max_length=64)

    @field_validator(
        "processing_duration_seconds",
        "average_processing_frames_per_second",
        "finalization_duration_seconds",
        "verification_duration_seconds",
        "total_duration_seconds",
    )
    @classmethod
    def finite_optional(cls, value: float | None) -> float | None:
        if value is not None and not isfinite(value):
            raise ValueError("summary values must be finite")
        return value


class VideoJobTelemetry(TelemetryModel):
    phase: VideoJobPhase
    phase_label: str = Field(alias="phaseLabel")
    progress: int = Field(ge=0, le=100)
    updated_at: datetime = Field(alias="updatedAt")
    stale: bool
    enabled_effect_count: int = Field(alias="enabledEffectCount", ge=0)
    enabled_effect_types: list[str] = Field(alias="enabledEffectTypes")
    audio_mode: str = Field(alias="audioMode")
    attempt: int = Field(ge=0)
    recovered_after_restart: bool = Field(alias="recoveredAfterRestart")
    queue_position: int | None = Field(default=None, alias="queuePosition", ge=1)
    jobs_ahead: int | None = Field(default=None, alias="jobsAhead", ge=0)
    active_workers: int = Field(alias="activeWorkers", ge=0)
    worker_concurrency: int = Field(alias="workerConcurrency", ge=1)
    queue_capacity: int = Field(alias="queueCapacity", ge=1)
    frames_processed: int | None = Field(default=None, alias="framesProcessed", ge=0)
    total_frames: int | None = Field(default=None, alias="totalFrames", ge=1)
    source_frame_rate: str | None = Field(default=None, alias="sourceFrameRate")
    processed_duration_seconds: float | None = Field(
        default=None, alias="processedDurationSeconds", ge=0
    )
    source_duration_seconds: float | None = Field(default=None, alias="sourceDurationSeconds", ge=0)
    current_frames_per_second: float | None = Field(
        default=None, alias="currentFramesPerSecond", ge=0
    )
    average_frames_per_second: float | None = Field(
        default=None, alias="averageFramesPerSecond", ge=0
    )
    stage_elapsed_seconds: float = Field(alias="stageElapsedSeconds", ge=0)
    total_elapsed_seconds: float = Field(alias="totalElapsedSeconds", ge=0)
    estimated_remaining_seconds: float | None = Field(
        default=None, alias="estimatedRemainingSeconds", ge=0
    )
    encoded_frame: int | None = Field(default=None, alias="encodedFrame", ge=0)
    encoded_frames_per_second: float | None = Field(
        default=None, alias="encodedFramesPerSecond", ge=0
    )
    encoded_duration_seconds: float | None = Field(
        default=None, alias="encodedDurationSeconds", ge=0
    )
    encode_speed: float | None = Field(default=None, alias="encodeSpeed", gt=0)
    output_bytes: int | None = Field(default=None, alias="outputBytes", ge=0)
    timing_summary: VideoJobTimingSummary | None = Field(default=None, alias="timingSummary")


@dataclass
class _RuntimeEntry:
    job_id: str
    phase: VideoJobPhase
    progress: int
    enabled_effect_types: tuple[str, ...]
    audio_mode: str
    attempt: int
    recovered_after_restart: bool
    source_frame_rate: str | None
    source_duration_seconds: float | None
    created_monotonic: float
    stage_started_monotonic: float
    updated_monotonic: float
    updated_at: datetime
    queue_position: int | None = None
    jobs_ahead: int | None = None
    active_workers: int = 0
    worker_concurrency: int = 1
    queue_capacity: int = 1
    frames_processed: int | None = None
    total_frames: int | None = None
    processed_duration_seconds: float | None = None
    current_frames_per_second: float | None = None
    average_frames_per_second: float | None = None
    estimated_remaining_seconds: float | None = None
    encoded_frame: int | None = None
    encoded_frames_per_second: float | None = None
    encoded_duration_seconds: float | None = None
    encode_speed: float | None = None
    output_bytes: int | None = None
    timing_summary: VideoJobTimingSummary | None = None
    samples: deque[tuple[float, int]] = field(default_factory=lambda: deque(maxlen=32))
    phase_durations: dict[VideoJobPhase, float] = field(default_factory=dict)
    last_public_update: float = -1.0


class RuntimeVideoTelemetryStore:
    """Small lock-protected telemetry snapshots, independent of manifest writes."""

    def __init__(
        self,
        *,
        monotonic: Callable[[], float],
        now: Callable[[], datetime] = utc_now,
        update_interval_seconds: float = 0.25,
        stale_after_seconds: float = 5.0,
    ) -> None:
        self._monotonic = monotonic
        self._now = now
        self._update_interval = update_interval_seconds
        self._stale_after = stale_after_seconds
        self._lock = Lock()
        self._entries: dict[str, _RuntimeEntry] = {}

    def create(
        self,
        job_id: str,
        *,
        phase: VideoJobPhase,
        progress: int,
        enabled_effect_types: Iterable[str],
        audio_mode: str,
        attempt: int,
        recovered_after_restart: bool,
        source_frame_rate: str | None,
        source_duration_seconds: float | None,
        frames_processed: int | None = None,
        total_frames: int | None = None,
        timing_summary: VideoJobTimingSummary | None = None,
    ) -> None:
        now_mono = self._monotonic()
        with self._lock:
            self._entries[job_id] = _RuntimeEntry(
                job_id=job_id,
                phase=phase,
                progress=max(0, min(100, progress)),
                enabled_effect_types=tuple(enabled_effect_types),
                audio_mode=audio_mode,
                attempt=attempt,
                recovered_after_restart=recovered_after_restart,
                source_frame_rate=source_frame_rate,
                source_duration_seconds=source_duration_seconds,
                created_monotonic=now_mono,
                stage_started_monotonic=now_mono,
                updated_monotonic=now_mono,
                updated_at=self._now(),
                frames_processed=frames_processed,
                total_frames=total_frames,
                timing_summary=timing_summary,
            )

    def remove(self, job_id: str) -> None:
        with self._lock:
            self._entries.pop(job_id, None)

    def set_queue(
        self,
        job_ids: Iterable[str],
        *,
        active_workers: int,
        worker_concurrency: int,
        queue_capacity: int,
    ) -> None:
        queued = tuple(job_ids)
        now_mono = self._monotonic()
        now_utc = self._now()
        with self._lock:
            queued_set = set(queued)
            for job_id, entry in self._entries.items():
                entry.active_workers = active_workers
                entry.worker_concurrency = worker_concurrency
                entry.queue_capacity = queue_capacity
                if job_id in queued_set:
                    position = queued.index(job_id) + 1
                    if entry.queue_position != position:
                        entry.updated_monotonic = now_mono
                        entry.updated_at = now_utc
                    entry.queue_position = position
                    entry.jobs_ahead = position - 1
                else:
                    entry.queue_position = None
                    entry.jobs_ahead = None

    def transition(
        self,
        job_id: str,
        phase: VideoJobPhase,
        *,
        progress: int | None = None,
        attempt: int | None = None,
    ) -> None:
        now_mono = self._monotonic()
        with self._lock:
            entry = self._entries[job_id]
            elapsed = max(0.0, now_mono - entry.stage_started_monotonic)
            entry.phase_durations[entry.phase] = entry.phase_durations.get(entry.phase, 0) + elapsed
            entry.phase = phase
            entry.stage_started_monotonic = now_mono
            entry.updated_monotonic = now_mono
            entry.updated_at = self._now()
            entry.last_public_update = now_mono
            if progress is not None:
                entry.progress = max(0, min(100, progress))
            if attempt is not None:
                entry.attempt = attempt
            if phase != VideoJobPhase.WAITING:
                entry.queue_position = None
                entry.jobs_ahead = None

    def update_frames(self, job_id: str, snapshot: FrameProgressSnapshot) -> bool:
        now_mono = self._monotonic()
        with self._lock:
            entry = self._entries[job_id]
            if not entry.samples:
                entry.samples.append((now_mono, snapshot.frames_processed))
            force = (
                snapshot.total_frames is not None
                and snapshot.frames_processed >= snapshot.total_frames
            )
            if not force and now_mono - entry.last_public_update < self._update_interval:
                return False
            if entry.samples[-1][0] != now_mono:
                entry.samples.append((now_mono, snapshot.frames_processed))
            while len(entry.samples) > 1 and now_mono - entry.samples[0][0] > 5:
                entry.samples.popleft()
            stage_elapsed = max(0.0, now_mono - entry.stage_started_monotonic)
            current_fps: float | None = None
            if len(entry.samples) >= 2:
                sample_elapsed = entry.samples[-1][0] - entry.samples[0][0]
                frame_delta = entry.samples[-1][1] - entry.samples[0][1]
                if sample_elapsed >= 0.5 and frame_delta >= 0:
                    current_fps = frame_delta / sample_elapsed
            average_fps = snapshot.frames_processed / stage_elapsed if stage_elapsed > 0 else None
            eta: float | None = None
            speed = current_fps or average_fps
            if (
                speed is not None
                and speed > 0
                and stage_elapsed >= 0.5
                and snapshot.total_frames is not None
            ):
                eta = max(0.0, (snapshot.total_frames - snapshot.frames_processed) / speed)
            ratio = (
                snapshot.frames_processed / snapshot.total_frames if snapshot.total_frames else 0
            )
            entry.progress = max(5, min(89, 5 + int(max(0.0, min(1.0, ratio)) * 84)))
            entry.frames_processed = snapshot.frames_processed
            entry.total_frames = snapshot.total_frames
            entry.processed_duration_seconds = snapshot.processed_duration_seconds
            entry.current_frames_per_second = current_fps
            entry.average_frames_per_second = average_fps
            entry.estimated_remaining_seconds = eta
            entry.updated_monotonic = now_mono
            entry.updated_at = self._now()
            entry.last_public_update = now_mono
            return True

    def update_finalization(
        self,
        job_id: str,
        snapshot: FinalizationProgressSnapshot,
    ) -> None:
        now_mono = self._monotonic()
        with self._lock:
            entry = self._entries[job_id]
            ratio: float | None = None
            if (
                snapshot.encoded_duration_seconds is not None
                and entry.source_duration_seconds
                and entry.source_duration_seconds > 0
            ):
                ratio = max(
                    0.0,
                    min(1.0, snapshot.encoded_duration_seconds / entry.source_duration_seconds),
                )
            eta: float | None = None
            if (
                snapshot.encode_speed is not None
                and ratio is not None
                and snapshot.encoded_duration_seconds is not None
            ):
                remaining_media = max(
                    0.0, (entry.source_duration_seconds or 0) - snapshot.encoded_duration_seconds
                )
                eta = remaining_media / snapshot.encode_speed
            if ratio is not None:
                entry.progress = 90 + int(ratio * 7)
            entry.encoded_frame = snapshot.encoded_frame
            entry.encoded_frames_per_second = snapshot.encoded_frames_per_second
            entry.encoded_duration_seconds = snapshot.encoded_duration_seconds
            entry.encode_speed = snapshot.encode_speed
            entry.output_bytes = snapshot.output_bytes
            entry.estimated_remaining_seconds = eta
            entry.updated_monotonic = now_mono
            entry.updated_at = self._now()
            entry.last_public_update = now_mono

    def finish(
        self,
        job_id: str,
        phase: VideoJobPhase,
        *,
        output_bytes: int | None = None,
        error_code: str | None = None,
    ) -> VideoJobTimingSummary:
        if not phase.terminal:
            raise ValueError("terminal telemetry requires a terminal phase")
        now_mono = self._monotonic()
        with self._lock:
            entry = self._entries[job_id]
            ended_during = entry.phase
            elapsed = max(0.0, now_mono - entry.stage_started_monotonic)
            entry.phase_durations[entry.phase] = entry.phase_durations.get(entry.phase, 0) + elapsed
            total = max(0.0, now_mono - entry.created_monotonic)
            processing = entry.phase_durations.get(VideoJobPhase.APPLYING_EFFECTS)
            finalization = entry.phase_durations.get(VideoJobPhase.FINALIZING_OUTPUT)
            verification = entry.phase_durations.get(VideoJobPhase.VERIFYING_OUTPUT)
            average = (
                entry.frames_processed / processing
                if processing and entry.frames_processed is not None
                else None
            )
            summary = VideoJobTimingSummary(
                frames_processed=entry.frames_processed,
                processing_duration_seconds=processing,
                average_processing_frames_per_second=average,
                finalization_duration_seconds=finalization,
                verification_duration_seconds=verification,
                total_duration_seconds=total,
                output_bytes=output_bytes if output_bytes is not None else entry.output_bytes,
                terminal_phase=phase,
                ended_during_phase=(ended_during if phase != VideoJobPhase.COMPLETED else None),
                error_code=error_code,
            )
            entry.phase = phase
            entry.progress = 100 if phase == VideoJobPhase.COMPLETED else entry.progress
            entry.stage_started_monotonic = now_mono
            entry.updated_monotonic = now_mono
            entry.updated_at = self._now()
            entry.estimated_remaining_seconds = None
            entry.timing_summary = summary
            return summary

    def snapshot(self, job_id: str) -> VideoJobTelemetry | None:
        now_mono = self._monotonic()
        with self._lock:
            entry = self._entries.get(job_id)
            if entry is None:
                return None
            stage_elapsed = (
                0.0 if entry.phase.terminal else max(0.0, now_mono - entry.stage_started_monotonic)
            )
            total_elapsed = max(0.0, now_mono - entry.created_monotonic)
            stale = (
                not entry.phase.terminal
                and entry.phase != VideoJobPhase.WAITING
                and now_mono - entry.updated_monotonic >= self._stale_after
            )
            return VideoJobTelemetry(
                phase=entry.phase,
                phase_label=entry.phase.label,
                progress=entry.progress,
                updated_at=entry.updated_at,
                stale=stale,
                enabled_effect_count=len(entry.enabled_effect_types),
                enabled_effect_types=list(entry.enabled_effect_types),
                audio_mode=entry.audio_mode,
                attempt=entry.attempt,
                recovered_after_restart=entry.recovered_after_restart,
                queue_position=entry.queue_position,
                jobs_ahead=entry.jobs_ahead,
                active_workers=entry.active_workers,
                worker_concurrency=entry.worker_concurrency,
                queue_capacity=entry.queue_capacity,
                frames_processed=entry.frames_processed,
                total_frames=entry.total_frames,
                source_frame_rate=entry.source_frame_rate,
                processed_duration_seconds=entry.processed_duration_seconds,
                source_duration_seconds=entry.source_duration_seconds,
                current_frames_per_second=entry.current_frames_per_second,
                average_frames_per_second=entry.average_frames_per_second,
                stage_elapsed_seconds=stage_elapsed,
                total_elapsed_seconds=total_elapsed,
                estimated_remaining_seconds=entry.estimated_remaining_seconds,
                encoded_frame=entry.encoded_frame,
                encoded_frames_per_second=entry.encoded_frames_per_second,
                encoded_duration_seconds=entry.encoded_duration_seconds,
                encode_speed=entry.encode_speed,
                output_bytes=entry.output_bytes,
                timing_summary=entry.timing_summary,
            )

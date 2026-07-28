"""Bounded runtime-only manager for short motion-preview clips."""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import shutil
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from fractions import Fraction
from pathlib import Path
from threading import Condition, Event, Thread
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from glitchcraft.contracts.effects import RecipeDocument
from glitchcraft.contracts.motion_preview import (
    MOTION_PREVIEW_CLIP_CONTRACT_VERSION,
    MotionPreviewClipRequest,
    MotionPreviewWindow,
)
from glitchcraft.effects.temporal import MediaTimelineContext
from glitchcraft.errors import ProcessingCanceled, QueueCapacityError
from glitchcraft.media.ffmpeg import finalize_motion_preview
from glitchcraft.media.probe import VideoMetadata, probe_video
from glitchcraft.media.video import ClipFrameProgress, process_video_clip
from glitchcraft.storage.contracts import VideoSourceRecord
from glitchcraft.storage.repository import MediaAssetRepository

logger = logging.getLogger(__name__)
MOTION_PREVIEW_IMPLEMENTATION_VERSION = 1
TERMINAL_HISTORY_LIMIT = 64


class MotionPreviewState(StrEnum):
    QUEUED = "queued"
    PREPARING = "preparing"
    PROCESSING = "processing"
    FINALIZING = "finalizing"
    VERIFYING = "verifying"
    READY = "ready"
    FAILED = "failed"
    CANCELED = "canceled"
    EXPIRED = "expired"

    @property
    def terminal(self) -> bool:
        return self in {
            MotionPreviewState.READY,
            MotionPreviewState.FAILED,
            MotionPreviewState.CANCELED,
            MotionPreviewState.EXPIRED,
        }


class MotionPreviewSnapshot(BaseModel):
    """Caller-independent runtime state without paths or process diagnostics."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    preview_clip_id: str = Field(alias="previewClipId")
    source_id: str = Field(alias="sourceId")
    state: MotionPreviewState
    phase: str
    progress: int = Field(ge=0, le=100)
    frames_processed: int = Field(alias="framesProcessed", ge=0)
    total_frames: int = Field(alias="totalFrames", ge=2)
    current_source_frame: int | None = Field(alias="currentSourceFrame", default=None)
    source_start_frame: int = Field(alias="sourceStartFrame", ge=0)
    source_end_frame: int = Field(alias="sourceEndFrame", ge=1)
    actual_start_seconds: float = Field(alias="actualStartSeconds", ge=0)
    actual_end_seconds: float = Field(alias="actualEndSeconds", gt=0)
    anchor_seconds: float = Field(alias="anchorSeconds", ge=0)
    current_frames_per_second: float | None = Field(alias="currentFramesPerSecond", default=None)
    average_frames_per_second: float | None = Field(alias="averageFramesPerSecond", default=None)
    elapsed_seconds: float = Field(alias="elapsedSeconds", ge=0)
    estimated_remaining_seconds: float | None = Field(
        alias="estimatedRemainingSeconds", default=None
    )
    finalization_encoded_seconds: float | None = Field(
        alias="finalizationEncodedSeconds", default=None
    )
    cache_hit: bool = Field(alias="cacheHit")
    created_at: datetime = Field(alias="createdAt")
    updated_at: datetime = Field(alias="updatedAt")
    media_url: str | None = Field(alias="mediaUrl", default=None)
    width: int | None = None
    height: int | None = None
    frame_rate: str | None = Field(alias="frameRate", default=None)
    duration_seconds: float | None = Field(alias="durationSeconds", default=None)
    frame_count: int | None = Field(alias="frameCount", default=None)
    file_size: int | None = Field(alias="fileSize", default=None)
    video_codec: str | None = Field(alias="videoCodec", default=None)
    pixel_format: str | None = Field(alias="pixelFormat", default=None)
    has_audio: bool | None = Field(alias="hasAudio", default=None)
    expires_at: datetime | None = Field(alias="expiresAt", default=None)
    recipe_version: int = Field(alias="recipeVersion")
    seed: int
    error: dict[str, str] | None = None


@dataclass
class _MotionPreviewJob:
    id: str
    cache_key: str
    source_id: str
    recipe: RecipeDocument
    window: MotionPreviewWindow
    timeline: MediaTimelineContext
    created_at: datetime
    created_monotonic: float
    updated_at: datetime
    state: MotionPreviewState = MotionPreviewState.QUEUED
    phase: str = "queued"
    progress: int = 0
    frames_processed: int = 0
    current_source_frame: int | None = None
    current_fps: float | None = None
    average_fps: float | None = None
    estimated_remaining: float | None = None
    finalization_encoded_seconds: float | None = None
    cache_hit: bool = False
    cancel_event: Event = field(default_factory=Event)
    output_path: Path | None = None
    width: int | None = None
    height: int | None = None
    frame_rate: str | None = None
    duration_seconds: float | None = None
    frame_count: int | None = None
    file_size: int | None = None
    video_codec: str | None = None
    pixel_format: str | None = None
    has_audio: bool | None = None
    expires_at: datetime | None = None
    expires_monotonic: float | None = None
    leases: int = 0
    pending_delete: bool = False
    error: dict[str, str] | None = None


@dataclass(frozen=True)
class MotionPreviewSubmission:
    snapshot: MotionPreviewSnapshot
    ready_cache_hit: bool
    deduplicated: bool


class MotionPreviewClipManager:
    """Own preview jobs and media entirely outside the persistent manifest."""

    def __init__(
        self,
        repository: MediaAssetRepository,
        *,
        runtime_folder: Path,
        capacity: int = 3,
        concurrency: int = 1,
        ttl_seconds: float = 900,
        maximum_ready_clips: int = 8,
        maximum_cache_bytes: int = 536_870_912,
        maximum_duration_seconds: float = 5,
        maximum_output_width: int = 960,
        maximum_output_height: int = 720,
        maximum_output_fps: int = 30,
        monotonic: Callable[[], float] = time.monotonic,
        utcnow: Callable[[], datetime] | None = None,
    ) -> None:
        if min(capacity, concurrency, maximum_ready_clips, maximum_cache_bytes) <= 0:
            raise ValueError("motion preview manager bounds must be positive")
        self.repository = repository
        self.runtime_folder = runtime_folder.resolve()
        self.capacity = capacity
        self.concurrency = concurrency
        self.ttl_seconds = ttl_seconds
        self.maximum_ready_clips = maximum_ready_clips
        self.maximum_cache_bytes = maximum_cache_bytes
        self.maximum_duration_seconds = maximum_duration_seconds
        self.maximum_output_width = maximum_output_width
        self.maximum_output_height = maximum_output_height
        self.maximum_output_fps = maximum_output_fps
        self._monotonic = monotonic
        self._utcnow = utcnow or (lambda: datetime.now(UTC))
        self._condition = Condition()
        self._jobs: dict[str, _MotionPreviewJob] = {}
        self._by_key: dict[str, str] = {}
        self._queue: deque[str] = deque()
        self._active: set[str] = set()
        self._ready_lru: OrderedDict[str, None] = OrderedDict()
        self._cache_bytes = 0
        self._workers: list[Thread] = []
        self._stopping = False
        self._accepting = True
        self.runtime_folder.mkdir(parents=True, exist_ok=True)
        self._startup_cleanup()

    def _startup_cleanup(self) -> None:
        for child in self.runtime_folder.iterdir():
            try:
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink(missing_ok=True)
            except OSError:
                logger.exception("Could not remove abandoned motion-preview path %s", child.name)

    def start(self) -> None:
        with self._condition:
            if self._workers:
                return
            self._stopping = False
            self._accepting = True
            for index in range(self.concurrency):
                worker = Thread(
                    target=self._worker,
                    name=f"glitchcraft-motion-preview-{index + 1}",
                    daemon=True,
                )
                worker.start()
                self._workers.append(worker)

    def _cache_key(
        self,
        source: VideoSourceRecord,
        payload: MotionPreviewClipRequest,
        window: MotionPreviewWindow,
    ) -> str:
        material = {
            "contractVersion": MOTION_PREVIEW_CLIP_CONTRACT_VERSION,
            "implementationVersion": MOTION_PREVIEW_IMPLEMENTATION_VERSION,
            "source": {
                "id": source.id,
                "storedName": source.stored_name,
                "fileSize": source.file_size,
                "frameRate": source.frame_rate,
                "frameCount": source.frame_count,
                "durationSeconds": source.duration_seconds,
                "width": source.width,
                "height": source.height,
            },
            "recipe": json.loads(payload.canonical_recipe_json()),
            "sourceStartFrame": window.source_start_frame,
            "sourceEndFrame": window.source_end_frame,
            "profile": {
                "maximumWidth": self.maximum_output_width,
                "maximumHeight": self.maximum_output_height,
                "maximumFps": self.maximum_output_fps,
            },
        }
        canonical = json.dumps(material, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(canonical).hexdigest()

    def submit(
        self,
        source: VideoSourceRecord,
        payload: MotionPreviewClipRequest,
        window: MotionPreviewWindow,
    ) -> MotionPreviewSubmission:
        started = self._monotonic()
        key = self._cache_key(source, payload, window)
        with self._condition:
            self._expire_locked()
            existing_id = self._by_key.get(key)
            existing = self._jobs.get(existing_id) if existing_id is not None else None
            if existing is not None and existing.state not in {
                MotionPreviewState.FAILED,
                MotionPreviewState.CANCELED,
                MotionPreviewState.EXPIRED,
            }:
                ready_hit = existing.state == MotionPreviewState.READY
                existing.cache_hit = ready_hit
                if ready_hit:
                    self._touch_ready_locked(existing.id)
                return MotionPreviewSubmission(
                    self._snapshot_locked(existing),
                    ready_cache_hit=ready_hit,
                    deduplicated=True,
                )
            if not self._accepting or self._stopping:
                raise RuntimeError("The motion preview manager is stopped.")
            if len(self._queue) >= self.capacity:
                raise QueueCapacityError("The motion preview queue is full.")
            now = self._utcnow()
            clip_id = secrets.token_urlsafe(24)
            timeline = MediaTimelineContext.from_source(
                frame_rate=source.frame_rate,
                duration_seconds=source.duration_seconds,
                total_frames=source.frame_count,
            )
            job = _MotionPreviewJob(
                id=clip_id,
                cache_key=key,
                source_id=source.id,
                recipe=payload.recipe,
                window=window,
                timeline=timeline,
                created_at=now,
                created_monotonic=started,
                updated_at=now,
            )
            self._jobs[clip_id] = job
            self._by_key[key] = clip_id
            self._queue.append(clip_id)
            self._trim_history_locked()
            self._condition.notify()
            return MotionPreviewSubmission(
                self._snapshot_locked(job),
                ready_cache_hit=False,
                deduplicated=False,
            )

    def get(self, clip_id: str) -> MotionPreviewSnapshot:
        with self._condition:
            self._expire_locked()
            job = self._jobs.get(clip_id)
            if job is None or job.state == MotionPreviewState.EXPIRED:
                raise LookupError("Unknown or expired motion preview.")
            if job.state == MotionPreviewState.READY:
                self._touch_ready_locked(job.id)
            return self._snapshot_locked(job)

    def cancel(self, clip_id: str) -> MotionPreviewSnapshot:
        with self._condition:
            self._expire_locked()
            job = self._jobs.get(clip_id)
            if job is None:
                raise LookupError("Unknown motion preview.")
            if job.state.terminal:
                raise ValueError("The motion preview is already terminal.")
            job.cancel_event.set()
            if job.state == MotionPreviewState.QUEUED:
                with suppress(ValueError):
                    self._queue.remove(job.id)
                self._transition_locked(
                    job,
                    MotionPreviewState.CANCELED,
                    "canceled",
                    job.progress,
                )
                self._by_key.pop(job.cache_key, None)
            self._condition.notify_all()
            return self._snapshot_locked(job)

    def delete(self, clip_id: str) -> None:
        with self._condition:
            job = self._jobs.get(clip_id)
            if job is None:
                raise LookupError("Unknown motion preview.")
            job.cancel_event.set()
            with suppress(ValueError):
                self._queue.remove(job.id)
            self._remove_ready_locked(job)
            self._by_key.pop(job.cache_key, None)
            self._jobs.pop(job.id, None)
            self._delete_output_locked(job)
            self._condition.notify_all()

    def invalidate_source(self, source_id: str) -> int:
        with self._condition:
            jobs = [job for job in self._jobs.values() if job.source_id == source_id]
            for job in jobs:
                job.cancel_event.set()
                with suppress(ValueError):
                    self._queue.remove(job.id)
                self._remove_ready_locked(job)
                self._by_key.pop(job.cache_key, None)
                if job.id not in self._active:
                    self._jobs.pop(job.id, None)
                    self._delete_output_locked(job)
            self._condition.notify_all()
            return len(jobs)

    @contextmanager
    def lease_media(self, clip_id: str) -> Iterator[Path]:
        with self._condition:
            self._expire_locked()
            job = self._jobs.get(clip_id)
            if (
                job is None
                or job.state != MotionPreviewState.READY
                or job.output_path is None
                or not job.output_path.is_file()
            ):
                raise LookupError("Motion preview media is not ready.")
            job.leases += 1
            self._touch_ready_locked(job.id)
            path = job.output_path
        try:
            yield path
        finally:
            with self._condition:
                job.leases = max(0, job.leases - 1)
                if job.leases == 0 and job.pending_delete:
                    self._unlink_output(job)
                self._evict_ready_locked()

    def status(self) -> dict[str, int | float | bool]:
        with self._condition:
            self._expire_locked()
            return {
                "capacity": self.capacity,
                "queued": len(self._queue),
                "concurrency": self.concurrency,
                "workers": len(self._workers),
                "active": len(self._active),
                "running": bool(self._workers) and not self._stopping,
                "readyCacheCount": len(self._ready_lru),
                "cacheBytes": self._cache_bytes,
                "cacheEntryLimit": self.maximum_ready_clips,
                "cacheByteLimit": self.maximum_cache_bytes,
                "ttlSeconds": self.ttl_seconds,
            }

    def shutdown(self, *, timeout: float = 5) -> None:
        with self._condition:
            self._accepting = False
            self._stopping = True
            for job in self._jobs.values():
                job.cancel_event.set()
                if job.state == MotionPreviewState.QUEUED:
                    self._transition_locked(
                        job,
                        MotionPreviewState.CANCELED,
                        "canceled",
                        job.progress,
                    )
            self._queue.clear()
            self._condition.notify_all()
            workers = list(self._workers)
        deadline = self._monotonic() + max(0, timeout)
        for worker in workers:
            worker.join(max(0, deadline - self._monotonic()))
        with self._condition:
            self._workers.clear()
            for job in self._jobs.values():
                self._delete_output_locked(job)
            self._jobs.clear()
            self._by_key.clear()
            self._ready_lru.clear()
            self._cache_bytes = 0

    def _worker(self) -> None:
        while True:
            with self._condition:
                while not self._queue and not self._stopping:
                    self._condition.wait()
                if self._stopping:
                    return
                clip_id = self._queue.popleft()
                job = self._jobs.get(clip_id)
                if job is None or job.cancel_event.is_set():
                    continue
                self._active.add(clip_id)
            try:
                self._run(job)
            finally:
                with self._condition:
                    self._active.discard(clip_id)
                    if job.pending_delete and job.leases == 0:
                        self._unlink_output(job)

    def _run(self, job: _MotionPreviewJob) -> None:
        intermediate = self.runtime_folder / f"{job.id}.intermediate.mp4"
        output = self.runtime_folder / f"{job.id}.mp4"
        published = False
        try:
            self._transition(job, MotionPreviewState.PREPARING, "seeking", 1)
            with self.repository.lease_video_source(job.source_id) as (_source, source_path):

                def canceled() -> bool:
                    return job.cancel_event.is_set() or self._stopping

                def frame_progress(snapshot: ClipFrameProgress) -> None:
                    with self._condition:
                        elapsed = max(0.000001, self._monotonic() - job.created_monotonic)
                        job.frames_processed = snapshot.frames_processed
                        job.current_source_frame = snapshot.current_source_frame
                        job.average_fps = snapshot.frames_processed / elapsed
                        job.current_fps = job.average_fps
                        remaining = snapshot.total_frames - snapshot.frames_processed
                        job.estimated_remaining = (
                            remaining / job.average_fps if job.average_fps > 0 else None
                        )
                        job.progress = min(
                            84,
                            5 + int(79 * snapshot.frames_processed / snapshot.total_frames),
                        )
                        job.phase = "applying_effects"
                        job.state = MotionPreviewState.PROCESSING
                        job.updated_at = self._utcnow()

                process_video_clip(
                    source_path,
                    intermediate,
                    job.recipe,
                    timeline_context=job.timeline,
                    start_frame=job.window.source_start_frame,
                    end_frame=job.window.source_end_frame,
                    maximum_width=self.maximum_output_width,
                    maximum_height=self.maximum_output_height,
                    progress_hook=frame_progress,
                    cancellation_check=canceled,
                )
                self._transition(job, MotionPreviewState.FINALIZING, "finalizing_mp4", 85)
                output_rate = min(
                    job.timeline.frame_rate,
                    Fraction(self.maximum_output_fps, 1),
                )

                def finalization_progress(snapshot: Any) -> None:
                    with self._condition:
                        job.finalization_encoded_seconds = snapshot.encoded_duration_seconds
                        if snapshot.encoded_duration_seconds is not None:
                            ratio = min(
                                1.0,
                                snapshot.encoded_duration_seconds
                                / max(job.window.duration_seconds, 0.001),
                            )
                            job.progress = 85 + int(12 * ratio)
                        job.updated_at = self._utcnow()

                finalize_motion_preview(
                    intermediate,
                    output,
                    output_frame_rate=(f"{output_rate.numerator}/{output_rate.denominator}"),
                    cancellation_check=canceled,
                    progress_hook=finalization_progress,
                )
                if canceled():
                    raise ProcessingCanceled("Motion preview processing was canceled.")
                self._transition(job, MotionPreviewState.VERIFYING, "verifying_output", 98)
                metadata = probe_video(output)
                self._verify_output(job, output, metadata, output_rate)
                size = output.stat().st_size
                with self._condition:
                    if canceled():
                        raise ProcessingCanceled("Motion preview processing was canceled.")
                    job.output_path = output
                    job.width = metadata.width
                    job.height = metadata.height
                    job.frame_rate = metadata.frame_rate
                    job.duration_seconds = metadata.duration_seconds
                    job.frame_count = metadata.frame_count
                    job.file_size = size
                    job.video_codec = metadata.video_codec
                    job.pixel_format = metadata.pixel_format
                    job.has_audio = metadata.has_audio
                    job.expires_monotonic = self._monotonic() + self.ttl_seconds
                    job.expires_at = self._utcnow() + timedelta(seconds=self.ttl_seconds)
                    self._transition_locked(
                        job,
                        MotionPreviewState.READY,
                        "ready",
                        100,
                    )
                    self._ready_lru[job.id] = None
                    self._cache_bytes += size
                    self._evict_ready_locked()
                    published = True
        except ProcessingCanceled:
            with self._condition:
                if job.id in self._jobs:
                    self._transition_locked(
                        job,
                        MotionPreviewState.CANCELED,
                        "canceled",
                        job.progress,
                    )
                    self._by_key.pop(job.cache_key, None)
        except Exception as exc:
            logger.exception("Motion preview %s failed", job.id)
            with self._condition:
                if job.id in self._jobs:
                    job.error = {
                        "code": (
                            "inexact_seek"
                            if exc.__class__.__name__ == "MotionPreviewSeekError"
                            else "motion_preview_failed"
                        ),
                        "message": (
                            str(exc)
                            if exc.__class__.__name__ == "MotionPreviewSeekError"
                            else "Motion preview processing failed."
                        ),
                    }
                    self._transition_locked(
                        job,
                        MotionPreviewState.FAILED,
                        "failed",
                        job.progress,
                    )
                    self._by_key.pop(job.cache_key, None)
        finally:
            intermediate.unlink(missing_ok=True)
            if not published:
                output.unlink(missing_ok=True)

    def _verify_output(
        self,
        job: _MotionPreviewJob,
        output: Path,
        metadata: VideoMetadata,
        expected_rate: Fraction,
    ) -> None:
        size = output.stat().st_size
        actual_rate = Fraction(metadata.frame_rate)
        tolerance = 2 / float(expected_rate)
        if (
            size <= 0
            or size > self.maximum_cache_bytes
            or output.suffix.lower() != ".mp4"
            or metadata.container not in {"mov", "mp4"}
            or metadata.video_codec != "h264"
            or metadata.pixel_format != "yuv420p"
            or metadata.has_audio
            or metadata.width > self.maximum_output_width
            or metadata.height > self.maximum_output_height
            or actual_rate > self.maximum_output_fps
            or metadata.duration_seconds <= 0
            or abs(metadata.duration_seconds - job.window.duration_seconds) > tolerance
        ):
            raise RuntimeError("The motion preview does not match the bounded output profile.")

    def _transition(
        self,
        job: _MotionPreviewJob,
        state: MotionPreviewState,
        phase: str,
        progress: int,
    ) -> None:
        with self._condition:
            self._transition_locked(job, state, phase, progress)

    def _transition_locked(
        self,
        job: _MotionPreviewJob,
        state: MotionPreviewState,
        phase: str,
        progress: int,
    ) -> None:
        job.state = state
        job.phase = phase
        job.progress = min(100, max(job.progress, progress))
        job.updated_at = self._utcnow()

    def _snapshot_locked(self, job: _MotionPreviewJob) -> MotionPreviewSnapshot:
        elapsed = max(0.0, self._monotonic() - job.created_monotonic)
        return MotionPreviewSnapshot(
            preview_clip_id=job.id,
            source_id=job.source_id,
            state=job.state,
            phase=job.phase,
            progress=job.progress,
            frames_processed=job.frames_processed,
            total_frames=job.window.frame_count,
            current_source_frame=job.current_source_frame,
            source_start_frame=job.window.source_start_frame,
            source_end_frame=job.window.source_end_frame,
            actual_start_seconds=job.window.actual_start_seconds,
            actual_end_seconds=job.window.actual_end_seconds,
            anchor_seconds=job.window.anchor_seconds,
            current_frames_per_second=job.current_fps,
            average_frames_per_second=job.average_fps,
            elapsed_seconds=elapsed,
            estimated_remaining_seconds=job.estimated_remaining,
            finalization_encoded_seconds=job.finalization_encoded_seconds,
            cache_hit=job.cache_hit,
            created_at=job.created_at,
            updated_at=job.updated_at,
            media_url=(
                f"/api/motion-preview-clips/{job.id}/media"
                if job.state == MotionPreviewState.READY
                else None
            ),
            width=job.width,
            height=job.height,
            frame_rate=job.frame_rate,
            duration_seconds=job.duration_seconds,
            frame_count=job.frame_count,
            file_size=job.file_size,
            video_codec=job.video_codec,
            pixel_format=job.pixel_format,
            has_audio=job.has_audio,
            expires_at=job.expires_at,
            recipe_version=job.recipe.schema_version,
            seed=job.recipe.seed,
            error=job.error.copy() if job.error else None,
        )

    def _touch_ready_locked(self, clip_id: str) -> None:
        if clip_id in self._ready_lru:
            self._ready_lru.move_to_end(clip_id)

    def _remove_ready_locked(self, job: _MotionPreviewJob) -> None:
        was_ready = job.id in self._ready_lru
        self._ready_lru.pop(job.id, None)
        if was_ready and job.file_size:
            self._cache_bytes = max(0, self._cache_bytes - job.file_size)

    def _delete_output_locked(self, job: _MotionPreviewJob) -> None:
        if job.leases:
            job.pending_delete = True
        else:
            self._unlink_output(job)

    @staticmethod
    def _unlink_output(job: _MotionPreviewJob) -> None:
        if job.output_path is not None:
            job.output_path.unlink(missing_ok=True)
            job.output_path = None
        job.pending_delete = False

    def _expire_locked(self) -> None:
        now = self._monotonic()
        expired = [
            job
            for job in self._jobs.values()
            if job.state == MotionPreviewState.READY
            and job.expires_monotonic is not None
            and job.expires_monotonic <= now
        ]
        for job in expired:
            self._remove_ready_locked(job)
            self._by_key.pop(job.cache_key, None)
            self._transition_locked(job, MotionPreviewState.EXPIRED, "expired", 100)
            self._delete_output_locked(job)

    def _evict_ready_locked(self) -> None:
        while (
            len(self._ready_lru) > self.maximum_ready_clips
            or self._cache_bytes > self.maximum_cache_bytes
        ):
            candidate: _MotionPreviewJob | None = None
            for clip_id in self._ready_lru:
                job = self._jobs.get(clip_id)
                if job is not None and not job.leases:
                    candidate = job
                    break
            if candidate is None:
                return
            self._remove_ready_locked(candidate)
            self._by_key.pop(candidate.cache_key, None)
            self._transition_locked(
                candidate,
                MotionPreviewState.EXPIRED,
                "expired",
                100,
            )
            self._delete_output_locked(candidate)

    def _trim_history_locked(self) -> None:
        terminal = [
            job
            for job in self._jobs.values()
            if job.state
            in {
                MotionPreviewState.FAILED,
                MotionPreviewState.CANCELED,
                MotionPreviewState.EXPIRED,
            }
            and not job.leases
        ]
        terminal.sort(key=lambda item: item.updated_at)
        for job in terminal[:-TERMINAL_HISTORY_LIMIT]:
            self._jobs.pop(job.id, None)
            self._delete_output_locked(job)

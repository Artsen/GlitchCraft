"""Bounded worker pool backed by persistent repository job records."""

from __future__ import annotations

import logging
import time
from collections import deque
from contextlib import suppress
from pathlib import Path
from threading import Condition, Thread

from glitchcraft.effects.temporal import MediaTimelineContext
from glitchcraft.errors import ProcessingCanceled, QueueCapacityError
from glitchcraft.jobs.telemetry import (
    FinalizationProgressSnapshot,
    FrameProgressSnapshot,
    RuntimeVideoTelemetryStore,
    VideoJobPhase,
    VideoJobTelemetry,
)
from glitchcraft.media.ffmpeg import finalize_video
from glitchcraft.media.probe import probe_video
from glitchcraft.media.video import process_video
from glitchcraft.storage.contracts import VideoJobState
from glitchcraft.storage.repository import MediaAssetRepository

logger = logging.getLogger(__name__)


class VideoJobManager:
    def __init__(
        self,
        repository: MediaAssetRepository,
        *,
        capacity: int = 8,
        concurrency: int = 1,
    ) -> None:
        self.repository = repository
        self.capacity = capacity
        self.concurrency = concurrency
        self._condition = Condition()
        self._queue: deque[str] = deque()
        self._queued: set[str] = set()
        self._active: set[str] = set()
        self._workers: list[Thread] = []
        self._stopping = False
        self.telemetry_store = RuntimeVideoTelemetryStore(monotonic=time.monotonic)

    def start(self) -> None:
        with self._condition:
            if self._workers:
                return
            self._stopping = False
            for index in range(self.concurrency):
                worker = Thread(
                    target=self._worker,
                    name=f"glitchcraft-video-{index + 1}",
                    daemon=True,
                )
                worker.start()
                self._workers.append(worker)
        for job in self.repository.recover_video_jobs():
            if job.state == VideoJobState.QUEUED:
                self.enqueue(job.id)

    def enqueue(self, job_id: str) -> None:
        with self._condition:
            if job_id in self._queued:
                return
            if len(self._queue) >= self.capacity:
                raise QueueCapacityError("The video processing queue is full.")
            self._queue.append(job_id)
            self._queued.add(job_id)
            self._ensure_telemetry(job_id)
            self._refresh_queue_telemetry()
            self._condition.notify()

    def cancel(self, job_id: str) -> None:
        current = self.repository.request_video_job_cancellation(job_id)
        with self._condition:
            with suppress(ValueError):
                self._queue.remove(job_id)
            self._queued.discard(job_id)
            self._refresh_queue_telemetry()
        if current.state == VideoJobState.CANCELED:
            self._ensure_telemetry(job_id)
            summary = self.telemetry_store.finish(job_id, VideoJobPhase.CANCELED)
            self.repository.update_video_job(
                job_id,
                phase=VideoJobPhase.CANCELED,
                timing_summary=summary,
                last_frames_processed=summary.frames_processed,
            )

    def shutdown(self, *, timeout: float = 5) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
            workers = list(self._workers)
        for worker in workers:
            worker.join(timeout)
        with self._condition:
            self._workers.clear()
            self._refresh_queue_telemetry()

    def status(self) -> dict[str, int]:
        with self._condition:
            return {
                "capacity": self.capacity,
                "queued": len(self._queue),
                "concurrency": self.concurrency,
                "workers": len(self._workers),
                "active": len(self._active),
            }

    def telemetry(self, job_id: str) -> VideoJobTelemetry:
        self._ensure_telemetry(job_id)
        snapshot = self.telemetry_store.snapshot(job_id)
        if snapshot is None:
            raise RuntimeError("Video job telemetry could not be initialized.")
        return snapshot

    def _ensure_telemetry(self, job_id: str) -> None:
        if self.telemetry_store.snapshot(job_id) is not None:
            return
        job = self.repository.get_video_job(job_id)
        source = self.repository.get_video_source(job.source_id)
        self.telemetry_store.create(
            job.id,
            phase=job.phase,
            progress=job.progress,
            enabled_effect_types=(
                effect.type.value for effect in job.recipe.effects if effect.enabled
            ),
            audio_mode=job.audio_mode.value,
            attempt=job.attempt,
            recovered_after_restart=job.recovered_after_restart,
            source_frame_rate=source.frame_rate,
            source_duration_seconds=source.duration_seconds,
            frames_processed=job.last_frames_processed,
            total_frames=job.last_total_frames or source.frame_count,
            timing_summary=job.timing_summary,
        )

    def _refresh_queue_telemetry(self) -> None:
        self.telemetry_store.set_queue(
            self._queue,
            active_workers=len(self._active),
            worker_concurrency=self.concurrency,
            queue_capacity=self.capacity,
        )

    def _worker(self) -> None:
        while True:
            with self._condition:
                while not self._queue and not self._stopping:
                    self._condition.wait()
                if self._stopping:
                    return
                job_id = self._queue.popleft()
                self._queued.discard(job_id)
                self._active.add(job_id)
                self._refresh_queue_telemetry()
            try:
                self._run(job_id)
            finally:
                with self._condition:
                    self._active.discard(job_id)
                    self._refresh_queue_telemetry()

    def _run(self, job_id: str) -> None:
        intermediate: Path | None = None
        staged_output: Path | None = None
        try:
            job = self.repository.get_video_job(job_id)
            if job.state != VideoJobState.QUEUED:
                return
            self._ensure_telemetry(job_id)
            job = self.repository.update_video_job(
                job_id,
                state=VideoJobState.PREPARING,
                phase=VideoJobPhase.PREPARING_SOURCE,
                progress=1,
                stage="preparing",
                increment_attempt=not job.recovered_after_restart,
            )
            self.telemetry_store.transition(
                job_id,
                VideoJobPhase.PREPARING_SOURCE,
                progress=1,
                attempt=job.attempt,
            )
            with self.repository.lease_video_source(job.source_id) as (source, source_path):
                intermediate = self.repository.new_video_job_temporary_path(job_id, ".mp4")
                staged_output = self.repository.new_video_job_temporary_path(job_id, ".mp4")

                def canceled() -> bool:
                    return self.repository.get_video_job(job_id).cancellation_requested

                self.repository.update_video_job(
                    job_id,
                    state=VideoJobState.PROCESSING,
                    phase=VideoJobPhase.APPLYING_EFFECTS,
                    progress=5,
                    stage="processing",
                )
                self.telemetry_store.transition(job_id, VideoJobPhase.APPLYING_EFFECTS, progress=5)

                def progress(snapshot: FrameProgressSnapshot) -> None:
                    if not self.telemetry_store.update_frames(job_id, snapshot):
                        return
                    runtime = self.telemetry_store.snapshot(job_id)
                    if runtime is None:
                        return
                    current = self.repository.get_video_job(job_id)
                    if runtime.progress >= current.progress + 10:
                        self.repository.update_video_job(
                            job_id,
                            progress=runtime.progress,
                            last_frames_processed=snapshot.frames_processed,
                            last_total_frames=snapshot.total_frames,
                        )

                process_video(
                    source_path,
                    intermediate,
                    job.recipe,
                    progress_hook=progress,
                    cancellation_check=canceled,
                    timeline_context=MediaTimelineContext.from_source(
                        frame_rate=source.frame_rate,
                        duration_seconds=source.duration_seconds,
                        total_frames=source.frame_count,
                    ),
                )
                self.repository.update_video_job(
                    job_id,
                    state=VideoJobState.MUXING,
                    phase=VideoJobPhase.FINALIZING_OUTPUT,
                    progress=90,
                    stage="muxing",
                )
                self.telemetry_store.transition(
                    job_id, VideoJobPhase.FINALIZING_OUTPUT, progress=90
                )

                def finalization_progress(snapshot: FinalizationProgressSnapshot) -> None:
                    self.telemetry_store.update_finalization(job_id, snapshot)

                finalize_video(
                    intermediate,
                    source_path,
                    staged_output,
                    preserve_audio=job.audio_mode.value == "preserve" and source.has_audio,
                    cancellation_check=canceled,
                    progress_hook=finalization_progress,
                )
                self.repository.update_video_job(
                    job_id,
                    phase=VideoJobPhase.VERIFYING_OUTPUT,
                    progress=98,
                    stage="muxing",
                )
                self.telemetry_store.transition(job_id, VideoJobPhase.VERIFYING_OUTPUT, progress=98)
                metadata = probe_video(staged_output)
                expected_audio = job.audio_mode.value == "preserve" and source.has_audio
                if (
                    metadata.video_codec != "h264"
                    or metadata.pixel_format != "yuv420p"
                    or metadata.has_audio != expected_audio
                    or (metadata.has_audio and metadata.audio_codec != "aac")
                ):
                    raise RuntimeError("The finalized video does not match the output profile.")
                self.repository.update_video_job(
                    job_id,
                    phase=VideoJobPhase.SAVING_OUTPUT,
                    progress=99,
                    stage="muxing",
                )
                self.telemetry_store.transition(job_id, VideoJobPhase.SAVING_OUTPUT, progress=99)
                runtime = self.telemetry_store.snapshot(job_id)
                output_size = staged_output.stat().st_size
                summary = self.telemetry_store.finish(
                    job_id,
                    VideoJobPhase.COMPLETED,
                    output_bytes=output_size,
                )
                self.repository.complete_video_job(
                    job_id=job_id,
                    staged_path=staged_output,
                    file_name=f"glitchcraft-{job_id}.mp4",
                    width=metadata.width,
                    height=metadata.height,
                    duration_seconds=metadata.duration_seconds,
                    frame_rate=metadata.frame_rate,
                    has_audio=metadata.has_audio,
                    file_size=output_size,
                    timing_summary=summary,
                    last_frames_processed=(
                        runtime.frames_processed if runtime is not None else None
                    ),
                    last_total_frames=runtime.total_frames if runtime is not None else None,
                )
                staged_output = None
        except ProcessingCanceled:
            current = self.repository.get_video_job(job_id)
            if not current.state.terminal:
                self._ensure_telemetry(job_id)
                summary = self.telemetry_store.finish(job_id, VideoJobPhase.CANCELED)
                self.repository.update_video_job(
                    job_id,
                    state=VideoJobState.CANCELED,
                    phase=VideoJobPhase.CANCELED,
                    stage="canceled",
                    cancellation_requested=True,
                    timing_summary=summary,
                    last_frames_processed=summary.frames_processed,
                )
        except Exception:
            logger.exception("Persistent video job %s failed", job_id)
            try:
                current = self.repository.get_video_job(job_id)
                if not current.state.terminal:
                    self._ensure_telemetry(job_id)
                    runtime = self.telemetry_store.snapshot(job_id)
                    if runtime is not None and runtime.phase.terminal:
                        self.telemetry_store.transition(
                            job_id,
                            current.phase,
                            progress=current.progress,
                        )
                    summary = self.telemetry_store.finish(
                        job_id,
                        VideoJobPhase.FAILED,
                        error_code="video_processing_failed",
                    )
                    self.repository.update_video_job(
                        job_id,
                        state=VideoJobState.FAILED,
                        phase=VideoJobPhase.FAILED,
                        stage="failed",
                        error_code="video_processing_failed",
                        error_message="Video processing failed.",
                        timing_summary=summary,
                        last_frames_processed=summary.frames_processed,
                    )
            except Exception:
                logger.exception("Could not persist failure for video job %s", job_id)
        finally:
            job_folder = intermediate.parent if intermediate is not None else None
            if intermediate is not None:
                intermediate.unlink(missing_ok=True)
            if staged_output is not None:
                staged_output.unlink(missing_ok=True)
            if job_folder is not None:
                with suppress(OSError):
                    job_folder.rmdir()

"""Bounded worker pool backed by persistent repository job records."""

from __future__ import annotations

import logging
from collections import deque
from contextlib import suppress
from pathlib import Path
from threading import Condition, Thread

from glitchcraft.errors import ProcessingCanceled, QueueCapacityError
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
            self._condition.notify()

    def cancel(self, job_id: str) -> None:
        self.repository.request_video_job_cancellation(job_id)
        with self._condition:
            with suppress(ValueError):
                self._queue.remove(job_id)
            self._queued.discard(job_id)

    def shutdown(self, *, timeout: float = 5) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
            workers = list(self._workers)
        for worker in workers:
            worker.join(timeout)
        with self._condition:
            self._workers.clear()

    def status(self) -> dict[str, int]:
        with self._condition:
            return {
                "capacity": self.capacity,
                "queued": len(self._queue),
                "concurrency": self.concurrency,
                "workers": len(self._workers),
                "active": len(self._active),
            }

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
            try:
                self._run(job_id)
            finally:
                with self._condition:
                    self._active.discard(job_id)

    def _run(self, job_id: str) -> None:
        intermediate: Path | None = None
        staged_output: Path | None = None
        try:
            job = self.repository.get_video_job(job_id)
            if job.state != VideoJobState.QUEUED:
                return
            job = self.repository.update_video_job(
                job_id,
                state=VideoJobState.PREPARING,
                stage="preparing",
                increment_attempt=not job.recovered_after_restart,
            )
            with self.repository.lease_video_source(job.source_id) as (source, source_path):
                intermediate = self.repository.new_video_job_temporary_path(job_id, ".mp4")
                staged_output = self.repository.new_video_job_temporary_path(job_id, ".mp4")

                def canceled() -> bool:
                    return self.repository.get_video_job(job_id).cancellation_requested

                self.repository.update_video_job(
                    job_id,
                    state=VideoJobState.PROCESSING,
                    progress=5,
                    stage="processing",
                )

                def progress(done: int, total: int) -> None:
                    percent = min(89, max(5, int(done * 84 / total) + 5)) if total else 5
                    current = self.repository.get_video_job(job_id)
                    if percent >= current.progress + 10:
                        self.repository.update_video_job(job_id, progress=percent)

                process_video(
                    source_path,
                    intermediate,
                    job.recipe,
                    progress_hook=progress,
                    cancellation_check=canceled,
                )
                self.repository.update_video_job(
                    job_id,
                    state=VideoJobState.MUXING,
                    progress=90,
                    stage="muxing",
                )
                finalize_video(
                    intermediate,
                    source_path,
                    staged_output,
                    preserve_audio=job.audio_mode.value == "preserve" and source.has_audio,
                    cancellation_check=canceled,
                )
                metadata = probe_video(staged_output)
                expected_audio = job.audio_mode.value == "preserve" and source.has_audio
                if (
                    metadata.video_codec != "h264"
                    or metadata.pixel_format != "yuv420p"
                    or metadata.has_audio != expected_audio
                    or (metadata.has_audio and metadata.audio_codec != "aac")
                ):
                    raise RuntimeError("The finalized video does not match the output profile.")
                self.repository.complete_video_job(
                    job_id=job_id,
                    staged_path=staged_output,
                    file_name=f"glitchcraft-{job_id}.mp4",
                    width=metadata.width,
                    height=metadata.height,
                    duration_seconds=metadata.duration_seconds,
                    frame_rate=metadata.frame_rate,
                    has_audio=metadata.has_audio,
                    file_size=staged_output.stat().st_size,
                )
                staged_output = None
        except ProcessingCanceled:
            current = self.repository.get_video_job(job_id)
            if not current.state.terminal:
                self.repository.update_video_job(
                    job_id,
                    state=VideoJobState.CANCELED,
                    stage="canceled",
                    cancellation_requested=True,
                )
        except Exception:
            logger.exception("Persistent video job %s failed", job_id)
            try:
                current = self.repository.get_video_job(job_id)
                if not current.state.terminal:
                    self.repository.update_video_job(
                        job_id,
                        state=VideoJobState.FAILED,
                        stage="failed",
                        error_code="video_processing_failed",
                        error_message="Video processing failed.",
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

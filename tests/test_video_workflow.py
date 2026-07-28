from __future__ import annotations

import json
import shutil
import subprocess
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from flask import Flask
from pydantic import ValidationError

from glitchcraft.contracts.effects import Recipe, RecipeV2
from glitchcraft.errors import (
    ExternalToolError,
    MediaReadError,
    ProcessingCanceled,
    QueueCapacityError,
)
from glitchcraft.jobs.contracts import VideoJobRequest, VideoPreviewRequest
from glitchcraft.jobs.manager import VideoJobManager
from glitchcraft.jobs.telemetry import FrameProgressSnapshot, VideoJobPhase
from glitchcraft.media.ffmpeg import finalize_video, reencode_for_browser
from glitchcraft.media.probe import VideoMetadata, probe_video
from glitchcraft.media.video import create_video_preview_at, process_video
from glitchcraft.storage.contracts import (
    AudioMode,
    ManifestDocument,
    VideoJobRecord,
    VideoJobState,
    VideoOutputRecord,
    VideoSourceRecord,
    validate_job_transition,
)
from glitchcraft.storage.errors import (
    AssetConflictError,
    AssetNotFoundError,
    ManifestWriteError,
)
from glitchcraft.storage.manifest import load_manifest_versioned
from glitchcraft.storage.repository import MediaAssetRepository
from glitchcraft.web.streaming import stream_path


def metadata(*, audio: bool = True) -> VideoMetadata:
    return VideoMetadata(
        container="mp4",
        width=16,
        height=12,
        duration_seconds=2.5,
        frame_rate="30/1",
        frame_count=75,
        video_codec="h264",
        pixel_format="yuv420p",
        has_audio=audio,
        audio_codec="aac" if audio else None,
    )


def repository(tmp_path: Path) -> MediaAssetRepository:
    return MediaAssetRepository(
        tmp_path / "data",
        tmp_path / "data" / "manifest.json",
        tmp_path / "data" / "temporary",
    )


def add_video(repo: MediaAssetRepository, tmp_path: Path):
    staged = repo.new_temporary_path(".mp4")
    staged.write_bytes(b"source-video")
    info = metadata()
    return repo.create_video_source(
        staged_path=staged,
        extension="mp4",
        original_name="clip.mp4",
        container="mp4",
        mime_type="video/mp4",
        width=info.width,
        height=info.height,
        duration_seconds=info.duration_seconds,
        frame_rate=info.frame_rate,
        frame_count=info.frame_count,
        video_codec=info.video_codec,
        has_audio=info.has_audio,
        audio_codec=info.audio_codec,
        file_size=len(b"source-video"),
        seed=7,
        pixel_format=info.pixel_format,
    )


def test_video_contracts_are_strict_and_transitions_are_explicit() -> None:
    source = VideoSourceRecord(
        id="abcdefghijklmnop",
        originalName="clip.mp4",
        storedName="sources/videos/abcdefghijklmnop.mp4",
        container="mp4",
        mimeType="video/mp4",
        width=16,
        height=12,
        durationSeconds=2.5,
        frameRate="30000/1001",
        frameCount=75,
        videoCodec="h264",
        hasAudio=True,
        audioCodec="aac",
        fileSize=10,
        seed=1,
        pixelFormat="yuv420p",
        createdAt="2026-07-26T03:00:00Z",
    )
    assert source.frame_rate == "30000/1001"
    with pytest.raises(ValidationError):
        source.model_copy(update={"audio_codec": None}).model_validate(
            source.model_copy(update={"audio_codec": None}).model_dump()
        )
    with pytest.raises(ValidationError):
        VideoSourceRecord.model_validate(
            source.model_dump() | {"stored_name": "sources/videos/../clip.mp4"}
        )
    with pytest.raises(ValidationError):
        VideoSourceRecord.model_validate(source.model_dump() | {"frame_rate": "0/1"})
    for changes in (
        {"frame_rate": "30"},
        {"frame_rate": "fast/1"},
        {"frame_rate": "300/1"},
        {"duration_seconds": float("inf")},
        {"stored_name": "sources/images/clip.mp4"},
        {"mime_type": "video/quicktime"},
        {"stored_name": "sources/videos/clip.mov"},
    ):
        with pytest.raises(ValidationError):
            VideoSourceRecord.model_validate(source.model_dump() | changes)
    with pytest.raises(ValueError):
        validate_job_transition(VideoJobState.QUEUED, VideoJobState.COMPLETED)
    validate_job_transition(VideoJobState.QUEUED, VideoJobState.PREPARING)
    assert VideoJobState.COMPLETED.terminal
    assert not VideoJobState.PROCESSING.terminal

    request = VideoJobRequest.model_validate(
        {"recipe": {"schemaVersion": 1, "seed": 2, "effects": []}}
    )
    assert request.audio_mode == AudioMode.PRESERVE
    with pytest.raises(ValidationError):
        VideoPreviewRequest.model_validate(
            {
                "recipe": {"schemaVersion": 1, "seed": 2, "effects": []},
                "timestampSeconds": float("inf"),
            }
        )


def test_video_output_job_and_manifest_consistency_contracts() -> None:
    base_output = {
        "id": "qrstuvwxyzABCDEF",
        "kind": "video",
        "sourceId": "abcdefghijklmnop",
        "jobId": "jobidentifier1234",
        "fileName": "result.mp4",
        "storedName": "outputs/videos/qrstuvwxyzABCDEF.mp4",
        "mimeType": "video/mp4",
        "width": 16,
        "height": 12,
        "durationSeconds": 2.5,
        "frameRate": "30/1",
        "videoCodec": "h264",
        "pixelFormat": "yuv420p",
        "audioMode": "remove",
        "hasAudio": False,
        "audioCodec": None,
        "fileSize": 10,
        "recipe": {"schemaVersion": 1, "seed": 7, "effects": []},
        "createdAt": "2026-07-26T03:00:00Z",
    }
    output = VideoOutputRecord.model_validate(base_output)
    assert output.seed == 7
    for changes in (
        {"storedName": "outputs/images/result.mp4"},
        {"durationSeconds": float("inf")},
        {"hasAudio": True},
        {"audioMode": "remove", "hasAudio": True, "audioCodec": "aac"},
    ):
        with pytest.raises(ValidationError):
            VideoOutputRecord.model_validate(base_output | changes)

    now = "2026-07-26T03:00:00Z"
    base_job = {
        "id": "jobidentifier1234",
        "sourceId": "abcdefghijklmnop",
        "recipe": {"schemaVersion": 1, "seed": 7, "effects": []},
        "state": "queued",
        "progress": 0,
        "stage": "queued",
        "createdAt": now,
        "updatedAt": now,
    }
    compatible_v2_job = VideoJobRecord.model_validate(base_job)
    assert compatible_v2_job.phase == VideoJobPhase.WAITING
    assert compatible_v2_job.milestones == ()
    assert compatible_v2_job.timing_summary is None
    legacy_completed = VideoJobRecord.model_validate(
        base_job
        | {
            "state": "completed",
            "progress": 100,
            "outputId": "qrstuvwxyzABCDEF",
            "completedAt": now,
        }
    )
    assert legacy_completed.phase == VideoJobPhase.COMPLETED
    for changes in (
        {"state": "completed", "progress": 99, "completedAt": now},
        {"state": "canceled", "outputId": "qrstuvwxyzABCDEF", "completedAt": now},
        {"state": "failed", "completedAt": now},
        {"errorCode": "wrong", "errorMessage": "wrong"},
        {"lastFramesProcessed": 5, "lastTotalFrames": 4},
        {"milestones": [{"phase": "waiting", "timestamp": now, "progress": 0}] * 33},
    ):
        with pytest.raises(ValidationError):
            VideoJobRecord.model_validate(base_job | changes)

    with pytest.raises(ValidationError):
        ManifestDocument.model_validate(
            {
                "schemaVersion": 2,
                "sources": {},
                "outputs": {},
                "jobs": {"wrong": base_job},
            }
        )


def test_manifest_v1_migration_is_validated_and_non_destructive(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps({"schemaVersion": 1, "sources": {}, "outputs": {}}),
        encoding="utf-8",
    )
    loaded = load_manifest_versioned(path)
    assert loaded.migrated
    assert loaded.source_schema_version == 1
    assert loaded.document.schema_version == 2

    data = tmp_path / "managed"
    data.mkdir()
    (data / "manifest.json").write_bytes(path.read_bytes())
    repo = MediaAssetRepository(data, data / "manifest.json", data / "temporary")
    assert repo.last_report.state == "migrated"
    assert repo.last_report.migrated_from_schema_version == 1
    assert list(repo.recovery_folder.glob("manifest-v1-*.json"))
    assert json.loads((data / "manifest.json").read_text())["schemaVersion"] == 2


def test_video_repository_lifecycle_and_restart_recovery(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    source = add_video(repo, tmp_path)
    assert repo.get_video_source(source.id) == source
    assert repo.list_video_sources() == [source]
    with repo.lease_video_source(source.id) as (leased, path):
        assert leased.id == source.id
        assert path.read_bytes() == b"source-video"

    recipe = Recipe(seed=source.seed)
    job = repo.create_video_job(source_id=source.id, recipe=recipe, audio_mode=AudioMode.PRESERVE)
    assert repo.get_video_job(job.id).state == VideoJobState.QUEUED
    preparing = repo.update_video_job(
        job.id,
        state=VideoJobState.PREPARING,
        stage="preparing",
        increment_attempt=True,
    )
    assert preparing.started_at is not None
    repo.update_video_job(job.id, state=VideoJobState.PROCESSING, stage="processing")
    repo.update_video_job(job.id, state=VideoJobState.MUXING, progress=95, stage="muxing")
    staged = repo.new_temporary_path(".mp4")
    staged.write_bytes(b"finished-video")
    output = repo.complete_video_job(
        job_id=job.id,
        staged_path=staged,
        file_name="finished.mp4",
        width=16,
        height=12,
        duration_seconds=2.5,
        frame_rate="30/1",
        has_audio=True,
        file_size=len(b"finished-video"),
    )
    assert isinstance(repo.get_video_output(output.id), VideoOutputRecord)
    assert repo.list_video_outputs() == [output]
    assert repo.get_video_job(job.id).state == VideoJobState.COMPLETED
    with repo.lease_video_output(output.id) as (_, path):
        assert path.read_bytes() == b"finished-video"

    queued = repo.create_video_job(source_id=source.id, recipe=recipe, audio_mode=AudioMode.REMOVE)
    canceled = repo.request_video_job_cancellation(queued.id)
    assert canceled.state == VideoJobState.CANCELED
    assert repo.request_video_job_cancellation(queued.id) == canceled
    with pytest.raises(AssetNotFoundError):
        repo.get_video_job("missing-video-job")
    with pytest.raises(AssetConflictError):
        repo.complete_video_job(
            job_id=queued.id,
            staged_path=repo.new_temporary_path(".mp4"),
            file_name="bad.mp4",
            width=1,
            height=1,
            duration_seconds=1,
            frame_rate="1/1",
            has_audio=False,
            file_size=1,
        )
    status = repo.status()
    assert status["videoSourceCount"] == 1
    assert status["videoOutputCount"] == 1
    assert status["videoJobCount"] == 2

    interrupted = repo.create_video_job(
        source_id=source.id, recipe=recipe, audio_mode=AudioMode.REMOVE
    )
    repo.update_video_job(interrupted.id, state=VideoJobState.PREPARING, stage="preparing")
    restarted = MediaAssetRepository(
        repo.data_root,
        repo.manifest_path,
        repo.temporary_folder,
    )
    recovered = {item.id: item for item in restarted.recover_video_jobs()}
    assert recovered[interrupted.id].state == VideoJobState.QUEUED
    assert recovered[interrupted.id].recovered_after_restart

    with pytest.raises(AssetConflictError):
        restarted.delete_video_source(source.id, cascade=False)
    restarted.request_video_job_cancellation(interrupted.id)
    restarted.delete_video_output(output.id)
    with pytest.raises(AssetNotFoundError):
        restarted.get_video_output(output.id)
    deleted_outputs, deleted_jobs = restarted.delete_video_source(source.id, cascade=True)
    assert deleted_outputs == 0
    assert deleted_jobs == 3


def test_probe_adapter_success_and_controlled_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload: dict[str, Any] = {
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 16,
                "height": 12,
                "duration": "2.5",
                "avg_frame_rate": "30000/1001",
                "nb_frames": "75",
                "pix_fmt": "yuv420p",
                "tags": {},
            },
            {"codec_type": "audio", "codec_name": "aac"},
        ],
        "format": {"format_name": "mov,mp4", "duration": "2.5"},
    }
    monkeypatch.setattr(
        "glitchcraft.media.probe.subprocess.run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess([], 0, json.dumps(payload), ""),
    )
    result = probe_video(tmp_path / "clip.mp4")
    assert result.has_audio and result.frame_rate == "30000/1001"

    payload["streams"][0]["tags"] = {"rotate": "90"}
    with pytest.raises(MediaReadError):
        probe_video(tmp_path / "rotated.mp4")
    payload["streams"][0]["tags"] = {}
    payload["streams"][0]["avg_frame_rate"] = "0/0"
    with pytest.raises(MediaReadError):
        probe_video(tmp_path / "invalid-rate.mp4")
    monkeypatch.setattr(
        "glitchcraft.media.probe.subprocess.run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(FileNotFoundError()),
    )
    with pytest.raises(ExternalToolError):
        probe_video(tmp_path / "clip.mp4")
    monkeypatch.setattr(
        "glitchcraft.media.probe.subprocess.run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired("ffprobe", 1)),
    )
    with pytest.raises(MediaReadError):
        probe_video(tmp_path / "clip.mp4")


class FakeProcess:
    def __init__(self, returncode: int = 0) -> None:
        self.returncode: int | None = None
        self.final_returncode = returncode
        self.polls = 0
        self.terminated = False

    def poll(self) -> int | None:
        self.polls += 1
        if self.polls > 1 and not self.terminated:
            self.returncode = self.final_returncode
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -1

    def kill(self) -> None:
        self.returncode = -9

    def wait(self, timeout: float) -> int:
        assert timeout == 3
        return self.returncode or 0


class SlowTerminateProcess(FakeProcess):
    def wait(self, timeout: float) -> int:
        raise subprocess.TimeoutExpired("ffmpeg", timeout)


def test_finalizer_success_failure_and_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    intermediate = tmp_path / "intermediate.mp4"
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    intermediate.write_bytes(b"x")
    source.write_bytes(b"x")
    monkeypatch.setattr("glitchcraft.media.ffmpeg.time.sleep", lambda _value: None)
    monkeypatch.setattr(
        "glitchcraft.media.ffmpeg.subprocess.Popen",
        lambda *_args, **_kwargs: FakeProcess(),
    )
    finalize_video(
        intermediate,
        source,
        output,
        preserve_audio=True,
        cancellation_check=lambda: False,
    )
    monkeypatch.setattr(
        "glitchcraft.media.ffmpeg.subprocess.Popen",
        lambda *_args, **_kwargs: FakeProcess(1),
    )
    with pytest.raises(ExternalToolError):
        finalize_video(
            intermediate,
            source,
            output,
            preserve_audio=False,
            cancellation_check=lambda: False,
        )
    monkeypatch.setattr(
        "glitchcraft.media.ffmpeg.subprocess.Popen",
        lambda *_args, **_kwargs: FakeProcess(),
    )
    with pytest.raises(ProcessingCanceled):
        finalize_video(
            intermediate,
            source,
            output,
            preserve_audio=False,
            cancellation_check=lambda: True,
        )
    monkeypatch.setattr(
        "glitchcraft.media.ffmpeg.subprocess.Popen",
        lambda *_args, **_kwargs: SlowTerminateProcess(),
    )
    with pytest.raises(ProcessingCanceled):
        finalize_video(
            intermediate,
            source,
            output,
            preserve_audio=False,
            cancellation_check=lambda: True,
        )
    monkeypatch.setattr(
        "glitchcraft.media.ffmpeg.subprocess.Popen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("missing")),
    )
    with pytest.raises(ExternalToolError):
        finalize_video(
            intermediate,
            source,
            output,
            preserve_audio=False,
            cancellation_check=lambda: False,
        )


def test_legacy_reencoder_success_and_controlled_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    temporary = tmp_path / "source_h264.mp4"

    def succeed(*_args, **_kwargs):
        temporary.write_bytes(b"encoded")
        return subprocess.CompletedProcess([], 0)

    monkeypatch.setattr("glitchcraft.media.ffmpeg.subprocess.run", succeed)
    reencode_for_browser(source)
    assert source.read_bytes() == b"encoded"
    monkeypatch.setattr(
        "glitchcraft.media.ffmpeg.subprocess.run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            subprocess.CalledProcessError(1, ["ffmpeg"])
        ),
    )
    with pytest.raises(ExternalToolError):
        reencode_for_browser(source)
    assert not temporary.exists()


class TimestampCapture:
    def __init__(self) -> None:
        self.position = 0.0

    def isOpened(self) -> bool:
        return True

    def set(self, _property: int, value: float) -> bool:
        self.position = value
        return True

    def read(self):
        return True, np.zeros((2, 3, 3), dtype=np.uint8)

    def get(self, property_id: int) -> float:
        if property_id == 1:
            return 19
        return 10

    def release(self) -> None:
        pass


def test_timestamp_preview_seeks_and_uses_actual_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = TimestampCapture()
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoCapture", lambda _path: capture)
    output = tmp_path / "preview.png"
    frame_index = create_video_preview_at(
        tmp_path / "source.mp4",
        output,
        Recipe(seed=1),
        timestamp_seconds=1.5,
    )
    assert capture.position == 1500
    assert frame_index == 18
    assert output.is_file()


def test_manager_processes_and_cancels_persistent_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = repository(tmp_path)
    source = add_video(repo, tmp_path)
    job = repo.create_video_job(
        source_id=source.id, recipe=Recipe(seed=7), audio_mode=AudioMode.REMOVE
    )

    def fake_process(_source, destination, _recipe, **kwargs):
        assert not kwargs["cancellation_check"]()
        kwargs["progress_hook"](
            FrameProgressSnapshot(
                frames_processed=1,
                total_frames=1,
                current_frame_index=0,
                source_frame_rate=30,
                processed_duration_seconds=1 / 30,
            )
        )
        destination.write_bytes(b"intermediate")

    def fake_finalize(_intermediate, _source, destination, **_kwargs):
        destination.write_bytes(b"final")

    monkeypatch.setattr("glitchcraft.jobs.manager.process_video", fake_process)
    monkeypatch.setattr("glitchcraft.jobs.manager.finalize_video", fake_finalize)
    monkeypatch.setattr("glitchcraft.jobs.manager.probe_video", lambda _path: metadata(audio=False))
    manager = VideoJobManager(repo, capacity=1)
    manager._run(job.id)
    assert repo.get_video_job(job.id).state == VideoJobState.COMPLETED

    invalid_profile = repo.create_video_job(
        source_id=source.id, recipe=Recipe(seed=7), audio_mode=AudioMode.REMOVE
    )
    monkeypatch.setattr(
        "glitchcraft.jobs.manager.probe_video",
        lambda _path: metadata(audio=True),
    )
    manager._run(invalid_profile.id)
    assert repo.get_video_job(invalid_profile.id).state == VideoJobState.FAILED

    queued = repo.create_video_job(
        source_id=source.id, recipe=Recipe(seed=7), audio_mode=AudioMode.REMOVE
    )
    manager.enqueue(queued.id)
    manager.cancel(queued.id)
    assert repo.get_video_job(queued.id).state == VideoJobState.CANCELED
    assert manager.status()["queued"] == 0


def test_frame_processing_cancels_before_opening_media(tmp_path: Path) -> None:
    with pytest.raises(ProcessingCanceled):
        process_video(
            tmp_path / "missing.mp4",
            tmp_path / "output.mp4",
            Recipe(seed=1),
            cancellation_check=lambda: True,
        )


def test_manager_queue_threads_and_failure_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = repository(tmp_path)
    source = add_video(repo, tmp_path)
    first = repo.create_video_job(
        source_id=source.id, recipe=Recipe(seed=7), audio_mode=AudioMode.REMOVE
    )
    second = repo.create_video_job(
        source_id=source.id, recipe=Recipe(seed=7), audio_mode=AudioMode.REMOVE
    )
    manager = VideoJobManager(repo, capacity=1)
    manager.enqueue(first.id)
    manager.enqueue(first.id)
    with pytest.raises(QueueCapacityError):
        manager.enqueue(second.id)
    manager.cancel(first.id)
    manager.cancel(first.id)

    failing = repo.create_video_job(
        source_id=source.id, recipe=Recipe(seed=7), audio_mode=AudioMode.REMOVE
    )
    monkeypatch.setattr(
        "glitchcraft.jobs.manager.process_video",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("decode failed")),
    )
    manager._run(failing.id)
    failed = repo.get_video_job(failing.id)
    assert failed.state == VideoJobState.FAILED
    assert failed.error_code == "video_processing_failed"
    assert failed.phase == VideoJobPhase.FAILED
    assert failed.timing_summary is not None
    assert failed.timing_summary.error_code == "video_processing_failed"
    manager._run(failing.id)

    canceled = repo.create_video_job(
        source_id=source.id, recipe=Recipe(seed=7), audio_mode=AudioMode.REMOVE
    )
    monkeypatch.setattr(
        "glitchcraft.jobs.manager.process_video",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ProcessingCanceled("canceled")),
    )
    manager._run(canceled.id)
    canceled_record = repo.get_video_job(canceled.id)
    assert canceled_record.state == VideoJobState.CANCELED
    assert canceled_record.timing_summary is not None

    threaded = VideoJobManager(repo)
    threaded.start()
    threaded.start()
    assert threaded.status()["workers"] == 1
    threaded.shutdown()
    assert threaded.status()["workers"] == 0

    direct = VideoJobManager(repo)
    direct._queue.append("synthetic")
    called: list[str] = []

    def stop_after_run(job_id: str) -> None:
        called.append(job_id)
        direct._stopping = True

    monkeypatch.setattr(direct, "_run", stop_after_run)
    direct._worker()
    assert called == ["synthetic"]


def test_manager_queue_telemetry_repositions_after_cancellation(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    source = add_video(repo, tmp_path)
    first = repo.create_video_job(
        source_id=source.id, recipe=Recipe(seed=1), audio_mode=AudioMode.REMOVE
    )
    second = repo.create_video_job(
        source_id=source.id, recipe=Recipe(seed=2), audio_mode=AudioMode.REMOVE
    )
    manager = VideoJobManager(repo, capacity=4, concurrency=2)
    manager.enqueue(first.id)
    manager.enqueue(second.id)
    assert manager.telemetry(first.id).queue_position == 1
    assert manager.telemetry(second.id).jobs_ahead == 1
    assert manager.telemetry(second.id).worker_concurrency == 2
    manager.cancel(first.id)
    assert manager.telemetry(second.id).queue_position == 1
    assert manager.telemetry(second.id).jobs_ahead == 0


def test_restart_recovery_cancellation_attempt_limit_and_queued(
    tmp_path: Path,
) -> None:
    repo = MediaAssetRepository(
        tmp_path / "data",
        tmp_path / "data" / "manifest.json",
        tmp_path / "data" / "temporary",
        video_job_maximum_attempts=1,
    )
    source = add_video(repo, tmp_path)
    queued = repo.create_video_job(
        source_id=source.id, recipe=Recipe(seed=7), audio_mode=AudioMode.REMOVE
    )
    assert repo.recover_video_jobs()[0].id == queued.id

    active = repo.create_video_job(
        source_id=source.id, recipe=Recipe(seed=7), audio_mode=AudioMode.REMOVE
    )
    repo.update_video_job(
        active.id,
        state=VideoJobState.PREPARING,
        stage="preparing",
        increment_attempt=True,
    )
    recovered = repo.recover_video_jobs()
    exhausted = next(item for item in recovered if item.id == active.id)
    assert exhausted.state == VideoJobState.FAILED

    requested = repo.create_video_job(
        source_id=source.id, recipe=Recipe(seed=7), audio_mode=AudioMode.REMOVE
    )
    repo.update_video_job(requested.id, cancellation_requested=True)
    recovered = repo.recover_video_jobs()
    canceled = next(item for item in recovered if item.id == requested.id)
    assert canceled.state == VideoJobState.CANCELED


def test_startup_reconciles_missing_media_and_interrupted_completion(
    tmp_path: Path,
) -> None:
    missing_source_repo = repository(tmp_path / "missing-source")
    source = add_video(missing_source_repo, tmp_path)
    queued = missing_source_repo.create_video_job(
        source_id=source.id, recipe=Recipe(seed=7), audio_mode=AudioMode.REMOVE
    )
    with missing_source_repo.lease_video_source(source.id) as (_, path):
        source_path = path
    source_path.unlink()
    restarted = MediaAssetRepository(
        missing_source_repo.data_root,
        missing_source_repo.manifest_path,
        missing_source_repo.temporary_folder,
    )
    assert restarted.get_video_job(queued.id).state == VideoJobState.FAILED
    assert restarted.last_report.failed_jobs == 1

    interrupted_repo = repository(tmp_path / "interrupted")
    source = add_video(interrupted_repo, tmp_path)
    job = interrupted_repo.create_video_job(
        source_id=source.id, recipe=Recipe(seed=7), audio_mode=AudioMode.REMOVE
    )
    interrupted_repo.update_video_job(job.id, state=VideoJobState.PREPARING, stage="preparing")
    interrupted_repo.update_video_job(job.id, state=VideoJobState.PROCESSING, stage="processing")
    interrupted_repo.update_video_job(
        job.id, state=VideoJobState.MUXING, stage="muxing", progress=90
    )
    staged = interrupted_repo.new_temporary_path(".mp4")
    staged.write_bytes(b"finished")
    output = interrupted_repo.complete_video_job(
        job_id=job.id,
        staged_path=staged,
        file_name="finished.mp4",
        width=16,
        height=12,
        duration_seconds=2.5,
        frame_rate="30/1",
        has_audio=False,
        file_size=8,
    )
    payload = json.loads(interrupted_repo.manifest_path.read_text(encoding="utf-8"))
    payload["jobs"][job.id] |= {
        "state": "muxing",
        "stage": "muxing",
        "progress": 90,
        "outputId": None,
        "completedAt": None,
    }
    interrupted_repo.manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    recovered = MediaAssetRepository(
        interrupted_repo.data_root,
        interrupted_repo.manifest_path,
        interrupted_repo.temporary_folder,
    )
    recovered_job = recovered.get_video_job(job.id)
    assert recovered_job.state == VideoJobState.COMPLETED
    assert recovered_job.output_id == output.id
    assert recovered.last_report.recovered_jobs == 1

    with recovered.lease_video_output(output.id) as (_, output_path):
        persisted_output_path = output_path
    persisted_output_path.unlink()
    missing_output = MediaAssetRepository(
        recovered.data_root,
        recovered.manifest_path,
        recovered.temporary_folder,
    )
    assert missing_output.get_video_job(job.id).state == VideoJobState.FAILED
    assert missing_output.last_report.missing_outputs == 1


@pytest.mark.parametrize(
    ("range_header", "status", "body", "content_range"),
    [
        (None, 200, b"0123456789", None),
        ("bytes=2-5", 206, b"2345", "bytes 2-5/10"),
        ("bytes=7-", 206, b"789", "bytes 7-9/10"),
        ("bytes=-3", 206, b"789", "bytes 7-9/10"),
        ("bytes=20-30", 416, b"", "bytes */10"),
        ("bytes=0-1,4-5", 416, b"", "bytes */10"),
        ("bytes=-0", 416, b"", "bytes */10"),
        ("bytes=-", 416, b"", "bytes */10"),
    ],
)
def test_single_range_streaming(
    tmp_path: Path,
    range_header: str | None,
    status: int,
    body: bytes,
    content_range: str | None,
) -> None:
    path = tmp_path / "video.mp4"
    path.write_bytes(b"0123456789")
    app = Flask(__name__)
    headers = {"Range": range_header} if range_header else {}
    with app.test_request_context(headers=headers):
        response = stream_path(path, mime_type="video/mp4", download_name="video.mp4")
        assert response.status_code == status
        assert response.get_data() == body
        assert response.headers.get("Content-Range") == content_range
        assert response.headers["Accept-Ranges"] == "bytes"


def test_head_streaming_has_headers_without_a_body(tmp_path: Path) -> None:
    path = tmp_path / "video.mp4"
    path.write_bytes(b"0123456789")
    app = Flask(__name__)
    with app.test_request_context(method="HEAD"):
        response = stream_path(path, mime_type="video/mp4", download_name="video.mp4")
        assert response.status_code == 200
        assert response.response == []
        assert response.headers["Content-Length"] == "10"


def test_video_http_upload_preview_jobs_and_range(
    client, app, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("glitchcraft.web.routes.probe_video", lambda _path: metadata())
    monkeypatch.setattr("glitchcraft.web.routes.ffmpeg_available", lambda: True)
    monkeypatch.setattr("glitchcraft.web.routes.ffprobe_available", lambda: True)
    upload = client.post(
        "/api/video-sources",
        data={"video": (BytesIO(b"video"), "clip.mp4"), "seed": "42"},
    )
    assert upload.status_code == 201
    source = upload.json
    assert source["seed"] == 42
    assert client.get("/api/video-sources").json["sources"][0]["sourceId"] == source["sourceId"]
    assert client.get(f"/api/video-sources/{source['sourceId']}").status_code == 200

    def preview(_source, destination, _recipe, **_kwargs):
        destination.write_bytes(b"png")
        return 3

    monkeypatch.setattr("glitchcraft.web.routes.create_video_preview_at", preview)
    recipe = {"schemaVersion": 1, "seed": source["seed"], "effects": []}
    response = client.post(
        f"/api/video-sources/{source['sourceId']}/preview",
        json={"recipe": recipe, "timestampSeconds": 1},
    )
    assert response.status_code == 200
    assert response.headers["X-GlitchCraft-Frame-Index"] == "3"

    response = client.post(
        f"/api/video-sources/{source['sourceId']}/jobs",
        json={"recipe": recipe, "audioMode": "remove"},
    )
    assert response.status_code == 202
    job_id = response.json["jobId"]
    queued = client.get(f"/api/video-jobs/{job_id}")
    assert queued.status_code == 200
    assert queued.json["phase"] == "waiting"
    assert queued.json["telemetry"]["queuePosition"] == 1
    assert queued.json["telemetry"]["jobsAhead"] == 0
    assert queued.json["telemetry"]["enabledEffectCount"] == 0
    canceled = client.post(f"/api/video-jobs/{job_id}/cancel")
    assert canceled.status_code == 202
    assert canceled.json["state"] == "canceled"
    assert canceled.json["phase"] == "canceled"
    assert canceled.json["timingSummary"]["terminalPhase"] == "canceled"
    assert client.post(f"/api/video-jobs/{job_id}/cancel").status_code == 409
    compact = client.get("/api/video-jobs?state=canceled").json["jobs"][0]
    assert compact["jobId"] == job_id
    assert compact["phase"] == "canceled"
    assert "telemetry" not in compact
    assert "milestones" not in compact
    assert "timingSummary" not in compact
    assert client.get("/api/video-jobs?state=unknown").status_code == 400
    assert client.delete(f"/api/video-jobs/{job_id}").status_code == 200


def test_video_http_streaming_outputs_and_controlled_errors(
    client, app, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("glitchcraft.web.routes.ffmpeg_available", lambda: True)
    monkeypatch.setattr("glitchcraft.web.routes.ffprobe_available", lambda: True)
    assert client.post("/api/video-sources").status_code == 400
    assert (
        client.post(
            "/api/video-sources",
            data={"video": (BytesIO(b"x"), "clip.webm")},
        ).status_code
        == 400
    )
    monkeypatch.setattr(
        "glitchcraft.web.routes.probe_video",
        lambda _path: (_ for _ in ()).throw(MediaReadError("invalid")),
    )
    assert (
        client.post(
            "/api/video-sources",
            data={"video": (BytesIO(b"video"), "invalid.mp4")},
        ).status_code
        == 422
    )
    monkeypatch.setattr(
        "glitchcraft.web.routes.probe_video",
        lambda _path: (_ for _ in ()).throw(ExternalToolError("missing")),
    )
    assert (
        client.post(
            "/api/video-sources",
            data={"video": (BytesIO(b"video"), "unavailable.mp4")},
        ).status_code
        == 503
    )
    monkeypatch.setattr("glitchcraft.web.routes.probe_video", lambda _path: metadata())
    empty = client.post(
        "/api/video-sources",
        data={"video": (BytesIO(b""), "empty.mp4")},
    )
    assert empty.status_code == 400
    upload = client.post(
        "/api/video-sources",
        data={"video": (BytesIO(b"video"), "clip.mp4")},
    )
    source = upload.json
    source_id = source["sourceId"]
    app.config["MAX_VIDEO_DURATION_SECONDS"] = 1
    assert (
        client.post(
            "/api/video-sources",
            data={"video": (BytesIO(b"video"), "long.mp4")},
        ).status_code
        == 400
    )
    app.config["MAX_VIDEO_DURATION_SECONDS"] = 3600
    app.config["MAX_VIDEO_PIXELS"] = 1
    assert (
        client.post(
            "/api/video-sources",
            data={"video": (BytesIO(b"video"), "large.mp4")},
        ).status_code
        == 400
    )
    app.config["MAX_VIDEO_PIXELS"] = 3840 * 2160
    monkeypatch.setattr(
        "glitchcraft.web.routes.probe_video",
        lambda _path: metadata().model_copy(update={"container": "avi"}),
    )
    assert (
        client.post(
            "/api/video-sources",
            data={"video": (BytesIO(b"video"), "mismatch.mp4")},
        ).status_code
        == 400
    )
    monkeypatch.setattr("glitchcraft.web.routes.probe_video", lambda _path: metadata())
    assert (
        client.post(
            "/api/video-sources",
            data={"video": (BytesIO(b"video"), "seed.mp4"), "seed": "-1"},
        ).status_code
        == 400
    )
    assert client.get("/api/video-sources?unknown=1").status_code == 400
    assert client.get("/api/video-sources/missing").status_code == 404
    assert client.get(f"/api/video-sources/{source_id}?unknown=1").status_code == 400
    assert client.get("/api/video-sources/missing/original").status_code == 404
    assert client.get("/api/video-sources/missing/download").status_code == 404
    assert client.get(f"/api/video-sources/{source_id}/original?unknown=1").status_code == 400
    original = client.get(f"/api/video-sources/{source_id}/original")
    assert original.data == b"video"
    original.close()
    ranged = client.get(f"/api/video-sources/{source_id}/original", headers={"Range": "bytes=1-3"})
    assert ranged.status_code == 206
    assert ranged.data == b"ide"
    ranged.close()
    head = client.head(f"/api/video-sources/{source_id}/original")
    assert head.headers["Content-Length"] == "5"
    head.close()
    source_download = client.get(f"/api/video-sources/{source_id}/download")
    assert source_download.headers["Content-Disposition"].startswith("attachment")
    source_download.close()

    recipe = {"schemaVersion": 1, "seed": source["seed"], "effects": []}
    assert (
        client.post(
            f"/api/video-sources/{source_id}/preview",
            json={"recipe": recipe, "timestampSeconds": 2.5},
        ).status_code
        == 400
    )
    monkeypatch.setattr(
        "glitchcraft.web.routes.create_video_preview_at",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(MediaReadError("bad frame")),
    )
    assert (
        client.post(
            f"/api/video-sources/{source_id}/preview",
            json={"recipe": recipe, "timestampSeconds": 1},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/video-sources/missing/preview",
            json={"recipe": recipe, "timestampSeconds": 1},
        ).status_code
        == 404
    )

    repo: MediaAssetRepository = app.extensions["media_repository"]
    job = repo.create_video_job(
        source_id=source_id, recipe=Recipe(seed=source["seed"]), audio_mode="remove"
    )
    repo.update_video_job(job.id, state=VideoJobState.PREPARING, stage="preparing")
    repo.update_video_job(job.id, state=VideoJobState.PROCESSING, stage="processing")
    repo.update_video_job(job.id, state=VideoJobState.MUXING, stage="muxing", progress=95)
    staged = repo.new_temporary_path(".mp4")
    staged.write_bytes(b"0123456789")
    output = repo.complete_video_job(
        job_id=job.id,
        staged_path=staged,
        file_name="result.mp4",
        width=16,
        height=12,
        duration_seconds=2.5,
        frame_rate="30/1",
        has_audio=False,
        file_size=10,
    )
    assert client.get(f"/api/video-outputs/{output.id}/metadata").status_code == 200
    assert client.get("/api/video-outputs").json["outputs"][0]["outputId"] == output.id
    completed_job = client.get(f"/api/video-jobs/{job.id}").json
    assert completed_job["outputId"] == output.id
    assert completed_job["outputUrl"].endswith(output.id)
    response = client.get(f"/api/video-outputs/{output.id}", headers={"Range": "bytes=-4"})
    assert response.status_code == 206
    assert response.data == b"6789"
    response.close()
    download = client.get(f"/api/video-outputs/{output.id}/download")
    assert download.headers["Content-Disposition"].startswith("attachment")
    download.close()
    assert client.get("/api/video-outputs/missing").status_code == 404
    assert client.get("/api/video-outputs/missing/metadata").status_code == 404
    assert client.get("/api/video-outputs/missing/download").status_code == 404
    assert client.get("/api/video-outputs?unknown=1").status_code == 400
    assert client.get(f"/api/video-outputs/{output.id}?unknown=1").status_code == 400
    assert client.delete("/api/video-outputs/missing").status_code == 404
    assert client.get("/api/video-jobs/missing").status_code == 404
    assert client.post("/api/video-jobs/missing/cancel").status_code == 404

    manager = app.extensions["video_job_manager"]
    monkeypatch.setattr(
        manager,
        "enqueue",
        lambda _job_id: (_ for _ in ()).throw(QueueCapacityError("full")),
    )
    response = client.post(
        f"/api/video-sources/{source_id}/jobs",
        json={"recipe": recipe, "audioMode": "remove"},
    )
    assert response.status_code == 429
    failed_jobs = client.get("/api/video-jobs?state=failed").json["jobs"]
    assert failed_jobs[0]["error"]["code"] == "queue_full"
    assert client.get("/api/video-jobs").status_code == 200
    assert (
        client.post(
            f"/api/video-sources/{source_id}/jobs",
            json={"recipe": {"schemaVersion": 3, "seed": 1, "effects": []}},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/video-sources/missing/jobs",
            json={"recipe": recipe},
        ).status_code
        == 404
    )
    active = repo.create_video_job(
        source_id=source_id, recipe=Recipe(seed=source["seed"]), audio_mode="remove"
    )
    assert client.delete(f"/api/video-jobs/{active.id}").status_code == 409
    assert client.get("/api/video-jobs?unknown=1").status_code == 400
    monkeypatch.setattr("glitchcraft.web.routes.ffmpeg_available", lambda: False)
    assert (
        client.post(
            f"/api/video-sources/{source_id}/jobs",
            json={"recipe": recipe},
        ).status_code
        == 503
    )
    repo.request_video_job_cancellation(active.id)
    assert client.delete(f"/api/video-sources/{source_id}").status_code == 409
    assert client.delete(f"/api/video-outputs/{output.id}").status_code == 200
    unavailable_output = client.get(f"/api/video-jobs/{job.id}").json
    assert unavailable_output["outputAvailable"] is False
    assert client.delete(f"/api/video-sources/{source_id}?cascade=maybe").status_code == 400
    assert client.delete(f"/api/video-sources/{source_id}?cascade=true").status_code == 200
    assert client.delete("/api/video-sources/missing?cascade=true").status_code == 404

    repo._available = False
    assert client.get("/api/video-sources").status_code == 503
    assert client.get("/api/video-jobs").status_code == 503
    assert client.get("/api/video-outputs").status_code == 503
    repo._available = True


def test_video_delete_leases_and_manifest_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = repository(tmp_path)
    source = add_video(repo, tmp_path)
    with repo.lease_video_source(source.id), pytest.raises(AssetConflictError):
        repo.delete_video_source(source.id, cascade=True)

    job = repo.create_video_job(
        source_id=source.id, recipe=Recipe(seed=7), audio_mode=AudioMode.REMOVE
    )
    repo.request_video_job_cancellation(job.id)
    original_write = repo._writer.write
    monkeypatch.setattr(
        repo._writer,
        "write",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk")),
    )
    with pytest.raises(ManifestWriteError):
        repo.delete_video_source(source.id, cascade=True)
    monkeypatch.setattr(repo._writer, "write", original_write)
    assert repo.get_video_source(source.id).id == source.id


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="FFmpeg and FFprobe are required for the real-media integration test.",
)
def test_real_media_pipeline_preserves_audio_and_creates_browser_mp4(
    tmp_path: Path,
) -> None:
    generated = tmp_path / "generated.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x48:rate=12:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(generated),
        ],
        check=True,
        capture_output=True,
    )
    info = probe_video(generated)
    repo = repository(tmp_path)
    staged = repo.new_temporary_path(".mp4")
    shutil.copyfile(generated, staged)
    source = repo.create_video_source(
        staged_path=staged,
        extension="mp4",
        original_name="generated.mp4",
        container="mp4",
        mime_type="video/mp4",
        width=info.width,
        height=info.height,
        duration_seconds=info.duration_seconds,
        frame_rate=info.frame_rate,
        frame_count=info.frame_count,
        video_codec=info.video_codec,
        has_audio=info.has_audio,
        audio_codec=info.audio_codec,
        file_size=generated.stat().st_size,
        seed=19,
        pixel_format=info.pixel_format,
    )
    job = repo.create_video_job(
        source_id=source.id,
        recipe=RecipeV2.model_validate(
            {
                "schemaVersion": 2,
                "seed": source.seed,
                "effects": [
                    {
                        "id": "scan",
                        "type": "scan_lines",
                        "parameters": {"gap": 4, "darkness": 0.8},
                        "timing": {"mode": "continuous"},
                    }
                ],
            }
        ),
        audio_mode=AudioMode.PRESERVE,
    )
    manager = VideoJobManager(repo)
    manager._run(job.id)
    completed = repo.get_video_job(job.id)
    assert completed.state == VideoJobState.COMPLETED
    assert completed.output_id is not None
    assert completed.recipe.schema_version == 2
    assert completed.timing_summary is not None
    assert completed.timing_summary.frames_processed == info.frame_count
    assert [milestone.phase for milestone in completed.milestones] == [
        VideoJobPhase.WAITING,
        VideoJobPhase.PREPARING_SOURCE,
        VideoJobPhase.APPLYING_EFFECTS,
        VideoJobPhase.FINALIZING_OUTPUT,
        VideoJobPhase.VERIFYING_OUTPUT,
        VideoJobPhase.SAVING_OUTPUT,
        VideoJobPhase.COMPLETED,
    ]
    finalization = manager.telemetry(job.id)
    assert finalization.encoded_duration_seconds is not None
    assert finalization.encoded_duration_seconds > 0
    assert finalization.encode_speed is not None
    with repo.lease_video_output(completed.output_id) as (_, path):
        final = probe_video(path)
    assert final.video_codec == "h264"
    assert final.pixel_format == "yuv420p"
    assert final.audio_codec == "aac"

    remove_job = repo.create_video_job(
        source_id=source.id,
        recipe=Recipe(seed=source.seed),
        audio_mode=AudioMode.REMOVE,
    )
    VideoJobManager(repo)._run(remove_job.id)
    removed = repo.get_video_job(remove_job.id)
    assert removed.output_id is not None
    with repo.lease_video_output(removed.output_id) as (_, path):
        silent = probe_video(path)
    assert not silent.has_audio
    assert silent.audio_codec is None

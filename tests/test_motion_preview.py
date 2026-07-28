from __future__ import annotations

import math
import shutil
import subprocess
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from glitchcraft.contracts.effects import Recipe, RecipeV2
from glitchcraft.contracts.motion_preview import (
    MotionPreviewClipRequest,
    normalize_motion_preview_window,
)
from glitchcraft.effects.temporal import MediaTimelineContext
from glitchcraft.errors import (
    ExternalToolError,
    MediaReadError,
    MediaWriteError,
    MotionPreviewSeekError,
    ProcessingCanceled,
    QueueCapacityError,
)
from glitchcraft.jobs.motion_preview import MotionPreviewClipManager, MotionPreviewState
from glitchcraft.media.ffmpeg import finalize_motion_preview
from glitchcraft.media.probe import VideoMetadata, probe_video
from glitchcraft.media.video import (
    bounded_preview_dimensions,
    process_video_clip,
    seek_video_capture_exact,
)
from glitchcraft.storage.repository import MediaAssetRepository


def request_value(**updates: Any) -> dict[str, Any]:
    value: dict[str, Any] = {
        "contractVersion": 1,
        "recipe": {"schemaVersion": 2, "seed": 17, "effects": []},
        "timestampSeconds": 5,
    }
    value.update(updates)
    return value


def test_motion_preview_contract_defaults_and_recipe_versions() -> None:
    version_two = MotionPreviewClipRequest.model_validate(request_value())
    assert isinstance(version_two.recipe, RecipeV2)
    assert version_two.before_seconds == 1
    assert version_two.after_seconds == 2
    version_one = MotionPreviewClipRequest.model_validate(
        request_value(recipe={"schemaVersion": 1, "seed": 17, "effects": []})
    )
    assert isinstance(version_one.recipe, Recipe)
    assert '"schemaVersion":2' in version_two.canonical_recipe_json()


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"contractVersion": 2}, "literal_error"),
        ({"timestampSeconds": -1}, "greater_than_equal"),
        ({"timestampSeconds": math.inf}, "finite"),
        ({"beforeSeconds": -1}, "greater_than_equal"),
        ({"afterSeconds": -1}, "greater_than_equal"),
        ({"beforeSeconds": 0, "afterSeconds": 0}, "at least"),
        ({"beforeSeconds": 0, "afterSeconds": 0.4}, "at least"),
        ({"beforeSeconds": 2.1, "afterSeconds": 3}, "cannot exceed"),
        ({"outputPath": "unsafe.mp4"}, "extra_forbidden"),
        ({"audio": "preserve"}, "extra_forbidden"),
    ],
)
def test_motion_preview_contract_rejects_invalid_input(
    updates: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        MotionPreviewClipRequest.model_validate(request_value(**updates))


def test_motion_preview_window_clips_without_shifting_and_uses_exclusive_end() -> None:
    timeline = MediaTimelineContext.from_source(
        frame_rate="30000/1001",
        duration_seconds=10,
        total_frames=300,
    )
    start = normalize_motion_preview_window(
        MotionPreviewClipRequest.model_validate(
            request_value(timestampSeconds=0.2, beforeSeconds=1, afterSeconds=2)
        ),
        timeline,
    )
    assert start.source_start_frame == 0
    assert start.source_end_frame == timeline.end_frame(2.2)
    assert start.anchor_frame == timeline.start_frame(0.2)

    end = normalize_motion_preview_window(
        MotionPreviewClipRequest.model_validate(
            request_value(timestampSeconds=9.8, beforeSeconds=1, afterSeconds=2)
        ),
        timeline,
    )
    assert end.source_start_frame == timeline.start_frame(8.8)
    assert end.source_end_frame == 300
    assert end.actual_end_seconds == 10


def test_motion_preview_window_rejects_timestamp_at_end_and_too_few_frames() -> None:
    timeline = MediaTimelineContext.from_source(
        frame_rate="2/1", duration_seconds=10, total_frames=20
    )
    with pytest.raises(ValueError, match="inside"):
        normalize_motion_preview_window(
            MotionPreviewClipRequest.model_validate(request_value(timestampSeconds=10)),
            timeline,
        )
    short = MediaTimelineContext.from_source(frame_rate="1/1", duration_seconds=0.6, total_frames=1)
    with pytest.raises(ValueError, match="two source frames"):
        normalize_motion_preview_window(
            MotionPreviewClipRequest.model_validate(
                request_value(timestampSeconds=0, beforeSeconds=0, afterSeconds=0.5)
            ),
            short,
        )


@pytest.mark.parametrize(
    ("source", "bounds", "expected"),
    [
        ((1920, 1080), (960, 720), (960, 540)),
        ((1080, 1920), (960, 720), (404, 720)),
        ((640, 480), (960, 720), (640, 480)),
        ((801, 801), (960, 720), (720, 720)),
    ],
)
def test_bounded_preview_dimensions_preserve_aspect_and_never_upscale(
    source: tuple[int, int],
    bounds: tuple[int, int],
    expected: tuple[int, int],
) -> None:
    result = bounded_preview_dimensions(
        *source,
        maximum_width=bounds[0],
        maximum_height=bounds[1],
    )
    assert result == expected
    assert result[0] % 2 == result[1] % 2 == 0


class FakeCapture:
    def __init__(self, positions: list[float], *, readable: int = 100) -> None:
        self.positions = iter(positions)
        self.position = 0.0
        self.readable = readable
        self.discarded = 0

    def set(self, _property: int, value: int) -> bool:
        self.position = next(self.positions)
        return True

    def get(self, _property: int) -> float:
        return self.position

    def read(self) -> tuple[bool, object | None]:
        if self.discarded >= self.readable:
            return False, None
        self.discarded += 1
        self.position += 1
        return True, object()


def test_verified_seek_exact_and_discard_forward() -> None:
    exact = FakeCapture([72])
    assert seek_video_capture_exact(exact, 72) == 72
    before = FakeCapture([68])
    assert seek_video_capture_exact(before, 72) == 72
    assert before.discarded == 4


def test_verified_seek_retries_late_position_and_fails_boundedly() -> None:
    retry = FakeCapture([75, 60])
    assert seek_video_capture_exact(retry, 72) == 72
    with pytest.raises(MotionPreviewSeekError, match="frame 72"):
        seek_video_capture_exact(FakeCapture([75, 76, 80]), 72)
    with pytest.raises(MotionPreviewSeekError):
        seek_video_capture_exact(FakeCapture([math.nan, math.nan, math.nan]), 72)


def test_verified_seek_is_cancellable() -> None:
    with pytest.raises(ProcessingCanceled):
        seek_video_capture_exact(
            FakeCapture([60]),
            72,
            cancellation_check=lambda: True,
        )


class ClipCapture:
    def __init__(
        self,
        frames: list[np.ndarray],
        *,
        width: int = 8,
        height: int = 6,
        opened: bool = True,
    ) -> None:
        self.frames = frames
        self.width = width
        self.height = height
        self.opened = opened
        self.position = 0
        self.released = False

    def isOpened(self) -> bool:
        return self.opened

    def set(self, _property: int, value: int) -> bool:
        self.position = value
        return True

    def get(self, property_id: int) -> float:
        if property_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if property_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        return float(self.position)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.position >= len(self.frames):
            return False, None
        frame = self.frames[self.position]
        self.position += 1
        return True, frame.copy()

    def release(self) -> None:
        self.released = True


class ClipWriter:
    def __init__(self, *, opened: bool = True) -> None:
        self.opened = opened
        self.frames: list[np.ndarray] = []
        self.released = False

    def isOpened(self) -> bool:
        return self.opened

    def write(self, frame: np.ndarray) -> None:
        self.frames.append(frame.copy())

    def release(self) -> None:
        self.released = True


def test_clip_processing_uses_absolute_frames_compiles_once_and_reports_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = [
        np.full((6, 8, 3), [index, index + 1, index + 2], dtype=np.uint8) for index in range(8)
    ]
    capture = ClipCapture(frames)
    writer = ClipWriter()
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoCapture", lambda _path: capture)
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoWriter", lambda *_args: writer)
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoWriter_fourcc", lambda *_args: 1)
    recipe = RecipeV2.model_validate(
        {
            "schemaVersion": 2,
            "seed": 9,
            "effects": [
                {
                    "id": "scan",
                    "type": "scan_lines",
                    "parameters": {"gap": 2, "darkness": 0.5},
                    "timing": {"mode": "range", "startSeconds": 0.1, "endSeconds": 0.7},
                }
            ],
        }
    )
    timeline = MediaTimelineContext.from_source(
        frame_rate="10/1", duration_seconds=0.8, total_frames=8
    )
    compiled_calls: list[MediaTimelineContext] = []
    processed: list[tuple[int, np.ndarray]] = []
    progress: list[tuple[int, int, int]] = []
    original_compile = __import__(
        "glitchcraft.media.video", fromlist=["compile_recipe"]
    ).compile_recipe

    def compile_once(value: RecipeV2, context: MediaTimelineContext):
        compiled_calls.append(context)
        return original_compile(value, context)

    monkeypatch.setattr("glitchcraft.media.video.compile_recipe", compile_once)
    dimensions = process_video_clip(
        tmp_path / "source.mp4",
        tmp_path / "intermediate.mp4",
        recipe,
        timeline_context=timeline,
        start_frame=2,
        end_frame=6,
        maximum_width=4,
        maximum_height=4,
        processed_frame_hook=lambda index, frame: processed.append((index, frame)),
        progress_hook=lambda value: progress.append(
            (value.frames_processed, value.total_frames, value.current_source_frame)
        ),
        cancellation_check=lambda: False,
    )
    assert dimensions == (4, 2)
    assert compiled_calls == [timeline]
    assert [index for index, _frame in processed] == [2, 3, 4, 5]
    assert [item[2] for item in progress] == [2, 3, 4, 5]
    assert progress[-1][:2] == (4, 4)
    assert len(writer.frames) == 4
    assert all(frame.shape == (2, 4, 3) for frame in writer.frames)
    assert capture.released and writer.released


def test_clip_processing_validation_failures_and_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeline = MediaTimelineContext.from_source(
        frame_rate="10/1", duration_seconds=1, total_frames=10
    )
    kwargs = {
        "timeline_context": timeline,
        "start_frame": 2,
        "end_frame": 4,
        "maximum_width": 8,
        "maximum_height": 6,
    }
    with pytest.raises(ValueError, match="window"):
        process_video_clip(
            tmp_path / "source.mp4",
            tmp_path / "out.mp4",
            Recipe(seed=1),
            **{**kwargs, "start_frame": -1},
        )
    with pytest.raises(ValueError, match="two"):
        process_video_clip(
            tmp_path / "source.mp4",
            tmp_path / "out.mp4",
            Recipe(seed=1),
            **{**kwargs, "end_frame": 3},
        )
    with pytest.raises(ProcessingCanceled):
        process_video_clip(
            tmp_path / "source.mp4",
            tmp_path / "out.mp4",
            Recipe(seed=1),
            **kwargs,
            cancellation_check=lambda: True,
        )
    monkeypatch.setattr(
        "glitchcraft.media.video.cv2.VideoCapture",
        lambda _path: ClipCapture([], opened=False),
    )
    with pytest.raises(MediaReadError, match="opened"):
        process_video_clip(tmp_path / "source.mp4", tmp_path / "out.mp4", Recipe(seed=1), **kwargs)
    capture = ClipCapture([np.zeros((6, 8, 3), dtype=np.uint8)] * 10)
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoCapture", lambda _path: capture)
    monkeypatch.setattr(
        "glitchcraft.media.video.cv2.VideoWriter",
        lambda *_args: ClipWriter(opened=False),
    )
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoWriter_fourcc", lambda *_args: 1)
    with pytest.raises(MediaWriteError, match="intermediate"):
        process_video_clip(tmp_path / "source.mp4", tmp_path / "out.mp4", Recipe(seed=1), **kwargs)
    short_capture = ClipCapture([np.zeros((6, 8, 3), dtype=np.uint8)] * 3)
    writer = ClipWriter()
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoCapture", lambda _path: short_capture)
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoWriter", lambda *_args: writer)
    with pytest.raises(MediaReadError, match="ended"):
        process_video_clip(tmp_path / "source.mp4", tmp_path / "out.mp4", Recipe(seed=1), **kwargs)


class PreviewProcess:
    def __init__(self, returncode: int = 0, *, slow_terminate: bool = False) -> None:
        self.returncode: int | None = None
        self.final_returncode = returncode
        self.polls = 0
        self.slow_terminate = slow_terminate
        self.command: list[str] = []
        self.stdout = None
        self.stderr = None

    def poll(self) -> int | None:
        self.polls += 1
        if self.polls > 1 and self.returncode is None:
            self.returncode = self.final_returncode
        return self.returncode

    def terminate(self) -> None:
        self.returncode = -1

    def wait(self, timeout: float) -> int:
        if self.slow_terminate:
            raise subprocess.TimeoutExpired("ffmpeg", timeout)
        return self.returncode or 0

    def kill(self) -> None:
        self.returncode = -9


def test_motion_preview_finalizer_command_failure_cancel_and_missing_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intermediate = tmp_path / "intermediate.mp4"
    output = tmp_path / "preview.mp4"
    intermediate.write_bytes(b"source")
    monkeypatch.setattr("glitchcraft.media.ffmpeg.time.sleep", lambda _value: None)
    processes: list[PreviewProcess] = []

    def create_process(command: list[str], **_kwargs: Any) -> PreviewProcess:
        process = PreviewProcess()
        process.command = command
        processes.append(process)
        return process

    monkeypatch.setattr("glitchcraft.media.ffmpeg.subprocess.Popen", create_process)
    finalize_motion_preview(
        intermediate,
        output,
        output_frame_rate="30000/1001",
        cancellation_check=lambda: False,
    )
    command = processes[0].command
    assert command[command.index("-vf") : command.index("-vf") + 2] == [
        "-vf",
        "fps=30000/1001",
    ]
    assert "-an" in command and "+faststart" in command

    output.write_bytes(b"partial")
    monkeypatch.setattr(
        "glitchcraft.media.ffmpeg.subprocess.Popen",
        lambda *_args, **_kwargs: PreviewProcess(1),
    )
    with pytest.raises(ExternalToolError):
        finalize_motion_preview(
            intermediate,
            output,
            output_frame_rate="24/1",
            cancellation_check=lambda: False,
        )
    assert not output.exists()

    for slow in (False, True):
        monkeypatch.setattr(
            "glitchcraft.media.ffmpeg.subprocess.Popen",
            lambda *_args, _slow=slow, **_kwargs: PreviewProcess(slow_terminate=_slow),
        )
        with pytest.raises(ProcessingCanceled):
            finalize_motion_preview(
                intermediate,
                output,
                output_frame_rate="24/1",
                cancellation_check=lambda: True,
            )
    monkeypatch.setattr(
        "glitchcraft.media.ffmpeg.subprocess.Popen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("missing")),
    )
    with pytest.raises(ExternalToolError, match="started"):
        finalize_motion_preview(
            intermediate,
            output,
            output_frame_rate="24/1",
            cancellation_check=lambda: False,
        )


def create_source(repository: MediaAssetRepository, folder: Path, *, seed: int = 17):
    staged = folder / f"source-{seed}.mp4"
    staged.write_bytes(b"managed source")
    return repository.create_video_source(
        staged_path=staged,
        extension="mp4",
        original_name="source.mp4",
        container="mp4",
        mime_type="video/mp4",
        width=640,
        height=360,
        duration_seconds=10,
        frame_rate="30/1",
        frame_count=300,
        video_codec="h264",
        has_audio=True,
        audio_codec="aac",
        file_size=len(b"managed source"),
        seed=seed,
        pixel_format="yuv420p",
    )


def parsed_request(*, seed: int = 17, timestamp: float = 2) -> MotionPreviewClipRequest:
    return MotionPreviewClipRequest.model_validate(
        request_value(
            recipe={"schemaVersion": 2, "seed": seed, "effects": []},
            timestampSeconds=timestamp,
        )
    )


def window_for(source: Any, payload: MotionPreviewClipRequest):
    return normalize_motion_preview_window(
        payload,
        MediaTimelineContext.from_source(
            frame_rate=source.frame_rate,
            duration_seconds=source.duration_seconds,
            total_frames=source.frame_count,
        ),
    )


def install_fast_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    def process(
        _source: Path,
        intermediate: Path,
        _recipe: Any,
        **kwargs: Any,
    ) -> tuple[int, int]:
        intermediate.write_bytes(b"intermediate")
        progress = kwargs["progress_hook"]
        total = kwargs["end_frame"] - kwargs["start_frame"]
        progress(
            type(
                "Progress",
                (),
                {
                    "frames_processed": total,
                    "total_frames": total,
                    "current_source_frame": kwargs["end_frame"] - 1,
                },
            )()
        )
        return 640, 360

    def finalize(
        _intermediate: Path,
        output: Path,
        **_kwargs: Any,
    ) -> None:
        output.write_bytes(b"x" * 1024)

    def probe(_path: Path) -> VideoMetadata:
        return VideoMetadata(
            container="mp4",
            width=640,
            height=360,
            duration_seconds=3,
            frame_rate="30/1",
            frame_count=90,
            video_codec="h264",
            pixel_format="yuv420p",
            has_audio=False,
        )

    monkeypatch.setattr("glitchcraft.jobs.motion_preview.process_video_clip", process)
    monkeypatch.setattr("glitchcraft.jobs.motion_preview.finalize_motion_preview", finalize)
    monkeypatch.setattr("glitchcraft.jobs.motion_preview.probe_video", probe)


def wait_ready(manager: MotionPreviewClipManager, clip_id: str):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        snapshot = manager.get(clip_id)
        if snapshot.state.terminal:
            return snapshot
        time.sleep(0.01)
    raise AssertionError("motion preview did not become terminal")


def test_manager_deduplicates_active_enforces_capacity_and_cancels(app, tmp_path: Path) -> None:
    repository = app.extensions["media_repository"]
    source = create_source(repository, tmp_path)
    manager = MotionPreviewClipManager(
        repository,
        runtime_folder=tmp_path / "runtime",
        capacity=1,
    )
    first_payload = parsed_request()
    first = manager.submit(source, first_payload, window_for(source, first_payload))
    duplicate = manager.submit(source, first_payload, window_for(source, first_payload))
    assert duplicate.deduplicated
    assert duplicate.snapshot.preview_clip_id == first.snapshot.preview_clip_id
    second_payload = parsed_request(seed=18)
    with pytest.raises(QueueCapacityError):
        manager.submit(source, second_payload, window_for(source, second_payload))
    canceled = manager.cancel(first.snapshot.preview_clip_id)
    assert canceled.state == MotionPreviewState.CANCELED
    with pytest.raises(ValueError, match="terminal"):
        manager.cancel(first.snapshot.preview_clip_id)


def test_manager_bounds_stopped_and_unknown_operations(app, tmp_path: Path) -> None:
    repository = app.extensions["media_repository"]
    with pytest.raises(ValueError, match="positive"):
        MotionPreviewClipManager(
            repository,
            runtime_folder=tmp_path / "invalid-runtime",
            capacity=0,
        )
    source = create_source(repository, tmp_path, seed=41)
    manager = MotionPreviewClipManager(
        repository,
        runtime_folder=tmp_path / "stopped-runtime",
    )
    manager.start()
    manager.start()
    assert manager.status()["workers"] == 1
    assert manager.invalidate_source("unknown") == 0
    with pytest.raises(LookupError):
        manager.cancel("unknown")
    with pytest.raises(LookupError):
        manager.delete("unknown")
    with pytest.raises(LookupError), manager.lease_media("unknown"):
        pass
    manager.shutdown()
    with pytest.raises(RuntimeError, match="stopped"):
        payload = parsed_request(seed=41)
        manager.submit(source, payload, window_for(source, payload))


@pytest.mark.parametrize(
    "updates",
    [
        {"container": "avi"},
        {"video_codec": "hevc"},
        {"pixel_format": "yuv444p"},
        {"has_audio": True},
        {"width": 962},
        {"height": 722},
        {"frame_rate": "31/1"},
        {"duration_seconds": 0.01},
        {"duration_seconds": 8},
    ],
)
def test_manager_rejects_outputs_outside_bounded_profile(
    app,
    tmp_path: Path,
    updates: dict[str, Any],
) -> None:
    repository = app.extensions["media_repository"]
    source = create_source(repository, tmp_path, seed=42)
    manager = MotionPreviewClipManager(
        repository,
        runtime_folder=tmp_path / f"verify-{next(iter(updates))}",
    )
    payload = parsed_request(seed=42)
    submitted = manager.submit(source, payload, window_for(source, payload))
    job = manager._jobs[submitted.snapshot.preview_clip_id]
    output = tmp_path / f"verify-{next(iter(updates))}.mp4"
    output.write_bytes(b"valid-sized-output")
    metadata = VideoMetadata(
        container="mp4",
        width=640,
        height=360,
        duration_seconds=3,
        frame_rate="30/1",
        frame_count=90,
        video_codec="h264",
        pixel_format="yuv420p",
        has_audio=False,
    ).model_copy(update=updates)
    with pytest.raises(RuntimeError, match="bounded output"):
        manager._verify_output(job, output, metadata, Fraction(30, 1))
    manager.shutdown()


def test_manager_ready_cache_ttl_leasing_and_runtime_only_manifest(
    app,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fast_pipeline(monkeypatch)
    repository = app.extensions["media_repository"]
    source = create_source(repository, tmp_path)
    manifest_before = Path(app.config["MANIFEST_PATH"]).read_bytes()
    clock = [100.0]
    manager = MotionPreviewClipManager(
        repository,
        runtime_folder=tmp_path / "runtime-ready",
        ttl_seconds=10,
        monotonic=lambda: clock[0],
    )
    manager.start()
    payload = parsed_request()
    first = manager.submit(source, payload, window_for(source, payload))
    ready = wait_ready(manager, first.snapshot.preview_clip_id)
    assert ready.state == MotionPreviewState.READY
    assert ready.has_audio is False
    cached = manager.submit(source, payload, window_for(source, payload))
    assert cached.ready_cache_hit and cached.snapshot.cache_hit
    assert cached.snapshot.preview_clip_id == ready.preview_clip_id
    assert Path(app.config["MANIFEST_PATH"]).read_bytes() == manifest_before

    with manager.lease_media(ready.preview_clip_id) as media:
        assert media.is_file()
        manager.delete(ready.preview_clip_id)
        assert media.is_file()
    assert not media.exists()

    second_payload = parsed_request(seed=19)
    second = manager.submit(source, second_payload, window_for(source, second_payload))
    second_ready = wait_ready(manager, second.snapshot.preview_clip_id)
    clock[0] += 11
    with pytest.raises(LookupError, match="expired"):
        manager.get(second_ready.preview_clip_id)
    manager.shutdown()


def test_manager_cleans_startup_files_evicts_lru_and_invalidates_source(
    app,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fast_pipeline(monkeypatch)
    repository = app.extensions["media_repository"]
    source = create_source(repository, tmp_path)
    runtime = tmp_path / "bounded-runtime"
    abandoned = runtime / "abandoned"
    abandoned.mkdir(parents=True)
    (abandoned / "partial.mp4").write_bytes(b"partial")
    (runtime / "orphan.mp4").write_bytes(b"orphan")
    manager = MotionPreviewClipManager(
        repository,
        runtime_folder=runtime,
        maximum_ready_clips=1,
    )
    assert list(runtime.iterdir()) == []
    manager.start()

    first_payload = parsed_request(seed=21)
    first = manager.submit(source, first_payload, window_for(source, first_payload))
    first_ready = wait_ready(manager, first.snapshot.preview_clip_id)
    second_payload = parsed_request(seed=22)
    second = manager.submit(source, second_payload, window_for(source, second_payload))
    second_ready = wait_ready(manager, second.snapshot.preview_clip_id)

    with pytest.raises(LookupError, match="expired"):
        manager.get(first_ready.preview_clip_id)
    assert manager.get(second_ready.preview_clip_id).state == MotionPreviewState.READY
    assert manager.invalidate_source(source.id) == 2
    with pytest.raises(LookupError):
        manager.get(second_ready.preview_clip_id)
    assert list(runtime.iterdir()) == []
    manager.shutdown()


def test_manager_byte_limit_defers_eviction_for_active_media_lease(
    app,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fast_pipeline(monkeypatch)
    repository = app.extensions["media_repository"]
    source = create_source(repository, tmp_path)
    manager = MotionPreviewClipManager(
        repository,
        runtime_folder=tmp_path / "lease-runtime",
        maximum_ready_clips=3,
        maximum_cache_bytes=1500,
    )
    manager.start()
    first_payload = parsed_request(seed=31)
    first = manager.submit(source, first_payload, window_for(source, first_payload))
    first_ready = wait_ready(manager, first.snapshot.preview_clip_id)

    with manager.lease_media(first_ready.preview_clip_id) as leased:
        second_payload = parsed_request(seed=32)
        second = manager.submit(source, second_payload, window_for(source, second_payload))
        with pytest.raises(LookupError, match="expired"):
            wait_ready(manager, second.snapshot.preview_clip_id)
        assert leased.is_file()
        assert manager.status()["cacheBytes"] == 1024
        assert manager.get(first_ready.preview_clip_id).state == MotionPreviewState.READY

    assert manager.status()["cacheBytes"] == 1024
    manager.shutdown()
    assert list((tmp_path / "lease-runtime").iterdir()) == []


def test_motion_preview_api_cache_cancel_and_range_streaming(
    app,
    client,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fast_pipeline(monkeypatch)
    monkeypatch.setattr("glitchcraft.web.routes.ffmpeg_available", lambda: True)
    monkeypatch.setattr("glitchcraft.web.routes.ffprobe_available", lambda: True)
    repository = app.extensions["media_repository"]
    source = create_source(repository, tmp_path)
    manager = MotionPreviewClipManager(
        repository,
        runtime_folder=tmp_path / "api-runtime",
    )
    app.extensions["motion_preview_manager"] = manager
    manager.start()
    body = request_value(timestampSeconds=2)
    created = client.post(f"/api/video-sources/{source.id}/preview-clips", json=body)
    assert created.status_code == 202
    clip_id = created.json["previewClipId"]
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        status = client.get(f"/api/motion-preview-clips/{clip_id}")
        if status.json["state"] == "ready":
            break
        time.sleep(0.01)
    assert status.json["state"] == "ready"
    assert status.headers["Cache-Control"].startswith("no-store")
    assert status.json["mediaUrl"].endswith(f"/{clip_id}/media")

    cached = client.post(f"/api/video-sources/{source.id}/preview-clips", json=body)
    assert cached.status_code == 200
    assert cached.json["previewClipId"] == clip_id
    assert cached.json["cacheHit"] is True

    media = client.get(
        f"/api/motion-preview-clips/{clip_id}/media",
        headers={"Range": "bytes=0-9"},
    )
    assert media.status_code == 206
    assert len(media.data) == 10
    assert media.headers["Content-Range"] == "bytes 0-9/1024"
    assert "no-store" in media.headers["Cache-Control"]
    assert client.head(f"/api/motion-preview-clips/{clip_id}/media").status_code == 200
    assert (
        client.get(
            f"/api/motion-preview-clips/{clip_id}/media",
            headers={"Range": "bytes=0-1,4-5"},
        ).status_code
        == 416
    )
    assert client.get(f"/api/motion-preview-clips/{clip_id}?unexpected=1").status_code == 400
    assert client.delete(f"/api/motion-preview-clips/{clip_id}").status_code == 200
    assert client.get(f"/api/motion-preview-clips/{clip_id}").status_code == 404
    manager.shutdown()


def test_motion_preview_api_queue_full_validation_and_missing_tools(
    app,
    client,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = app.extensions["media_repository"]
    source = create_source(repository, tmp_path)
    app.extensions["motion_preview_manager"] = MotionPreviewClipManager(
        repository,
        runtime_folder=tmp_path / "queued-runtime",
        capacity=1,
    )
    monkeypatch.setattr("glitchcraft.web.routes.ffmpeg_available", lambda: False)
    assert (
        client.post(
            f"/api/video-sources/{source.id}/preview-clips",
            json=request_value(),
        ).status_code
        == 503
    )
    monkeypatch.setattr("glitchcraft.web.routes.ffmpeg_available", lambda: True)
    monkeypatch.setattr("glitchcraft.web.routes.ffprobe_available", lambda: True)
    first = client.post(
        f"/api/video-sources/{source.id}/preview-clips",
        json=request_value(),
    )
    assert first.status_code == 202
    assert (
        client.post(
            f"/api/video-sources/{source.id}/preview-clips",
            json=request_value(recipe={"schemaVersion": 2, "seed": 99, "effects": []}),
        ).status_code
        == 429
    )
    assert (
        client.post(
            f"/api/video-sources/{source.id}/preview-clips",
            json={**request_value(), "unsafe": True},
        ).status_code
        == 400
    )
    assert (
        client.post("/api/video-sources/unknown/preview-clips", json=request_value()).status_code
        == 404
    )
    clip_id = first.json["previewClipId"]
    assert client.post(f"/api/motion-preview-clips/{clip_id}/cancel").status_code == 202
    assert client.post(f"/api/motion-preview-clips/{clip_id}/cancel").status_code == 409


def test_motion_preview_metadata_readiness_and_capability_contract(client) -> None:
    metadata = client.get("/metadata")
    assert metadata.status_code == 200
    motion = metadata.json["motionPreviewClips"]
    assert motion["contractVersion"] == 1
    assert motion["minimumDurationSeconds"] == 0.5
    assert motion["maximumDurationSeconds"] == 5.0
    assert motion["outputProfile"] == {
        "maximumWidth": 960,
        "maximumHeight": 720,
        "maximumFramesPerSecond": 30,
        "videoCodec": "h264",
        "pixelFormat": "yuv420p",
        "audio": False,
    }
    assert motion["endpoints"]["create"].endswith("/preview-clips")
    readiness = client.get("/ready")
    assert readiness.status_code == 200
    assert "motionPreviewClips" in readiness.json["checks"]
    capabilities = client.get("/api/capabilities").json["capabilities"]
    by_slug = {item["slug"]: item for item in capabilities}
    assert by_slug["motion-preview-clips"]["exists"] is True
    assert by_slug["cancellable-motion-previews"]["exists"] is True
    assert by_slug["ephemeral-preview-cache"]["exists"] is True


@pytest.mark.ffmpeg
@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="FFmpeg and FFprobe are required for motion-preview integration.",
)
@pytest.mark.parametrize(
    ("size", "rate", "with_audio"),
    [("160x90", 24, True), ("90x160", 60, False)],
)
def test_real_motion_preview_profile_landscape_portrait_rate_and_audio(
    app,
    tmp_path: Path,
    size: str,
    rate: int,
    with_audio: bool,
) -> None:
    generated = tmp_path / f"generated-{size}-{rate}.mp4"
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size={size}:rate={rate}:duration=1.2",
    ]
    if with_audio:
        command.extend(
            [
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1.2",
            ]
        )
    command.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
    if with_audio:
        command.extend(["-c:a", "aac", "-shortest"])
    command.append(str(generated))
    subprocess.run(command, check=True, capture_output=True)
    source_metadata = probe_video(generated)
    repository = app.extensions["media_repository"]
    staged = repository.new_temporary_path(".mp4")
    shutil.copyfile(generated, staged)
    source = repository.create_video_source(
        staged_path=staged,
        extension="mp4",
        original_name=generated.name,
        container="mp4",
        mime_type="video/mp4",
        width=source_metadata.width,
        height=source_metadata.height,
        duration_seconds=source_metadata.duration_seconds,
        frame_rate=source_metadata.frame_rate,
        frame_count=source_metadata.frame_count,
        video_codec=source_metadata.video_codec,
        has_audio=source_metadata.has_audio,
        audio_codec=source_metadata.audio_codec,
        file_size=generated.stat().st_size,
        seed=73,
        pixel_format=source_metadata.pixel_format,
    )
    payload = MotionPreviewClipRequest.model_validate(
        request_value(
            timestampSeconds=0.6,
            beforeSeconds=0.4,
            afterSeconds=0.5,
        )
    )
    manager = MotionPreviewClipManager(
        repository,
        runtime_folder=tmp_path / f"real-runtime-{size}-{rate}",
        maximum_output_width=96,
        maximum_output_height=72,
    )
    manager.start()
    submitted = manager.submit(source, payload, window_for(source, payload))
    deadline = time.monotonic() + 20
    while True:
        ready = manager.get(submitted.snapshot.preview_clip_id)
        if ready.state.terminal or time.monotonic() >= deadline:
            break
        time.sleep(0.02)
    assert ready.state == MotionPreviewState.READY, ready.error
    assert ready.video_codec == "h264"
    assert ready.pixel_format == "yuv420p"
    assert ready.has_audio is False
    assert ready.width is not None and ready.width <= 96
    assert ready.height is not None and ready.height <= 72
    assert ready.frame_rate is not None and Fraction(ready.frame_rate) <= 30
    assert ready.frame_count is not None and ready.frame_count > 0
    assert ready.duration_seconds == pytest.approx(
        ready.actual_end_seconds - ready.actual_start_seconds, abs=0.1
    )
    with manager.lease_media(ready.preview_clip_id) as media:
        assert media.read_bytes()[4:8] == b"ftyp"
    cached = manager.submit(source, payload, window_for(source, payload))
    assert cached.ready_cache_hit and cached.snapshot.preview_clip_id == ready.preview_clip_id
    manager.shutdown()

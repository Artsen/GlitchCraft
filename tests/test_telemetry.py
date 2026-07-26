from __future__ import annotations

from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path

import pytest
from pydantic import ValidationError

from glitchcraft.errors import ExternalToolError
from glitchcraft.jobs.telemetry import (
    FinalizationProgressSnapshot,
    FrameProgressSnapshot,
    RuntimeVideoTelemetryStore,
    VideoJobPhase,
    VideoJobTimingSummary,
)
from glitchcraft.media.ffmpeg import (
    DIAGNOSTIC_LIMIT,
    _drain_diagnostics,
    finalize_video,
    iter_ffmpeg_progress,
    parse_ffmpeg_progress,
)


class FakeClock:
    def __init__(self) -> None:
        self.value = 100.0
        self.origin = datetime(2026, 7, 26, 6, tzinfo=UTC)

    def monotonic(self) -> float:
        return self.value

    def now(self) -> datetime:
        return self.origin + timedelta(seconds=self.value - 100)

    def advance(self, seconds: float) -> None:
        self.value += seconds


def store(clock: FakeClock) -> RuntimeVideoTelemetryStore:
    return RuntimeVideoTelemetryStore(monotonic=clock.monotonic, now=clock.now)


def create_runtime(
    telemetry: RuntimeVideoTelemetryStore,
    job_id: str = "job-one",
) -> None:
    telemetry.create(
        job_id,
        phase=VideoJobPhase.WAITING,
        progress=0,
        enabled_effect_types=["noise", "scan_lines"],
        audio_mode="preserve",
        attempt=1,
        recovered_after_restart=False,
        source_frame_rate="30000/1001",
        source_duration_seconds=10,
        total_frames=300,
    )


def frame(done: int, total: int | None = 300) -> FrameProgressSnapshot:
    return FrameProgressSnapshot(
        frames_processed=done,
        total_frames=total,
        current_frame_index=max(0, done - 1),
        source_frame_rate=30,
        processed_duration_seconds=done / 30,
    )


def test_queue_positions_are_runtime_only_and_caller_independent() -> None:
    clock = FakeClock()
    telemetry = store(clock)
    create_runtime(telemetry)
    create_runtime(telemetry, "job-two")
    telemetry.set_queue(
        ["job-one", "job-two"],
        active_workers=1,
        worker_concurrency=2,
        queue_capacity=4,
    )
    first = telemetry.snapshot("job-one")
    second = telemetry.snapshot("job-two")
    assert first is not None and first.queue_position == 1 and first.jobs_ahead == 0
    assert second is not None and second.queue_position == 2 and second.jobs_ahead == 1
    assert second.active_workers == 1 and second.worker_concurrency == 2
    telemetry.set_queue(
        ["job-one", "job-two"],
        active_workers=1,
        worker_concurrency=2,
        queue_capacity=4,
    )
    dumped = second.model_dump()
    dumped["enabled_effect_types"].append("static")
    assert telemetry.snapshot("job-two").enabled_effect_types == ["noise", "scan_lines"]  # type: ignore[union-attr]

    clock.advance(1)
    telemetry.set_queue(
        ["job-two"],
        active_workers=2,
        worker_concurrency=2,
        queue_capacity=4,
    )
    assert telemetry.snapshot("job-two").queue_position == 1  # type: ignore[union-attr]
    assert telemetry.snapshot("job-one").queue_position is None  # type: ignore[union-attr]
    telemetry.remove("job-one")
    assert telemetry.snapshot("job-one") is None


def test_frame_speed_eta_throttling_stale_and_terminal_summary() -> None:
    clock = FakeClock()
    telemetry = store(clock)
    create_runtime(telemetry)
    telemetry.transition("job-one", VideoJobPhase.APPLYING_EFFECTS, progress=5)

    clock.advance(0.1)
    assert not telemetry.update_frames("job-one", frame(1))
    early = telemetry.snapshot("job-one")
    assert early is not None
    assert early.current_frames_per_second is None
    assert early.estimated_remaining_seconds is None

    clock.advance(0.5)
    assert telemetry.update_frames("job-one", frame(22))
    active = telemetry.snapshot("job-one")
    assert active is not None
    assert active.frames_processed == 22
    assert active.current_frames_per_second == pytest.approx(42)
    assert active.average_frames_per_second == pytest.approx(22 / 0.6)
    assert active.estimated_remaining_seconds is not None
    assert 5 <= active.progress <= 89

    clock.advance(5)
    assert telemetry.snapshot("job-one").stale  # type: ignore[union-attr]
    assert telemetry.update_frames("job-one", frame(30))
    telemetry.transition("job-one", VideoJobPhase.VERIFYING_OUTPUT, progress=98)
    clock.advance(2)
    summary = telemetry.finish(
        "job-one",
        VideoJobPhase.COMPLETED,
        output_bytes=1234,
    )
    assert summary.frames_processed == 30
    assert summary.processing_duration_seconds == pytest.approx(5.6)
    assert summary.verification_duration_seconds == 2
    assert summary.output_bytes == 1234
    completed = telemetry.snapshot("job-one")
    assert completed is not None and not completed.stale
    assert completed.progress == 100 and completed.stage_elapsed_seconds == 0


def test_unknown_totals_progress_clamping_restart_and_failure_summary() -> None:
    clock = FakeClock()
    telemetry = store(clock)
    summary = VideoJobTimingSummary(
        terminal_phase=VideoJobPhase.CANCELED,
        total_duration_seconds=4,
    )
    telemetry.create(
        "restarted",
        phase=VideoJobPhase.WAITING,
        progress=150,
        enabled_effect_types=[],
        audio_mode="remove",
        attempt=2,
        recovered_after_restart=True,
        source_frame_rate=None,
        source_duration_seconds=None,
        frames_processed=8,
        timing_summary=summary,
    )
    restarted = telemetry.snapshot("restarted")
    assert restarted is not None
    assert restarted.progress == 100
    assert restarted.current_frames_per_second is None
    assert restarted.estimated_remaining_seconds is None
    assert restarted.timing_summary == summary

    telemetry.transition("restarted", VideoJobPhase.APPLYING_EFFECTS, progress=-4)
    clock.advance(1)
    assert telemetry.update_frames("restarted", frame(10, None))
    unknown = telemetry.snapshot("restarted")
    assert unknown is not None
    assert unknown.total_frames is None and unknown.estimated_remaining_seconds is None
    assert unknown.progress == 5
    failed = telemetry.finish(
        "restarted",
        VideoJobPhase.FAILED,
        error_code="video_processing_failed",
    )
    assert failed.terminal_phase == VideoJobPhase.FAILED
    assert failed.ended_during_phase == VideoJobPhase.APPLYING_EFFECTS
    assert failed.error_code == "video_processing_failed"
    with pytest.raises(ValueError):
        telemetry.finish("restarted", VideoJobPhase.SAVING_OUTPUT)


def test_transition_and_finalization_optional_metrics() -> None:
    clock = FakeClock()
    telemetry = store(clock)
    create_runtime(telemetry)
    telemetry.transition("job-one", VideoJobPhase.WAITING, attempt=3)
    waiting = telemetry.snapshot("job-one")
    assert waiting is not None and waiting.attempt == 3

    telemetry.transition("job-one", VideoJobPhase.FINALIZING_OUTPUT, progress=90)
    telemetry.update_finalization("job-one", FinalizationProgressSnapshot())
    unknown = telemetry.snapshot("job-one")
    assert unknown is not None
    assert unknown.encoded_duration_seconds is None
    assert unknown.estimated_remaining_seconds is None

    telemetry.update_finalization(
        "job-one",
        FinalizationProgressSnapshot(
            encoded_frame=200,
            encoded_frames_per_second=45,
            encoded_duration_seconds=8,
            encode_speed=2,
            output_bytes=8192,
        ),
    )
    finalizing = telemetry.snapshot("job-one")
    assert finalizing is not None
    assert finalizing.progress == 95
    assert finalizing.estimated_remaining_seconds == 1
    assert finalizing.output_bytes == 8192


def test_high_frequency_updates_are_throttled_and_samples_are_bounded() -> None:
    clock = FakeClock()
    telemetry = store(clock)
    create_runtime(telemetry)
    telemetry.transition("job-one", VideoJobPhase.APPLYING_EFFECTS, progress=5)
    published = 0
    for done in range(1, 1001):
        clock.advance(0.01)
        published += telemetry.update_frames("job-one", frame(done, 1000))
    assert published <= 41
    assert len(telemetry._entries["job-one"].samples) <= 32
    assert telemetry.snapshot("job-one").frames_processed == 1000  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "model",
    [
        lambda: FrameProgressSnapshot(
            frames_processed=-1,
            current_frame_index=0,
        ),
        lambda: FrameProgressSnapshot(
            frames_processed=1,
            current_frame_index=0,
            source_frame_rate=float("nan"),
        ),
        lambda: FinalizationProgressSnapshot(encode_speed=0),
        lambda: FinalizationProgressSnapshot(encoded_duration_seconds=float("inf")),
        lambda: VideoJobTimingSummary(
            terminal_phase=VideoJobPhase.FAILED,
            total_duration_seconds=float("nan"),
        ),
    ],
)
def test_telemetry_contract_rejects_negative_and_nonfinite_values(model) -> None:
    with pytest.raises(ValidationError):
        model()


def test_optional_telemetry_values_remain_unknown() -> None:
    progress = FrameProgressSnapshot(
        frames_processed=1,
        current_frame_index=0,
        source_frame_rate=None,
        processed_duration_seconds=None,
    )
    summary = VideoJobTimingSummary(
        terminal_phase=VideoJobPhase.CANCELED,
        total_duration_seconds=None,
    )
    assert progress.source_frame_rate is None
    assert summary.total_duration_seconds is None


def test_milestones_require_timezone() -> None:
    from glitchcraft.jobs.telemetry import VideoJobMilestone

    with pytest.raises(ValidationError):
        VideoJobMilestone(
            phase=VideoJobPhase.WAITING,
            timestamp=datetime(2026, 7, 26, 6),
            progress=0,
        )


def test_ffmpeg_progress_parser_handles_blocks_fallbacks_and_bad_values() -> None:
    snapshots = list(
        iter_ffmpeg_progress(
            iter(
                [
                    "frame=42\r\n",
                    "fps=27.8\n",
                    "out_time=00:00:01.500000\n",
                    "speed=1.25x\n",
                    "total_size=4096\n",
                    "unknown=value\n",
                    "progress=continue\n",
                    "frame=bad\n",
                    "fps=nan\n",
                    "out_time_us=2500000\n",
                    "speed=0x\n",
                    "progress=end\n",
                ]
            )
        )
    )
    assert len(snapshots) == 2
    assert snapshots[0].encoded_frame == 42
    assert snapshots[0].encoded_frames_per_second == 27.8
    assert snapshots[0].encoded_duration_seconds == 1.5
    assert snapshots[0].encode_speed == 1.25
    assert snapshots[0].output_bytes == 4096
    assert snapshots[1].encoded_frame is None
    assert snapshots[1].encoded_duration_seconds == 2.5
    assert snapshots[1].encode_speed is None

    fallback = parse_ffmpeg_progress({"out_time_ms": "750000", "speed": "garbage"})
    assert fallback.encoded_duration_seconds == 0.75
    assert fallback.encode_speed is None
    assert parse_ffmpeg_progress({"out_time": "bad"}).encoded_duration_seconds is None
    assert list(iter_ffmpeg_progress(iter(["partial", "\n", "progress=end\n"])))


def test_diagnostic_reader_is_bounded() -> None:
    diagnostics: list[str] = []
    _drain_diagnostics(StringIO("x" * (DIAGNOSTIC_LIMIT * 3)), diagnostics)
    assert len(diagnostics[0]) == DIAGNOSTIC_LIMIT


class ProgressProcess:
    def __init__(self, returncode: int = 0) -> None:
        self.stdout = StringIO(
            "frame=10\nfps=20\nout_time=00:00:00.500000\n"
            "speed=1.5x\ntotal_size=1000\nprogress=end\n"
        )
        self.stderr = StringIO("diagnostic\n" * 1000)
        self.returncode: int | None = None
        self.final_returncode = returncode
        self.poll_count = 0

    def poll(self) -> int | None:
        self.poll_count += 1
        if self.poll_count > 1:
            self.returncode = self.final_returncode
        return self.returncode

    def terminate(self) -> None:
        self.returncode = -1

    def kill(self) -> None:
        self.returncode = -9

    def wait(self, timeout: float) -> int:
        return self.returncode or 0


def test_finalizer_drains_interleaved_progress_and_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    process = ProgressProcess()
    command: list[str] = []

    def popen(args, **_kwargs):
        command.extend(args)
        return process

    monkeypatch.setattr("glitchcraft.media.ffmpeg.subprocess.Popen", popen)
    monkeypatch.setattr("glitchcraft.media.ffmpeg.time.sleep", lambda _seconds: None)
    updates: list[FinalizationProgressSnapshot] = []
    finalize_video(
        tmp_path / "intermediate.mp4",
        tmp_path / "source.mp4",
        tmp_path / "output.mp4",
        preserve_audio=True,
        cancellation_check=lambda: False,
        progress_hook=updates.append,
    )
    assert "-progress" in command and "pipe:1" in command and "-nostats" in command
    assert updates and updates[-1].encoded_frame == 10
    assert updates[-1].encode_speed == 1.5

    failed = ProgressProcess(returncode=1)
    monkeypatch.setattr(
        "glitchcraft.media.ffmpeg.subprocess.Popen",
        lambda *_args, **_kwargs: failed,
    )
    with pytest.raises(ExternalToolError):
        finalize_video(
            tmp_path / "intermediate.mp4",
            tmp_path / "source.mp4",
            tmp_path / "output.mp4",
            preserve_audio=False,
            cancellation_check=lambda: False,
        )

"""FFmpeg invocation isolated from route and effect code."""

import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Thread
from typing import TextIO

from glitchcraft.errors import ExternalToolError, ProcessingCanceled
from glitchcraft.jobs.telemetry import FinalizationProgressSnapshot

DIAGNOSTIC_LIMIT = 4096


def _finite_nonnegative(value: str) -> float | None:
    try:
        parsed = float(value)
    except ValueError:
        return None
    if parsed < 0 or parsed != parsed or parsed in {float("inf"), float("-inf")}:
        return None
    return parsed


def _positive(value: str) -> float | None:
    parsed = _finite_nonnegative(value)
    return parsed if parsed is not None and parsed > 0 else None


def _encoded_seconds(values: dict[str, str]) -> float | None:
    out_time = values.get("out_time")
    if out_time:
        try:
            hours, minutes, seconds = out_time.split(":", 2)
            parsed = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
            if parsed >= 0:
                return parsed
        except (TypeError, ValueError):
            pass
    for key in ("out_time_us", "out_time_ms"):
        raw = values.get(key)
        if raw is not None:
            fallback = _finite_nonnegative(raw)
            if fallback is not None:
                # FFmpeg's historical out_time_ms key is expressed in microseconds.
                return fallback / 1_000_000
    return None


def parse_ffmpeg_progress(values: dict[str, str]) -> FinalizationProgressSnapshot:
    """Normalize one FFmpeg program-progress block without exposing raw fields."""

    frame_value = _finite_nonnegative(values.get("frame", ""))
    size_value = _finite_nonnegative(values.get("total_size", ""))
    speed_text = values.get("speed", "")
    speed = _positive(speed_text[:-1]) if speed_text.endswith("x") else None
    return FinalizationProgressSnapshot(
        encoded_frame=int(frame_value) if frame_value is not None else None,
        encoded_frames_per_second=_finite_nonnegative(values.get("fps", "")),
        encoded_duration_seconds=_encoded_seconds(values),
        encode_speed=speed,
        output_bytes=int(size_value) if size_value is not None else None,
    )


def iter_ffmpeg_progress(lines: Iterator[str]) -> Iterator[FinalizationProgressSnapshot]:
    """Yield normalized snapshots for complete progress blocks."""

    block: dict[str, str] = {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key == "progress":
            yield parse_ffmpeg_progress(block)
            block = {}
        else:
            block[key] = value


def _read_progress(
    stream: TextIO,
    updates: Queue[FinalizationProgressSnapshot],
) -> None:
    for snapshot in iter_ffmpeg_progress(iter(stream.readline, "")):
        try:
            updates.put_nowait(snapshot)
        except Full:
            with suppress(Empty):
                updates.get_nowait()
            updates.put_nowait(snapshot)


def _drain_diagnostics(stream: TextIO, diagnostics: list[str]) -> None:
    retained = ""
    while chunk := stream.read(1024):
        retained = (retained + chunk)[-DIAGNOSTIC_LIMIT:]
    diagnostics.append(retained)


def finalize_video(
    intermediate_path: Path,
    source_path: Path,
    output_path: Path,
    *,
    preserve_audio: bool,
    cancellation_check: Callable[[], bool],
    progress_hook: Callable[[FinalizationProgressSnapshot], None] | None = None,
) -> None:
    """Create the browser-safe H.264/AAC MP4 while allowing prompt cancellation."""

    command = ["ffmpeg", "-y", "-i", str(intermediate_path)]
    if preserve_audio:
        command.extend(["-i", str(source_path), "-map", "0:v:0", "-map", "1:a:0?"])
    command.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23"])
    if preserve_audio:
        command.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
    else:
        command.append("-an")
    command.extend(
        [
            "-movflags",
            "+faststart",
            "-progress",
            "pipe:1",
            "-nostats",
            str(output_path),
        ]
    )
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except OSError as exc:
        raise ExternalToolError("FFmpeg could not be started.") from exc
    updates: Queue[FinalizationProgressSnapshot] = Queue(maxsize=32)
    diagnostics: list[str] = []
    readers: list[Thread] = []
    stdout = getattr(process, "stdout", None)
    stderr = getattr(process, "stderr", None)
    if stdout is not None:
        readers.append(
            Thread(
                target=_read_progress,
                args=(stdout, updates),
                name="glitchcraft-ffmpeg-progress",
                daemon=True,
            )
        )
    if stderr is not None:
        readers.append(
            Thread(
                target=_drain_diagnostics,
                args=(stderr, diagnostics),
                name="glitchcraft-ffmpeg-diagnostics",
                daemon=True,
            )
        )
    for reader in readers:
        reader.start()
    try:
        while process.poll() is None:
            while True:
                try:
                    snapshot = updates.get_nowait()
                except Empty:
                    break
                if progress_hook is not None:
                    progress_hook(snapshot)
            if cancellation_check():
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                raise ProcessingCanceled("Video finalization was canceled.")
            time.sleep(0.05)
        for reader in readers:
            reader.join(timeout=1)
        while True:
            try:
                snapshot = updates.get_nowait()
            except Empty:
                break
            if progress_hook is not None:
                progress_hook(snapshot)
        if process.returncode:
            raise ExternalToolError("Video finalization failed.")
    finally:
        if process.poll() is None:
            process.kill()
        if process.returncode:
            output_path.unlink(missing_ok=True)


def finalize_motion_preview(
    intermediate_path: Path,
    output_path: Path,
    *,
    output_frame_rate: str,
    cancellation_check: Callable[[], bool],
    progress_hook: Callable[[FinalizationProgressSnapshot], None] | None = None,
) -> None:
    """Create a muted, bounded-rate H.264/yuv420p fast-start preview."""

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(intermediate_path),
        "-vf",
        f"fps={output_frame_rate}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "25",
        "-preset",
        "veryfast",
        "-an",
        "-movflags",
        "+faststart",
        "-progress",
        "pipe:1",
        "-nostats",
        str(output_path),
    ]
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except OSError as exc:
        raise ExternalToolError("FFmpeg could not be started.") from exc
    updates: Queue[FinalizationProgressSnapshot] = Queue(maxsize=32)
    diagnostics: list[str] = []
    readers: list[Thread] = []
    if process.stdout is not None:
        readers.append(
            Thread(
                target=_read_progress,
                args=(process.stdout, updates),
                name="glitchcraft-motion-preview-progress",
                daemon=True,
            )
        )
    if process.stderr is not None:
        readers.append(
            Thread(
                target=_drain_diagnostics,
                args=(process.stderr, diagnostics),
                name="glitchcraft-motion-preview-diagnostics",
                daemon=True,
            )
        )
    for reader in readers:
        reader.start()
    try:
        while process.poll() is None:
            while True:
                try:
                    snapshot = updates.get_nowait()
                except Empty:
                    break
                if progress_hook is not None:
                    progress_hook(snapshot)
            if cancellation_check():
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                raise ProcessingCanceled("Motion preview finalization was canceled.")
            time.sleep(0.05)
        for reader in readers:
            reader.join(timeout=1)
        while True:
            try:
                snapshot = updates.get_nowait()
            except Empty:
                break
            if progress_hook is not None:
                progress_hook(snapshot)
        if process.returncode:
            raise ExternalToolError("Motion preview finalization failed.")
    finally:
        if process.poll() is None:
            process.kill()
        if process.returncode:
            output_path.unlink(missing_ok=True)


def reencode_for_browser(input_path: Path) -> None:
    temporary_path = input_path.with_name(f"{input_path.stem}_h264.mp4")
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-c:v",
        "libx264",
        "-crf",
        "23",
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        str(temporary_path),
    ]
    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
        temporary_path.replace(input_path)
    except (OSError, subprocess.CalledProcessError) as exc:
        temporary_path.unlink(missing_ok=True)
        raise ExternalToolError("Video re-encoding failed.") from exc

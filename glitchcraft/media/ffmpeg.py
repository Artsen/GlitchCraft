"""FFmpeg invocation isolated from route and effect code."""

import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from glitchcraft.errors import ExternalToolError, ProcessingCanceled

DIAGNOSTIC_LIMIT = 4096


def finalize_video(
    intermediate_path: Path,
    source_path: Path,
    output_path: Path,
    *,
    preserve_audio: bool,
    cancellation_check: Callable[[], bool],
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
    command.extend(["-movflags", "+faststart", str(output_path)])
    with tempfile.TemporaryFile() as diagnostics:
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.DEVNULL,
                stderr=diagnostics,
            )
        except OSError as exc:
            raise ExternalToolError("FFmpeg could not be started.") from exc
        try:
            while process.poll() is None:
                if cancellation_check():
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    raise ProcessingCanceled("Video finalization was canceled.")
                time.sleep(0.05)
            if process.returncode:
                diagnostics.seek(0, 2)
                diagnostics.seek(max(0, diagnostics.tell() - DIAGNOSTIC_LIMIT))
                diagnostics.read(DIAGNOSTIC_LIMIT)
                raise ExternalToolError("Video finalization failed.")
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

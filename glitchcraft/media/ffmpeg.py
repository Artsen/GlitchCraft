"""FFmpeg invocation isolated from route and effect code."""

import subprocess
from pathlib import Path

from glitchcraft.errors import ExternalToolError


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

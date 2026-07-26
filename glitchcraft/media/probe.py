"""Strict FFprobe adapter for persisted video metadata."""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from glitchcraft.errors import ExternalToolError, MediaReadError


class VideoMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    container: str
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    duration_seconds: float = Field(gt=0)
    frame_rate: str
    frame_count: int | None = Field(default=None, ge=1)
    video_codec: str = Field(min_length=1)
    pixel_format: str | None = None
    has_audio: bool
    audio_codec: str | None = None
    rotation: int = 0

    @field_validator("rotation")
    @classmethod
    def reject_rotation(cls, value: int) -> int:
        if value % 360:
            raise ValueError("rotated video streams are not supported")
        return 0


def _rate(value: object) -> str:
    try:
        rate = Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise MediaReadError("The video frame rate is invalid.") from exc
    if rate <= 0 or float(rate) > 240:
        raise MediaReadError("The video frame rate is unsupported.")
    return f"{rate.numerator}/{rate.denominator}"


def probe_video(path: Path, *, timeout: float = 15) -> VideoMetadata:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(
            command, check=True, capture_output=True, text=True, timeout=timeout
        )
    except FileNotFoundError as exc:
        raise ExternalToolError("FFprobe is not installed or is not on PATH.") from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        raise MediaReadError("The uploaded video could not be inspected.") from exc
    try:
        payload: dict[str, Any] = json.loads(result.stdout)
        streams = payload["streams"]
        video = next(stream for stream in streams if stream.get("codec_type") == "video")
        audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
        tags = video.get("tags") or {}
        side_data = video.get("side_data_list") or []
        rotation = int(
            tags.get(
                "rotate",
                next(
                    (item["rotation"] for item in side_data if item.get("rotation") is not None),
                    0,
                ),
            )
        )
        format_name = str(payload["format"]["format_name"]).split(",")[0]
        aliases = {
            "matroska": "mkv",
            "webm": "mkv",
            "quicktime": "mov",
        }
        container = aliases.get(format_name, format_name)
        duration = float(video.get("duration") or payload["format"]["duration"])
        frame_count_value = video.get("nb_frames")
        value = {
            "container": container,
            "width": int(video["width"]),
            "height": int(video["height"]),
            "duration_seconds": duration,
            "frame_rate": _rate(video.get("avg_frame_rate") or video["r_frame_rate"]),
            "frame_count": int(frame_count_value) if frame_count_value else None,
            "video_codec": str(video["codec_name"]),
            "pixel_format": video.get("pix_fmt"),
            "has_audio": audio is not None,
            "audio_codec": str(audio["codec_name"]) if audio else None,
            "rotation": rotation,
        }
        return VideoMetadata.model_validate(value)
    except (KeyError, StopIteration, TypeError, ValueError, ValidationError) as exc:
        raise MediaReadError("The video metadata is incomplete or unsupported.") from exc

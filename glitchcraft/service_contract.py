"""Machine-readable Craft discovery and runtime capability metadata."""

from __future__ import annotations

import shutil
from typing import Any

from glitchcraft.effects.registry import EFFECT_REGISTRY
from glitchcraft.media.image_io import SUPPORTED_IMAGE_FORMATS

CAPABILITY_SLUGS = (
    "image-effects",
    "video-effects",
    "seeded-effects",
    "ordered-effect-recipes",
    "inline-image-preview",
    "image-export",
    "persistent-image-library",
)
SUPPORTED_VIDEO_EXTENSIONS = ("avi", "mkv", "mov", "mp4")


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def ffprobe_available() -> bool:
    return shutil.which("ffprobe") is not None


def image_formats() -> list[dict[str, Any]]:
    return [
        {
            "format": image_format,
            "mimeType": values[0],
            "extensions": sorted(values[1]),
        }
        for image_format, values in SUPPORTED_IMAGE_FORMATS.items()
    ]


def effect_metadata() -> list[dict[str, Any]]:
    return [
        {
            "type": definition.type.value,
            "name": definition.display_name,
            "mediaTypes": list(definition.media_types),
            "stochastic": definition.stochastic,
        }
        for definition in EFFECT_REGISTRY.values()
    ]


def capability_details(*, storage_available: bool) -> list[dict[str, Any]]:
    video_ready = ffmpeg_available()
    return [
        {"slug": "image-effects", "exists": True, "available": True, "optional": False},
        {
            "slug": "video-effects",
            "exists": True,
            "available": video_ready,
            "optional": True,
        },
        {"slug": "seeded-effects", "exists": True, "available": True, "optional": False},
        {
            "slug": "ordered-effect-recipes",
            "exists": True,
            "available": True,
            "optional": False,
        },
        {
            "slug": "inline-image-preview",
            "exists": True,
            "available": storage_available,
            "optional": False,
        },
        {
            "slug": "image-export",
            "exists": True,
            "available": storage_available,
            "optional": False,
        },
        {
            "slug": "persistent-image-library",
            "exists": True,
            "available": storage_available,
            "optional": False,
        },
        {"slug": "video-preview", "exists": True, "available": True, "optional": True},
        {
            "slug": "video-full-processing",
            "exists": True,
            "available": video_ready,
            "optional": True,
        },
    ]

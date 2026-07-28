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
    "persistent-video-library",
    "bounded-video-jobs",
    "video-job-cancellation",
    "video-render-telemetry",
    "temporal-effect-modulation",
    "deterministic-effect-schedules",
    "effect-envelopes",
    "coherent-effect-variation",
    "timestamp-video-preview",
    "audio-preserving-video-export",
    "http-range-video-streaming",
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
            "temporalSupport": True,
            "intensityScaling": definition.intensity_scaling,
            "naturalVideoDefaults": {
                "timing": definition.temporal_defaults.timing.model_dump(
                    by_alias=True, mode="json"
                ),
                "envelope": definition.temporal_defaults.envelope.model_dump(
                    by_alias=True, mode="json"
                ),
                "variation": {
                    name: specification.model_dump(by_alias=True, mode="json")
                    for name, specification in definition.temporal_defaults.variation.items()
                },
            },
            "variationChannels": {
                name: {
                    "supportedModes": [mode.value for mode in channel.supported_modes],
                    "default": channel.default.model_dump(by_alias=True, mode="json"),
                }
                for name, channel in definition.variation_channels.items()
            },
        }
        for definition in EFFECT_REGISTRY.values()
    ]


def capability_details(
    *, storage_available: bool, video_manager_running: bool = True
) -> list[dict[str, Any]]:
    video_ready = ffmpeg_available() and ffprobe_available() and storage_available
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
        {
            "slug": "persistent-video-library",
            "exists": True,
            "available": video_ready,
            "optional": True,
        },
        {
            "slug": "bounded-video-jobs",
            "exists": True,
            "available": video_ready,
            "optional": True,
        },
        {
            "slug": "video-job-cancellation",
            "exists": True,
            "available": video_ready,
            "optional": True,
        },
        {
            "slug": "video-render-telemetry",
            "exists": True,
            "available": video_ready and video_manager_running,
            "optional": True,
        },
        *[
            {
                "slug": slug,
                "exists": True,
                "available": video_ready,
                "optional": True,
            }
            for slug in (
                "temporal-effect-modulation",
                "deterministic-effect-schedules",
                "effect-envelopes",
                "coherent-effect-variation",
            )
        ],
        {
            "slug": "timestamp-video-preview",
            "exists": True,
            "available": video_ready,
            "optional": True,
        },
        {
            "slug": "audio-preserving-video-export",
            "exists": True,
            "available": video_ready,
            "optional": True,
        },
        {
            "slug": "http-range-video-streaming",
            "exists": True,
            "available": storage_available,
            "optional": True,
        },
        {
            "slug": "video-preview",
            "exists": True,
            "available": video_ready,
            "optional": True,
        },
        {
            "slug": "video-full-processing",
            "exists": True,
            "available": video_ready,
            "optional": True,
        },
    ]

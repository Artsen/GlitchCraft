"""Strict contract and source-window normalization for motion-preview clips."""

from __future__ import annotations

import json
import math
from typing import Annotated, ClassVar, Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from glitchcraft.contracts.effects import ContractModel, RecipeDocument
from glitchcraft.effects.temporal import MediaTimelineContext
from glitchcraft.version import (
    MOTION_PREVIEW_CLIP_CONTRACT_VERSION as MOTION_PREVIEW_CLIP_CONTRACT_VERSION,
)

MOTION_PREVIEW_MIN_DURATION_SECONDS = 0.5
MOTION_PREVIEW_MAX_DURATION_SECONDS = 5.0


class MotionPreviewClipRequest(ContractModel):
    """Versioned user request containing no paths, commands, or output options."""

    contract_version: Literal[1] = Field(default=1, alias="contractVersion")
    recipe: RecipeDocument
    timestamp_seconds: Annotated[float, Field(alias="timestampSeconds", ge=0)]
    before_seconds: Annotated[float, Field(alias="beforeSeconds", ge=0)] = 1.0
    after_seconds: Annotated[float, Field(alias="afterSeconds", ge=0)] = 2.0
    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        populate_by_name=True,
    )

    @field_validator("timestamp_seconds", "before_seconds", "after_seconds")
    @classmethod
    def validate_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("motion preview timing values must be finite")
        return value

    @model_validator(mode="after")
    def validate_requested_duration(self) -> MotionPreviewClipRequest:
        total = self.before_seconds + self.after_seconds
        if total < MOTION_PREVIEW_MIN_DURATION_SECONDS:
            raise ValueError(
                f"motion preview duration must be at least "
                f"{MOTION_PREVIEW_MIN_DURATION_SECONDS} seconds"
            )
        if total > MOTION_PREVIEW_MAX_DURATION_SECONDS:
            raise ValueError(
                f"motion preview duration cannot exceed "
                f"{MOTION_PREVIEW_MAX_DURATION_SECONDS:g} seconds"
            )
        return self

    def canonical_recipe_json(self) -> str:
        """Return the stable recipe representation used by cache-key construction."""

        return json.dumps(
            self.recipe.model_dump(mode="json", by_alias=True),
            sort_keys=True,
            separators=(",", ":"),
        )


class MotionPreviewWindow(ContractModel):
    """A frame-exact, full-source window with an exclusive end."""

    source_start_frame: Annotated[int, Field(alias="sourceStartFrame", ge=0)]
    source_end_frame: Annotated[int, Field(alias="sourceEndFrame", ge=1)]
    anchor_frame: Annotated[int, Field(alias="anchorFrame", ge=0)]
    actual_start_seconds: Annotated[float, Field(alias="actualStartSeconds", ge=0)]
    actual_end_seconds: Annotated[float, Field(alias="actualEndSeconds", gt=0)]
    anchor_seconds: Annotated[float, Field(alias="anchorSeconds", ge=0)]
    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=True,
    )

    @property
    def frame_count(self) -> int:
        return self.source_end_frame - self.source_start_frame

    @property
    def duration_seconds(self) -> float:
        return self.actual_end_seconds - self.actual_start_seconds


def normalize_motion_preview_window(
    payload: MotionPreviewClipRequest,
    timeline: MediaTimelineContext,
) -> MotionPreviewWindow:
    """Clip a request to the source without shifting its opposite edge."""

    if payload.timestamp_seconds >= timeline.duration_seconds:
        raise ValueError("timestampSeconds must be inside the source duration")
    requested_start = max(0.0, payload.timestamp_seconds - payload.before_seconds)
    requested_end = min(
        timeline.duration_seconds,
        payload.timestamp_seconds + payload.after_seconds,
    )
    start_frame = timeline.start_frame(requested_start)
    end_frame = timeline.end_frame(requested_end)
    if end_frame - start_frame < 2:
        raise ValueError("motion preview window must contain at least two source frames")
    anchor_frame = min(
        end_frame - 1,
        max(start_frame, timeline.start_frame(payload.timestamp_seconds)),
    )
    return MotionPreviewWindow(
        source_start_frame=start_frame,
        source_end_frame=end_frame,
        anchor_frame=anchor_frame,
        actual_start_seconds=timeline.frame_seconds(start_frame),
        actual_end_seconds=min(timeline.duration_seconds, timeline.frame_seconds(end_frame)),
        anchor_seconds=payload.timestamp_seconds,
    )

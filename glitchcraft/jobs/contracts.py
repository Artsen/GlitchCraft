"""Strict request contracts for the persistent video workflow."""

from math import isfinite

from pydantic import BaseModel, ConfigDict, Field, field_validator

from glitchcraft.contracts.effects import RecipeDocument, RecipeV2
from glitchcraft.storage.contracts import AudioMode


class VideoRequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VideoPreviewRequest(VideoRequestModel):
    recipe: RecipeDocument
    timestamp_seconds: float = Field(alias="timestampSeconds", ge=0)

    @field_validator("timestamp_seconds")
    @classmethod
    def finite_timestamp(cls, value: float) -> float:
        if not isfinite(value):
            raise ValueError("timestamp must be finite")
        return value


class VideoJobRequest(VideoRequestModel):
    recipe: RecipeDocument
    audio_mode: AudioMode = Field(default=AudioMode.PRESERVE, alias="audioMode")


class EffectScheduleRequest(VideoRequestModel):
    recipe: RecipeV2

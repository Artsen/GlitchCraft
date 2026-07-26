"""Validation and translation for the legacy Flask request shape."""

from __future__ import annotations

import secrets
from typing import Annotated, Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from glitchcraft.contracts.effects import MAX_SEED, EffectInstance, Recipe


class LegacyParameters(BaseModel):
    """Current flat UI parameters, translated once into an ordered recipe."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    amount: Annotated[float, Field(ge=0, le=100)] = 10
    strength: Annotated[int, Field(ge=0, le=100)] = 10
    pixel_size: Annotated[int, Field(ge=1, le=500)] = 1
    monochromatic: bool = False
    glitch: bool = False
    distortion: bool = False
    color_bleed: bool = False
    scan_lines: bool = False
    static: bool = False
    flicker: bool = False
    glitch_count: Annotated[int, Field(ge=0, le=100)] = 10
    glitch_shift: Annotated[int, Field(ge=0, le=1000)] = 20
    distortion_x: Annotated[int, Field(ge=0, le=2000)] = 20
    distortion_y: Annotated[int, Field(ge=0, le=2000)] = 20
    color_bleed_shift: Annotated[int, Field(ge=0, le=1000)] = 2
    scan_line_gap: Annotated[int, Field(ge=1, le=1000)] = 4
    scan_line_darkness: Annotated[float, Field(ge=0, le=1)] = 0.7
    static_intensity: Annotated[float, Field(ge=0, le=1)] = 0.02
    flicker_min: Annotated[float, Field(ge=0, le=4)] = 0.95
    flicker_max: Annotated[float, Field(ge=0, le=4)] = 1.05
    seed: Annotated[int | None, Field(ge=0, le=MAX_SEED)] = None

    @model_validator(mode="after")
    def validate_flicker(self) -> LegacyParameters:
        if self.flicker_min > self.flicker_max:
            raise ValueError("flicker_min must be less than or equal to flicker_max")
        return self

    def to_recipe(self) -> Recipe:
        seed = self.seed if self.seed is not None else secrets.randbelow(MAX_SEED + 1)
        effects = [
            EffectInstance(
                id="legacy-noise",
                type="noise",
                parameters={
                    "amount": self.amount,
                    "strength": self.strength,
                    "monochromatic": self.monochromatic,
                },
            ),
            EffectInstance(
                id="legacy-pixelation",
                type="pixelation",
                enabled=self.pixel_size > 1,
                parameters={"pixel_size": self.pixel_size},
            ),
            EffectInstance(
                id="legacy-horizontal-glitch",
                type="horizontal_glitch",
                enabled=self.glitch,
                parameters={"count": self.glitch_count, "shift": self.glitch_shift},
            ),
            EffectInstance(
                id="legacy-distortion",
                type="frame_shift",
                enabled=self.distortion,
                parameters={"max_x": self.distortion_x, "max_y": self.distortion_y},
            ),
            EffectInstance(
                id="legacy-color-bleed",
                type="color_bleed",
                enabled=self.color_bleed,
                parameters={"max_shift": self.color_bleed_shift},
            ),
            EffectInstance(
                id="legacy-scan-lines",
                type="scan_lines",
                enabled=self.scan_lines,
                parameters={
                    "gap": self.scan_line_gap,
                    "darkness": self.scan_line_darkness,
                },
            ),
            EffectInstance(
                id="legacy-static",
                type="static",
                enabled=self.static,
                parameters={"intensity": self.static_intensity},
            ),
            EffectInstance(
                id="legacy-flicker",
                type="flicker",
                enabled=self.flicker,
                parameters={"minimum": self.flicker_min, "maximum": self.flicker_max},
            ),
        ]
        return Recipe(seed=seed, effects=effects)

    def response_fields(self, seed: int) -> dict[str, Any]:
        fields = self.model_dump(exclude={"seed"})
        fields["seed"] = seed
        return fields


class FullVideoRequest(LegacyParameters):
    input_file: Annotated[str, Field(min_length=1, max_length=255)]
    output_file: Annotated[str, Field(min_length=1, max_length=255)]


class UploadMode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["image", "video"]

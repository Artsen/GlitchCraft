"""Strict, versioned contracts for deterministic effect recipes."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_SEED = (1 << 63) - 1


class ContractModel(BaseModel):
    """Base contract which rejects fields that the engine does not understand."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class EffectType(StrEnum):
    NOISE = "noise"
    PIXELATION = "pixelation"
    HORIZONTAL_GLITCH = "horizontal_glitch"
    FRAME_SHIFT = "frame_shift"
    COLOR_BLEED = "color_bleed"
    SCAN_LINES = "scan_lines"
    STATIC = "static"
    FLICKER = "flicker"


class NoiseParameters(ContractModel):
    amount: Annotated[float, Field(ge=0, le=100)] = 10
    strength: Annotated[int, Field(ge=0, le=100)] = 10
    monochromatic: bool = False


class PixelationParameters(ContractModel):
    pixel_size: Annotated[int, Field(ge=1, le=500)] = 1


class HorizontalGlitchParameters(ContractModel):
    count: Annotated[int, Field(ge=0, le=100)] = 10
    shift: Annotated[int, Field(ge=0, le=1000)] = 20


class FrameShiftParameters(ContractModel):
    max_x: Annotated[int, Field(ge=0, le=2000)] = 20
    max_y: Annotated[int, Field(ge=0, le=2000)] = 20


class ColorBleedParameters(ContractModel):
    max_shift: Annotated[int, Field(ge=0, le=1000)] = 2


class ScanLinesParameters(ContractModel):
    gap: Annotated[int, Field(ge=1, le=1000)] = 4
    darkness: Annotated[float, Field(ge=0, le=1)] = 0.7


class StaticParameters(ContractModel):
    intensity: Annotated[float, Field(ge=0, le=1)] = 0.02


class FlickerParameters(ContractModel):
    minimum: Annotated[float, Field(ge=0, le=4)] = 0.95
    maximum: Annotated[float, Field(ge=0, le=4)] = 1.05

    @model_validator(mode="after")
    def validate_range(self) -> FlickerParameters:
        if self.minimum > self.maximum:
            raise ValueError("minimum must be less than or equal to maximum")
        return self


ParameterModel = (
    NoiseParameters
    | PixelationParameters
    | HorizontalGlitchParameters
    | FrameShiftParameters
    | ColorBleedParameters
    | ScanLinesParameters
    | StaticParameters
    | FlickerParameters
)

PARAMETER_MODELS: dict[EffectType, type[ContractModel]] = {
    EffectType.NOISE: NoiseParameters,
    EffectType.PIXELATION: PixelationParameters,
    EffectType.HORIZONTAL_GLITCH: HorizontalGlitchParameters,
    EffectType.FRAME_SHIFT: FrameShiftParameters,
    EffectType.COLOR_BLEED: ColorBleedParameters,
    EffectType.SCAN_LINES: ScanLinesParameters,
    EffectType.STATIC: StaticParameters,
    EffectType.FLICKER: FlickerParameters,
}


class EffectInstance(ContractModel):
    id: Annotated[str, Field(min_length=1, max_length=128)]
    type: EffectType
    enabled: bool = True
    parameters: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_parameters(self) -> EffectInstance:
        model_type = PARAMETER_MODELS[self.type]
        validated = model_type.model_validate(self.parameters)
        object.__setattr__(self, "parameters", validated.model_dump())
        return self

    def parameter_model(self) -> ParameterModel:
        return PARAMETER_MODELS[self.type].model_validate(self.parameters)  # type: ignore[return-value]


class Recipe(ContractModel):
    schema_version: Annotated[int, Field(alias="schemaVersion", ge=1, le=1)] = 1
    seed: Annotated[int, Field(ge=0, le=MAX_SEED)]
    effects: list[EffectInstance] = Field(default_factory=list)

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        populate_by_name=True,
    )

    @model_validator(mode="after")
    def validate_unique_ids(self) -> Recipe:
        ids = [effect.id for effect in self.effects]
        if len(ids) != len(set(ids)):
            raise ValueError("effect instance IDs must be unique")
        return self

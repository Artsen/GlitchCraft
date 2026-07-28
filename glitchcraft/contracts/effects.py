"""Strict, versioned contracts for deterministic effect recipes."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, ClassVar, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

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
    schema_version: Literal[1] = Field(default=1, alias="schemaVersion")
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


class EnvelopeCurve(StrEnum):
    LINEAR = "linear"
    EASE_IN = "easeIn"
    EASE_OUT = "easeOut"
    EASE_IN_OUT = "easeInOut"
    SHARP = "sharp"


class VariationMode(StrEnum):
    PER_FRAME = "perFrame"
    PER_EVENT = "perEvent"
    SMOOTH = "smooth"


class ContinuousTiming(ContractModel):
    mode: Literal["continuous"] = "continuous"
    start_seconds: Annotated[float, Field(alias="startSeconds", ge=0)] = 0
    end_seconds: Annotated[float | None, Field(alias="endSeconds")] = None
    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", validate_assignment=True, populate_by_name=True
    )

    @field_validator("start_seconds")
    @classmethod
    def validate_start(cls, value: float) -> float:
        if not value < float("inf"):
            raise ValueError("startSeconds must be finite")
        return value

    @model_validator(mode="after")
    def validate_window(self) -> ContinuousTiming:
        if self.end_seconds is not None:
            if not 0 < self.end_seconds < float("inf"):
                raise ValueError("endSeconds must be finite and positive")
            if self.end_seconds <= self.start_seconds:
                raise ValueError("endSeconds must be later than startSeconds")
        return self


class RangeTiming(ContractModel):
    mode: Literal["range"]
    start_seconds: Annotated[float, Field(alias="startSeconds", ge=0)]
    end_seconds: Annotated[float, Field(alias="endSeconds", gt=0)]
    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", validate_assignment=True, populate_by_name=True
    )

    @field_validator("start_seconds", "end_seconds")
    @classmethod
    def validate_bound(cls, value: float) -> float:
        if not value < float("inf"):
            raise ValueError("timing bounds must be finite")
        return value

    @model_validator(mode="after")
    def validate_window(self) -> RangeTiming:
        if self.end_seconds <= self.start_seconds:
            raise ValueError("endSeconds must be later than startSeconds")
        return self


class SporadicTiming(ContractModel):
    mode: Literal["sporadic"]
    start_seconds: Annotated[float, Field(alias="startSeconds", ge=0)] = 0
    end_seconds: Annotated[float | None, Field(alias="endSeconds")] = None
    frequency_per_minute: Annotated[float, Field(alias="frequencyPerMinute", gt=0, le=120)] = 8
    minimum_duration_frames: Annotated[int, Field(alias="minimumDurationFrames", ge=1, le=3600)] = 6
    maximum_duration_frames: Annotated[int, Field(alias="maximumDurationFrames", ge=1, le=3600)] = (
        18
    )
    minimum_cooldown_frames: Annotated[
        int, Field(alias="minimumCooldownFrames", ge=0, le=36000)
    ] = 24
    maximum_cooldown_frames: Annotated[
        int, Field(alias="maximumCooldownFrames", ge=0, le=36000)
    ] = 90
    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", validate_assignment=True, populate_by_name=True
    )

    @field_validator("start_seconds", "frequency_per_minute")
    @classmethod
    def validate_finite(cls, value: float) -> float:
        if not value < float("inf"):
            raise ValueError("timing values must be finite")
        return value

    @model_validator(mode="after")
    def validate_ranges(self) -> SporadicTiming:
        if self.end_seconds is not None:
            if not 0 < self.end_seconds < float("inf"):
                raise ValueError("endSeconds must be finite and positive")
            if self.end_seconds <= self.start_seconds:
                raise ValueError("endSeconds must be later than startSeconds")
        if self.minimum_duration_frames > self.maximum_duration_frames:
            raise ValueError("minimumDurationFrames cannot exceed maximumDurationFrames")
        if self.minimum_cooldown_frames > self.maximum_cooldown_frames:
            raise ValueError("minimumCooldownFrames cannot exceed maximumCooldownFrames")
        return self


class ManualEffectEvent(ContractModel):
    start_seconds: Annotated[float, Field(alias="startSeconds", ge=0)]
    duration_frames: Annotated[int, Field(alias="durationFrames", ge=1, le=3600)]
    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", validate_assignment=True, populate_by_name=True
    )

    @field_validator("start_seconds")
    @classmethod
    def validate_start(cls, value: float) -> float:
        if not value < float("inf"):
            raise ValueError("startSeconds must be finite")
        return value


class EventsTiming(ContractModel):
    mode: Literal["events"]
    events: Annotated[list[ManualEffectEvent], Field(min_length=1, max_length=10000)]

    @field_validator("events")
    @classmethod
    def canonicalize_events(cls, value: list[ManualEffectEvent]) -> list[ManualEffectEvent]:
        return sorted(value, key=lambda event: (event.start_seconds, event.duration_frames))


EffectTiming: TypeAlias = Annotated[
    ContinuousTiming | RangeTiming | SporadicTiming | EventsTiming,
    Field(discriminator="mode"),
]


class EffectEnvelope(ContractModel):
    attack_frames: Annotated[int, Field(alias="attackFrames", ge=0, le=3600)] = 0
    release_frames: Annotated[int, Field(alias="releaseFrames", ge=0, le=3600)] = 0
    curve: EnvelopeCurve = EnvelopeCurve.LINEAR
    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", validate_assignment=True, populate_by_name=True
    )


class PerFrameVariation(ContractModel):
    mode: Literal["perFrame"]


class PerEventVariation(ContractModel):
    mode: Literal["perEvent"]


class SmoothVariation(ContractModel):
    mode: Literal["smooth"]
    period_frames: Annotated[int, Field(alias="periodFrames", ge=2, le=3600)] = 6
    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", validate_assignment=True, populate_by_name=True
    )


VariationSpec: TypeAlias = Annotated[
    PerFrameVariation | PerEventVariation | SmoothVariation,
    Field(discriminator="mode"),
]

VARIATION_CHANNEL_MODES: dict[EffectType, dict[str, frozenset[VariationMode]]] = {
    EffectType.NOISE: {"detail": frozenset({VariationMode.PER_FRAME, VariationMode.PER_EVENT})},
    EffectType.PIXELATION: {},
    EffectType.HORIZONTAL_GLITCH: {
        "layout": frozenset({VariationMode.PER_FRAME, VariationMode.PER_EVENT}),
        "offset": frozenset(
            {VariationMode.PER_FRAME, VariationMode.PER_EVENT, VariationMode.SMOOTH}
        ),
    },
    EffectType.FRAME_SHIFT: {
        "offset": frozenset(
            {VariationMode.PER_FRAME, VariationMode.PER_EVENT, VariationMode.SMOOTH}
        )
    },
    EffectType.COLOR_BLEED: {
        "channels": frozenset(
            {VariationMode.PER_FRAME, VariationMode.PER_EVENT, VariationMode.SMOOTH}
        )
    },
    EffectType.SCAN_LINES: {},
    EffectType.STATIC: {"detail": frozenset({VariationMode.PER_FRAME, VariationMode.PER_EVENT})},
    EffectType.FLICKER: {
        "level": frozenset({VariationMode.PER_FRAME, VariationMode.PER_EVENT, VariationMode.SMOOTH})
    },
}


class EffectInstanceV2(ContractModel):
    id: Annotated[str, Field(min_length=1, max_length=128)]
    type: EffectType
    enabled: bool = True
    intensity: Annotated[float, Field(ge=0, le=1)] = 1
    parameters: dict[str, Any] = Field(default_factory=dict)
    timing: EffectTiming = Field(default_factory=ContinuousTiming)
    envelope: EffectEnvelope = Field(default_factory=EffectEnvelope)
    variation: dict[str, VariationSpec] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_contract(self) -> EffectInstanceV2:
        model_type = PARAMETER_MODELS[self.type]
        validated = model_type.model_validate(self.parameters)
        object.__setattr__(self, "parameters", validated.model_dump())
        supported = VARIATION_CHANNEL_MODES[self.type]
        unknown = set(self.variation) - set(supported)
        if unknown:
            raise ValueError(f"unknown variation channels for {self.type.value}: {sorted(unknown)}")
        for channel, specification in self.variation.items():
            if VariationMode(specification.mode) not in supported[channel]:
                raise ValueError(
                    f"variation mode {specification.mode} is not supported for channel {channel}"
                )
        minimum_duration: int | None = None
        if isinstance(self.timing, SporadicTiming):
            minimum_duration = self.timing.minimum_duration_frames
        elif isinstance(self.timing, EventsTiming):
            minimum_duration = min(event.duration_frames for event in self.timing.events)
        if minimum_duration is not None and (
            self.envelope.attack_frames + self.envelope.release_frames > minimum_duration
        ):
            raise ValueError("attackFrames plus releaseFrames exceeds the shortest event")
        return self

    def parameter_model(self) -> ParameterModel:
        return PARAMETER_MODELS[self.type].model_validate(self.parameters)  # type: ignore[return-value]


class RecipeV2(ContractModel):
    schema_version: Literal[2] = Field(default=2, alias="schemaVersion")
    seed: Annotated[int, Field(ge=0, le=MAX_SEED)]
    effects: list[EffectInstanceV2] = Field(default_factory=list)
    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        populate_by_name=True,
    )

    @model_validator(mode="after")
    def validate_unique_ids(self) -> RecipeV2:
        ids = [effect.id for effect in self.effects]
        if len(ids) != len(set(ids)):
            raise ValueError("effect instance IDs must be unique")
        return self


RecipeDocument: TypeAlias = Annotated[Recipe | RecipeV2, Field(discriminator="schema_version")]
RECIPE_DOCUMENT_ADAPTER: TypeAdapter[RecipeDocument] = TypeAdapter(RecipeDocument)


def parse_recipe(value: Any) -> Recipe | RecipeV2:
    """Parse either supported recipe version without rewriting its representation."""

    return RECIPE_DOCUMENT_ADAPTER.validate_python(value)

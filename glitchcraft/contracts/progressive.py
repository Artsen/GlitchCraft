"""Strict contracts for progressive Recipe v2 effect controls."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from pydantic import ConfigDict, Field, model_validator

from glitchcraft.contracts.effects import (
    ContractModel,
    EffectEnvelope,
    EffectTiming,
    EffectType,
    VariationSpec,
)

BASIC_CONTROL_CONTRACT_VERSION = 1
BASIC_EFFECT_PROFILE_VERSION = 1


class BasicSourceRange(ContractModel):
    """Optional source window applied by the Basic resolver."""

    start_seconds: Annotated[float, Field(alias="startSeconds", ge=0)] = 0
    end_seconds: Annotated[float, Field(alias="endSeconds", gt=0)]
    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", validate_assignment=True, populate_by_name=True
    )

    @model_validator(mode="after")
    def validate_window(self) -> BasicSourceRange:
        if self.end_seconds <= self.start_seconds:
            raise ValueError("endSeconds must be later than startSeconds")
        return self


class BasicEffectControlContract(ContractModel):
    """Versioned user-facing macro input; never persisted in a Recipe."""

    contract_version: Literal[1] = Field(default=1, alias="contractVersion")
    effect_type: EffectType = Field(alias="effectType")
    intensity: Annotated[int, Field(ge=0, le=100)]
    minimum_duration_frames: Annotated[int, Field(alias="minimumDurationFrames", ge=1, le=3600)]
    maximum_duration_frames: Annotated[int, Field(alias="maximumDurationFrames", ge=1, le=3600)]
    source_range: BasicSourceRange | None = Field(default=None, alias="sourceRange")
    regenerate_pattern: bool = Field(default=False, alias="regeneratePattern")
    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", validate_assignment=True, populate_by_name=True
    )

    @model_validator(mode="after")
    def validate_duration_range(self) -> BasicEffectControlContract:
        if self.minimum_duration_frames > self.maximum_duration_frames:
            raise ValueError("minimumDurationFrames cannot exceed maximumDurationFrames")
        return self


class ResolvedBasicEffect(ContractModel):
    """Canonical Recipe v2 effect fields produced by the macro resolver."""

    intensity: Annotated[float, Field(ge=0, le=1)]
    timing: EffectTiming
    envelope: EffectEnvelope
    variation: dict[str, VariationSpec]


class BasicInferenceRequest(ContractModel):
    """Strict request for reverse mapping a canonical Recipe v2 fragment."""

    contract_version: Literal[1] = Field(default=1, alias="contractVersion")
    effect_type: EffectType = Field(alias="effectType")
    effect: ResolvedBasicEffect
    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", validate_assignment=True, populate_by_name=True
    )

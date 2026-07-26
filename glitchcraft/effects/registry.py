"""Canonical effect metadata and operation registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from glitchcraft.contracts.effects import PARAMETER_MODELS, EffectType
from glitchcraft.effects import operations
from glitchcraft.effects.operations import Operation


@dataclass(frozen=True)
class ParameterMetadata:
    type: str
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    unit: str | None = None


@dataclass(frozen=True)
class EffectDefinition:
    type: EffectType
    display_name: str
    description: str
    media_types: tuple[str, ...]
    stochastic: bool
    defaults: dict[str, Any]
    parameters: dict[str, ParameterMetadata]
    operation: Operation


def _definition(
    effect_type: EffectType,
    name: str,
    description: str,
    stochastic: bool,
    operation: Operation,
    parameters: dict[str, ParameterMetadata],
) -> EffectDefinition:
    defaults = PARAMETER_MODELS[effect_type]().model_dump()
    return EffectDefinition(
        effect_type,
        name,
        description,
        ("image", "video"),
        stochastic,
        defaults,
        parameters,
        operation,
    )


EFFECT_REGISTRY: dict[EffectType, EffectDefinition] = {
    EffectType.NOISE: _definition(
        EffectType.NOISE,
        "Noise",
        "Adds color or monochromatic noise to a percentage of pixels.",
        True,
        operations.noise,
        {
            "amount": ParameterMetadata("number", 0, 100, 1, "percent"),
            "strength": ParameterMetadata("integer", 0, 100, 1),
            "monochromatic": ParameterMetadata("boolean"),
        },
    ),
    EffectType.PIXELATION: _definition(
        EffectType.PIXELATION,
        "Pixelation",
        "Downsamples and enlarges the frame into pixel blocks.",
        False,
        operations.pixelation,
        {"pixel_size": ParameterMetadata("integer", 1, 500, 1, "pixels")},
    ),
    EffectType.HORIZONTAL_GLITCH: _definition(
        EffectType.HORIZONTAL_GLITCH,
        "Horizontal glitch displacement",
        "Wrap-shifts complete horizontal bands.",
        True,
        operations.horizontal_glitch,
        {
            "count": ParameterMetadata("integer", 0, 100, 1, "count"),
            "shift": ParameterMetadata("integer", 0, 1000, 1, "pixels"),
        },
    ),
    EffectType.FRAME_SHIFT: _definition(
        EffectType.FRAME_SHIFT,
        "Frame shift",
        "Translates the complete frame within bounded X and Y ranges.",
        True,
        operations.frame_shift,
        {
            "max_x": ParameterMetadata("integer", 0, 2000, 1, "pixels"),
            "max_y": ParameterMetadata("integer", 0, 2000, 1, "pixels"),
        },
    ),
    EffectType.COLOR_BLEED: _definition(
        EffectType.COLOR_BLEED,
        "Color bleeding",
        "Separates RGB signals by horizontally shifting red and blue.",
        True,
        operations.color_bleed,
        {"max_shift": ParameterMetadata("integer", 0, 1000, 1, "pixels")},
    ),
    EffectType.SCAN_LINES: _definition(
        EffectType.SCAN_LINES,
        "Horizontal scan lines",
        "Darkens regularly spaced horizontal rows.",
        False,
        operations.scan_lines,
        {
            "gap": ParameterMetadata("integer", 1, 1000, 1, "pixels"),
            "darkness": ParameterMetadata("number", 0, 1, 0.05, "multiplier"),
        },
    ),
    EffectType.STATIC: _definition(
        EffectType.STATIC,
        "Static",
        "Replaces a seeded fraction of channel samples with static.",
        True,
        operations.static,
        {"intensity": ParameterMetadata("number", 0, 1, 0.01, "percent")},
    ),
    EffectType.FLICKER: _definition(
        EffectType.FLICKER,
        "Flicker",
        "Applies a seeded whole-frame brightness multiplier.",
        True,
        operations.flicker,
        {
            "minimum": ParameterMetadata("number", 0, 4, 0.01, "multiplier"),
            "maximum": ParameterMetadata("number", 0, 4, 0.01, "multiplier"),
        },
    ),
}


def get_effect_definition(effect_type: EffectType) -> EffectDefinition:
    return EFFECT_REGISTRY[effect_type]

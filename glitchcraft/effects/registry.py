"""Canonical effect metadata, temporal defaults, and operation registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from glitchcraft.contracts.effects import (
    PARAMETER_MODELS,
    ContinuousTiming,
    EffectEnvelope,
    EffectType,
    EnvelopeCurve,
    PerEventVariation,
    PerFrameVariation,
    RecipeV2,
    SmoothVariation,
    SporadicTiming,
    VariationMode,
    VariationSpec,
)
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
class VariationChannelMetadata:
    supported_modes: tuple[VariationMode, ...]
    default: VariationSpec


@dataclass(frozen=True)
class TemporalDefaults:
    timing: ContinuousTiming | SporadicTiming
    envelope: EffectEnvelope
    variation: dict[str, VariationSpec]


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
    temporal_defaults: TemporalDefaults
    variation_channels: dict[str, VariationChannelMetadata]
    intensity_scaling: bool = True


@dataclass(frozen=True)
class BasicControlProfile:
    """Registry-owned mapping from approachable controls to Recipe v2 fields."""

    default_intensity: int
    default_duration_frames: tuple[int, int]
    allowed_duration_frames: tuple[int, int]
    strength_range: tuple[float, float]
    timing_mode: str
    frequency_range: tuple[float, float] | None
    minimum_cooldown_range: tuple[int, int] | None
    maximum_cooldown_range: tuple[int, int] | None
    envelope: EffectEnvelope
    variation: dict[str, VariationSpec]
    intensity_label: str
    helper_text: str
    affects_strength: bool = True
    affects_activity: bool = True
    duration_user_controllable: bool = True
    supported: bool = True
    profile_version: int = 1


def _definition(
    effect_type: EffectType,
    name: str,
    description: str,
    stochastic: bool,
    operation: Operation,
    parameters: dict[str, ParameterMetadata],
    temporal_defaults: TemporalDefaults,
    variation_channels: dict[str, VariationChannelMetadata],
) -> EffectDefinition:
    return EffectDefinition(
        effect_type,
        name,
        description,
        ("image", "video"),
        stochastic,
        PARAMETER_MODELS[effect_type]().model_dump(),
        parameters,
        operation,
        temporal_defaults,
        variation_channels,
    )


def _channel(
    modes: tuple[VariationMode, ...],
    default: VariationSpec,
) -> VariationChannelMetadata:
    return VariationChannelMetadata(modes, default)


CONTINUOUS_DETAIL = TemporalDefaults(
    ContinuousTiming(),
    EffectEnvelope(),
    {"detail": PerFrameVariation(mode="perFrame")},
)
NO_VARIATION_CONTINUOUS = TemporalDefaults(ContinuousTiming(), EffectEnvelope(), {})
SPORADIC_CONTROL_DEFAULTS = SporadicTiming(
    mode="sporadic",
    frequency_per_minute=8,
    minimum_duration_frames=6,
    maximum_duration_frames=18,
    minimum_cooldown_frames=24,
    maximum_cooldown_frames=90,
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
        CONTINUOUS_DETAIL,
        {
            "detail": _channel(
                (VariationMode.PER_FRAME, VariationMode.PER_EVENT),
                PerFrameVariation(mode="perFrame"),
            )
        },
    ),
    EffectType.PIXELATION: _definition(
        EffectType.PIXELATION,
        "Pixelation",
        "Downsamples and enlarges the frame into pixel blocks.",
        False,
        operations.pixelation,
        {"pixel_size": ParameterMetadata("integer", 1, 500, 1, "pixels")},
        TemporalDefaults(
            SporadicTiming(
                mode="sporadic",
                frequency_per_minute=4,
                minimum_duration_frames=24,
                maximum_duration_frames=72,
                minimum_cooldown_frames=30,
                maximum_cooldown_frames=150,
            ),
            EffectEnvelope(attack_frames=8, release_frames=12, curve=EnvelopeCurve.EASE_IN_OUT),
            {},
        ),
        {},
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
        TemporalDefaults(
            SporadicTiming(
                mode="sporadic",
                frequency_per_minute=8,
                minimum_duration_frames=6,
                maximum_duration_frames=18,
                minimum_cooldown_frames=24,
                maximum_cooldown_frames=90,
            ),
            EffectEnvelope(attack_frames=1, release_frames=5, curve=EnvelopeCurve.EASE_OUT),
            {
                "layout": PerEventVariation(mode="perEvent"),
                "offset": SmoothVariation(mode="smooth", period_frames=6),
            },
        ),
        {
            "layout": _channel(
                (VariationMode.PER_FRAME, VariationMode.PER_EVENT),
                PerEventVariation(mode="perEvent"),
            ),
            "offset": _channel(
                (VariationMode.PER_FRAME, VariationMode.PER_EVENT, VariationMode.SMOOTH),
                SmoothVariation(mode="smooth", period_frames=6),
            ),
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
        TemporalDefaults(
            SporadicTiming(
                mode="sporadic",
                frequency_per_minute=3,
                minimum_duration_frames=2,
                maximum_duration_frames=8,
                minimum_cooldown_frames=45,
                maximum_cooldown_frames=180,
            ),
            EffectEnvelope(attack_frames=0, release_frames=2, curve=EnvelopeCurve.EASE_OUT),
            {"offset": PerEventVariation(mode="perEvent")},
        ),
        {
            "offset": _channel(
                (VariationMode.PER_FRAME, VariationMode.PER_EVENT, VariationMode.SMOOTH),
                PerEventVariation(mode="perEvent"),
            )
        },
    ),
    EffectType.COLOR_BLEED: _definition(
        EffectType.COLOR_BLEED,
        "Color bleeding",
        "Separates RGB signals by horizontally shifting red and blue.",
        True,
        operations.color_bleed,
        {"max_shift": ParameterMetadata("integer", 0, 1000, 1, "pixels")},
        TemporalDefaults(
            SporadicTiming(
                mode="sporadic",
                frequency_per_minute=5,
                minimum_duration_frames=18,
                maximum_duration_frames=48,
                minimum_cooldown_frames=24,
                maximum_cooldown_frames=120,
            ),
            EffectEnvelope(attack_frames=6, release_frames=10, curve=EnvelopeCurve.EASE_IN_OUT),
            {"channels": SmoothVariation(mode="smooth", period_frames=8)},
        ),
        {
            "channels": _channel(
                (VariationMode.PER_FRAME, VariationMode.PER_EVENT, VariationMode.SMOOTH),
                SmoothVariation(mode="smooth", period_frames=8),
            )
        },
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
        NO_VARIATION_CONTINUOUS,
        {},
    ),
    EffectType.STATIC: _definition(
        EffectType.STATIC,
        "Static",
        "Replaces a seeded fraction of channel samples with static.",
        True,
        operations.static,
        {"intensity": ParameterMetadata("number", 0, 1, 0.01, "percent")},
        CONTINUOUS_DETAIL,
        {
            "detail": _channel(
                (VariationMode.PER_FRAME, VariationMode.PER_EVENT),
                PerFrameVariation(mode="perFrame"),
            )
        },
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
        TemporalDefaults(
            SporadicTiming(
                mode="sporadic",
                frequency_per_minute=10,
                minimum_duration_frames=3,
                maximum_duration_frames=10,
                minimum_cooldown_frames=12,
                maximum_cooldown_frames=60,
            ),
            EffectEnvelope(attack_frames=1, release_frames=2, curve=EnvelopeCurve.EASE_OUT),
            {"level": PerFrameVariation(mode="perFrame")},
        ),
        {
            "level": _channel(
                (VariationMode.PER_FRAME, VariationMode.PER_EVENT, VariationMode.SMOOTH),
                PerFrameVariation(mode="perFrame"),
            )
        },
    ),
}


BASIC_CONTROL_PROFILES: dict[EffectType, BasicControlProfile] = {
    EffectType.NOISE: BasicControlProfile(
        35,
        (6, 18),
        (1, 3600),
        (0.08, 1.0),
        "continuous",
        None,
        None,
        None,
        EffectEnvelope(),
        {"detail": PerFrameVariation(mode="perFrame")},
        "Noise intensity",
        "Controls noise amount and visual strength while remaining continuous.",
        affects_activity=False,
        duration_user_controllable=False,
    ),
    EffectType.PIXELATION: BasicControlProfile(
        35,
        (24, 60),
        (1, 3600),
        (0.2, 0.9),
        "sporadic",
        (0.5, 10.0),
        (150, 20),
        (420, 80),
        EffectEnvelope(attack_frames=8, release_frames=12, curve=EnvelopeCurve.EASE_IN_OUT),
        {},
        "Pixelation intensity",
        "Controls block severity and how often pixelation bursts occur.",
    ),
    EffectType.HORIZONTAL_GLITCH: BasicControlProfile(
        40,
        (6, 18),
        (1, 3600),
        (0.2, 1.0),
        "sporadic",
        (1.0, 24.0),
        (120, 8),
        (360, 30),
        EffectEnvelope(attack_frames=1, release_frames=5, curve=EnvelopeCurve.EASE_OUT),
        {
            "layout": PerEventVariation(mode="perEvent"),
            "offset": SmoothVariation(mode="smooth", period_frames=6),
        },
        "Glitch intensity",
        "Controls displacement strength and the amount of glitch activity.",
    ),
    EffectType.FRAME_SHIFT: BasicControlProfile(
        30,
        (2, 8),
        (1, 3600),
        (0.15, 0.85),
        "sporadic",
        (0.5, 10.0),
        (180, 15),
        (480, 80),
        EffectEnvelope(attack_frames=0, release_frames=2, curve=EnvelopeCurve.EASE_OUT),
        {"offset": PerEventVariation(mode="perEvent")},
        "Shift intensity",
        "Controls translation distance and occasional full-frame shifts.",
    ),
    EffectType.COLOR_BLEED: BasicControlProfile(
        35,
        (18, 48),
        (1, 3600),
        (0.15, 0.9),
        "sporadic",
        (1.0, 14.0),
        (120, 12),
        (360, 50),
        EffectEnvelope(attack_frames=6, release_frames=10, curve=EnvelopeCurve.EASE_IN_OUT),
        {"channels": SmoothVariation(mode="smooth", period_frames=8)},
        "Color bleed intensity",
        "Controls channel separation and how often smooth color drift appears.",
    ),
    EffectType.SCAN_LINES: BasicControlProfile(
        30,
        (6, 18),
        (1, 3600),
        (0.1, 0.85),
        "continuous",
        None,
        None,
        None,
        EffectEnvelope(),
        {},
        "Scan-line intensity",
        "Controls line darkness while preserving continuous scan lines.",
        affects_activity=False,
        duration_user_controllable=False,
    ),
    EffectType.STATIC: BasicControlProfile(
        30,
        (6, 18),
        (1, 3600),
        (0.08, 0.9),
        "continuous",
        None,
        None,
        None,
        EffectEnvelope(),
        {"detail": PerFrameVariation(mode="perFrame")},
        "Static intensity",
        "Primarily controls static density and strength on every frame.",
        affects_activity=False,
        duration_user_controllable=False,
    ),
    EffectType.FLICKER: BasicControlProfile(
        25,
        (3, 10),
        (1, 3600),
        (0.1, 0.75),
        "sporadic",
        (1.0, 18.0),
        (90, 10),
        (240, 45),
        EffectEnvelope(attack_frames=1, release_frames=2, curve=EnvelopeCurve.EASE_OUT),
        {"level": PerFrameVariation(mode="perFrame")},
        "Flicker intensity",
        "Controls pulse brightness and frequency without continuous flashing.",
    ),
}


def get_effect_definition(effect_type: EffectType) -> EffectDefinition:
    return EFFECT_REGISTRY[effect_type]


def apply_recipe_v2_defaults(recipe: RecipeV2) -> RecipeV2:
    """Return a canonical recipe with registry-owned natural defaults filled in."""

    effects = []
    for effect in recipe.effects:
        definition = get_effect_definition(effect.type)
        timing = (
            definition.temporal_defaults.timing
            if "timing" not in effect.model_fields_set
            else effect.timing
        )
        envelope = (
            definition.temporal_defaults.envelope
            if "envelope" not in effect.model_fields_set
            else effect.envelope
        )
        variation = {**definition.temporal_defaults.variation, **effect.variation}
        effects.append(
            effect.model_copy(
                update={
                    "timing": timing.model_copy(deep=True),
                    "envelope": envelope.model_copy(deep=True),
                    "variation": {
                        name: specification.model_copy(deep=True)
                        for name, specification in variation.items()
                    },
                }
            )
        )
    return recipe.model_copy(update={"effects": effects})

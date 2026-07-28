from __future__ import annotations

import hashlib
from fractions import Fraction
from itertools import pairwise

import numpy as np
import pytest
from pydantic import ValidationError

from glitchcraft.contracts.effects import (
    ColorBleedParameters,
    EffectEnvelope,
    EffectInstance,
    EffectInstanceV2,
    EffectType,
    FlickerParameters,
    FrameShiftParameters,
    HorizontalGlitchParameters,
    NoiseParameters,
    PixelationParameters,
    Recipe,
    RecipeV2,
    ScanLinesParameters,
    StaticParameters,
    parse_recipe,
)
from glitchcraft.effects.engine import apply_effect_stack
from glitchcraft.effects.execution import apply_effect_v2, scale_parameters
from glitchcraft.effects.registry import EFFECT_REGISTRY, apply_recipe_v2_defaults
from glitchcraft.effects.temporal import (
    EffectActivation,
    EffectExecutionContext,
    MediaTimelineContext,
    compile_recipe,
    envelope_value,
)


def timeline(
    *,
    rate: str = "30/1",
    duration: float = 10,
    total: int | None = 300,
) -> MediaTimelineContext:
    return MediaTimelineContext.from_source(
        frame_rate=rate,
        duration_seconds=duration,
        total_frames=total,
    )


def recipe_v2(effect: dict[str, object], *, seed: int = 42) -> RecipeV2:
    return RecipeV2.model_validate({"schemaVersion": 2, "seed": seed, "effects": [effect]})


def test_recipe_v1_golden_frames_remain_byte_exact() -> None:
    frame = np.arange(8 * 9 * 3, dtype=np.uint8).reshape(8, 9, 3)
    recipe = Recipe(
        seed=123456,
        effects=[
            EffectInstance(
                id="n",
                type="noise",
                parameters={"amount": 25, "strength": 17, "monochromatic": False},
            ),
            EffectInstance(id="p", type="pixelation", parameters={"pixel_size": 3}),
            EffectInstance(id="h", type="horizontal_glitch", parameters={"count": 4, "shift": 5}),
            EffectInstance(id="s", type="static", parameters={"intensity": 0.08}),
            EffectInstance(id="f", type="flicker", parameters={"minimum": 0.8, "maximum": 1.2}),
        ],
    )
    expected = {
        0: "5023881898e3132d1eee1dc8e404c94ae579489d29613f37f78b5507f5756c76",
        1: "4549ef30c98b1ac4b00134bdb39fd49717867d945aea1b1874870d2fe10da987",
        17: "6442e5f49e903fdaa80f4001936b049610e837a932eaf5ca15888b2aa013a040",
    }
    for frame_index, digest in expected.items():
        actual = apply_effect_stack(frame, recipe, frame_index)
        assert hashlib.sha256(actual.tobytes()).hexdigest() == digest


def test_recipe_documents_are_strict_versioned_and_canonical() -> None:
    legacy = parse_recipe({"schemaVersion": 1, "seed": 1, "effects": []})
    modern = parse_recipe({"schemaVersion": 2, "seed": 1, "effects": []})
    assert isinstance(legacy, Recipe)
    assert isinstance(modern, RecipeV2)
    with pytest.raises(ValidationError):
        parse_recipe(
            {
                "schemaVersion": 1,
                "seed": 1,
                "effects": [
                    {
                        "id": "legacy",
                        "type": "noise",
                        "parameters": {},
                        "timing": {"mode": "continuous"},
                    }
                ],
            }
        )
    with pytest.raises(ValidationError):
        parse_recipe({"schemaVersion": 3, "seed": 1, "effects": []})
    with pytest.raises(ValidationError):
        recipe_v2(
            {
                "id": "x",
                "type": "noise",
                "parameters": {},
                "intensity": 1.01,
            }
        )


@pytest.mark.parametrize(
    "timing",
    [
        {"mode": "continuous", "startSeconds": 2, "endSeconds": 1},
        {"mode": "range", "startSeconds": 1, "endSeconds": 1},
        {
            "mode": "sporadic",
            "frequencyPerMinute": 0,
            "minimumDurationFrames": 4,
            "maximumDurationFrames": 3,
            "minimumCooldownFrames": 5,
            "maximumCooldownFrames": 4,
        },
        {"mode": "events", "events": []},
        {"mode": "continuous", "frequencyPerMinute": 2},
    ],
)
def test_timing_modes_reject_invalid_or_unused_fields(timing: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        recipe_v2({"id": "x", "type": "noise", "parameters": {}, "timing": timing})


def test_variation_channels_and_envelopes_are_strict() -> None:
    with pytest.raises(ValidationError, match="unknown variation"):
        recipe_v2(
            {
                "id": "x",
                "type": "noise",
                "parameters": {},
                "variation": {"offset": {"mode": "perFrame"}},
            }
        )
    with pytest.raises(ValidationError, match="not supported"):
        recipe_v2(
            {
                "id": "x",
                "type": "noise",
                "parameters": {},
                "variation": {"detail": {"mode": "smooth", "periodFrames": 4}},
            }
        )
    with pytest.raises(ValidationError):
        recipe_v2(
            {
                "id": "x",
                "type": "horizontal_glitch",
                "parameters": {},
                "timing": {
                    "mode": "sporadic",
                    "minimumDurationFrames": 3,
                    "maximumDurationFrames": 4,
                },
                "envelope": {"attackFrames": 2, "releaseFrames": 2, "curve": "linear"},
            }
        )
    with pytest.raises(ValidationError):
        recipe_v2(
            {
                "id": "x",
                "type": "horizontal_glitch",
                "parameters": {},
                "variation": {"offset": {"mode": "smooth", "periodFrames": 1}},
            }
        )


@pytest.mark.parametrize(
    "timing",
    [
        {"mode": "continuous", "startSeconds": float("inf")},
        {"mode": "continuous", "endSeconds": float("inf")},
        {"mode": "continuous", "endSeconds": 0},
        {"mode": "range", "startSeconds": float("inf"), "endSeconds": float("inf")},
        {"mode": "sporadic", "startSeconds": float("inf")},
        {"mode": "sporadic", "endSeconds": float("inf")},
        {"mode": "sporadic", "startSeconds": 2, "endSeconds": 1},
        {
            "mode": "sporadic",
            "minimumDurationFrames": 10,
            "maximumDurationFrames": 9,
        },
        {
            "mode": "sporadic",
            "minimumCooldownFrames": 10,
            "maximumCooldownFrames": 9,
        },
        {
            "mode": "events",
            "events": [{"startSeconds": float("inf"), "durationFrames": 2}],
        },
    ],
)
def test_temporal_numbers_must_be_finite_and_ordered(timing: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        recipe_v2({"id": "x", "type": "noise", "parameters": {}, "timing": timing})


def test_recipe_v2_effect_ids_are_unique() -> None:
    with pytest.raises(ValidationError, match="unique"):
        RecipeV2(
            seed=1,
            effects=[
                EffectInstanceV2(id="same", type="noise"),
                EffectInstanceV2(id="same", type="static"),
            ],
        )


def test_registry_defaults_are_natural_and_overrideable() -> None:
    raw = recipe_v2(
        {"id": "glitch", "type": "horizontal_glitch", "parameters": {"count": 6, "shift": 80}}
    )
    canonical = apply_recipe_v2_defaults(raw)
    effect = canonical.effects[0]
    assert effect.timing.mode == "sporadic"
    assert effect.variation["layout"].mode == "perEvent"
    assert effect.variation["offset"].mode == "smooth"
    assert all(definition.intensity_scaling for definition in EFFECT_REGISTRY.values())

    explicit = recipe_v2(
        {
            "id": "glitch",
            "type": "horizontal_glitch",
            "parameters": {},
            "timing": {"mode": "continuous", "startSeconds": 1},
            "variation": {"offset": {"mode": "perFrame"}},
        }
    )
    configured = apply_recipe_v2_defaults(explicit).effects[0]
    assert configured.timing.mode == "continuous"
    assert configured.variation["offset"].mode == "perFrame"
    assert configured.variation["layout"].mode == "perEvent"


def test_timeline_uses_rational_floor_start_and_ceil_end() -> None:
    value = timeline(rate="30000/1001", duration=10.01, total=None)
    assert value.frame_rate == Fraction(30000, 1001)
    assert value.frame_rate_text == "30000/1001"
    assert value.start_frame(1.0011) == 30
    assert value.end_frame(1.0011) == 31
    assert value.end_frame(None) == value.total_frames
    assert value.frame_seconds(30) == pytest.approx(1.001)
    with pytest.raises(ValueError):
        MediaTimelineContext.from_source(frame_rate=0, duration_seconds=1, total_frames=1)
    with pytest.raises(ValueError):
        MediaTimelineContext.from_source(frame_rate=30, duration_seconds=1, total_frames=0)


def test_continuous_range_and_manual_schedules_are_canonical() -> None:
    continuous = recipe_v2(
        {
            "id": "n",
            "type": "noise",
            "parameters": {},
            "timing": {"mode": "continuous", "startSeconds": 1, "endSeconds": 2},
        }
    )
    event = compile_recipe(continuous, timeline()).effects[0].events[0]
    assert (event.start_frame, event.end_frame) == (30, 60)

    ranged = recipe_v2(
        {
            "id": "n",
            "type": "noise",
            "parameters": {},
            "timing": {"mode": "range", "startSeconds": 0.05, "endSeconds": 0.11},
        }
    )
    event = compile_recipe(ranged, timeline()).effects[0].events[0]
    assert (event.start_frame, event.end_frame) == (1, 4)

    manual = recipe_v2(
        {
            "id": "n",
            "type": "noise",
            "parameters": {},
            "timing": {
                "mode": "events",
                "events": [
                    {"startSeconds": 2, "durationFrames": 3},
                    {"startSeconds": 1, "durationFrames": 2},
                ],
            },
        }
    )
    events = compile_recipe(manual, timeline()).effects[0].events
    assert [event.start_frame for event in events] == [30, 60]
    assert all(event.start_frame <= event.end_frame for event in events)


def test_manual_event_overlap_and_outside_source_are_rejected() -> None:
    overlapping = recipe_v2(
        {
            "id": "n",
            "type": "noise",
            "parameters": {},
            "timing": {
                "mode": "events",
                "events": [
                    {"startSeconds": 1, "durationFrames": 10},
                    {"startSeconds": 1.1, "durationFrames": 10},
                ],
            },
        }
    )
    with pytest.raises(ValueError, match="overlap"):
        compile_recipe(overlapping, timeline())
    outside = recipe_v2(
        {
            "id": "n",
            "type": "noise",
            "parameters": {},
            "timing": {
                "mode": "events",
                "events": [{"startSeconds": 20, "durationFrames": 2}],
            },
        }
    )
    with pytest.raises(ValueError, match="outside"):
        compile_recipe(outside, timeline())
    clipped_envelope = recipe_v2(
        {
            "id": "n",
            "type": "noise",
            "parameters": {},
            "timing": {
                "mode": "events",
                "events": [{"startSeconds": 9.9, "durationFrames": 10}],
            },
            "envelope": {"attackFrames": 4, "releaseFrames": 4, "curve": "linear"},
        }
    )
    with pytest.raises(ValueError, match="clipped"):
        compile_recipe(clipped_envelope, timeline())


def test_sporadic_schedule_is_bounded_deterministic_and_isolated() -> None:
    first = recipe_v2(
        {
            "id": "glitch",
            "type": "horizontal_glitch",
            "parameters": {"count": 6, "shift": 80},
        },
        seed=99,
    )
    plan_a = compile_recipe(first, timeline(duration=120, total=3600)).effects[0]
    plan_b = compile_recipe(first, timeline(duration=120, total=3600)).effects[0]
    assert plan_a.events == plan_b.events
    restarted = RecipeV2.model_validate(
        compile_recipe(first, timeline(duration=120, total=3600)).recipe.model_dump(
            by_alias=True, mode="json"
        )
    )
    assert (
        compile_recipe(restarted, timeline(duration=120, total=3600)).effects[0].events
        == plan_a.events
    )
    assert plan_a.events
    assert all(left.end_frame <= right.start_frame for left, right in pairwise(plan_a.events))

    changed = recipe_v2(
        {
            "id": "glitch",
            "type": "horizontal_glitch",
            "parameters": {"count": 7, "shift": 80},
        },
        seed=99,
    )
    assert (
        compile_recipe(changed, timeline(duration=120, total=3600)).effects[0].events
        == plan_a.events
    )
    other_seed = recipe_v2(
        {"id": "glitch", "type": "horizontal_glitch", "parameters": {}}, seed=100
    )
    assert (
        compile_recipe(other_seed, timeline(duration=120, total=3600)).effects[0].events
        != plan_a.events
    )
    invalid_window = recipe_v2(
        {
            "id": "glitch",
            "type": "horizontal_glitch",
            "parameters": {},
            "timing": {
                "mode": "sporadic",
                "startSeconds": 20,
                "endSeconds": 21,
            },
        }
    )
    with pytest.raises(ValueError, match="outside"):
        compile_recipe(invalid_window, timeline())
    partial = recipe_v2(
        {
            "id": "short",
            "type": "noise",
            "parameters": {},
            "timing": {
                "mode": "sporadic",
                "frequencyPerMinute": 120,
                "minimumDurationFrames": 3,
                "maximumDurationFrames": 3,
                "minimumCooldownFrames": 0,
                "maximumCooldownFrames": 0,
            },
            "envelope": {"attackFrames": 0, "releaseFrames": 0, "curve": "linear"},
        }
    )
    assert not compile_recipe(partial, timeline(rate="1/1", duration=2, total=2)).effects[0].events


def test_schedule_event_count_has_a_hard_limit() -> None:
    recipe = recipe_v2(
        {
            "id": "dense",
            "type": "noise",
            "parameters": {},
            "timing": {
                "mode": "sporadic",
                "frequencyPerMinute": 120,
                "minimumDurationFrames": 1,
                "maximumDurationFrames": 1,
                "minimumCooldownFrames": 0,
                "maximumCooldownFrames": 0,
            },
        }
    )
    with pytest.raises(ValueError, match="safe event limit"):
        compile_recipe(
            recipe,
            timeline(rate="240/1", duration=24 * 60 * 60, total=20_736_000),
        )


@pytest.mark.parametrize("curve", ["linear", "easeIn", "easeOut", "easeInOut", "sharp"])
def test_envelope_curves_have_explicit_attack_hold_release(curve: str) -> None:
    envelope = EffectEnvelope(attack_frames=2, release_frames=2, curve=curve)
    values = [envelope_value(index, 6, envelope) for index in range(6)]
    assert all(0 <= value <= 1 for value in values)
    assert values[0] < values[1] == values[2] == values[3] == 1
    assert values[4] > values[5] == 0
    assert envelope_value(-1, 6, envelope) == 0
    assert envelope_value(6, 6, envelope) == 0
    assert envelope_value(0, 1, EffectEnvelope()) == 1


def test_activation_lookup_is_random_access_and_exclusive_end() -> None:
    recipe = recipe_v2(
        {
            "id": "n",
            "type": "noise",
            "parameters": {},
            "timing": {"mode": "range", "startSeconds": 1, "endSeconds": 2},
            "envelope": {"attackFrames": 2, "releaseFrames": 2, "curve": "linear"},
        }
    )
    compiled = compile_recipe(recipe, timeline())
    plan = compiled.effects[0]
    assert not plan.activation_at(29).active
    assert plan.activation_at(30).effective_intensity == 0.5
    assert plan.activation_at(31).effective_intensity == 1
    assert plan.activation_at(58).effective_intensity == 0.5
    assert not plan.activation_at(59).active
    assert not plan.activation_at(60).active
    assert compiled.activation_at("n", 31).active
    with pytest.raises(KeyError):
        compiled.activation_at("missing", 0)
    too_short = recipe_v2(
        {
            "id": "n",
            "type": "noise",
            "parameters": {},
            "timing": {"mode": "range", "startSeconds": 0, "endSeconds": 0.1},
            "envelope": {"attackFrames": 2, "releaseFrames": 2, "curve": "linear"},
        }
    )
    with pytest.raises(ValueError, match="envelope"):
        compile_recipe(too_short, timeline())


def test_variation_modes_are_order_independent_and_smooth() -> None:
    recipe = recipe_v2(
        {
            "id": "glitch",
            "type": "horizontal_glitch",
            "parameters": {},
            "timing": {
                "mode": "events",
                "events": [
                    {"startSeconds": 0, "durationFrames": 12},
                    {"startSeconds": 1, "durationFrames": 12},
                ],
            },
            "variation": {
                "layout": {"mode": "perEvent"},
                "offset": {"mode": "smooth", "periodFrames": 4},
            },
        }
    )
    compiled = compile_recipe(recipe, timeline())
    plan = compiled.effects[0]
    first = plan.activation_at(2)
    context = EffectExecutionContext(recipe.seed, 2, plan.effect, first)
    same_event = EffectExecutionContext(recipe.seed, 5, plan.effect, plan.activation_at(5))
    assert context.rng("layout").random() == same_event.rng("layout").random()
    values = [
        EffectExecutionContext(recipe.seed, frame, plan.effect, plan.activation_at(frame)).sample(
            "offset"
        )
        for frame in (0, 1, 2, 3, 4)
    ]
    assert values == [
        EffectExecutionContext(recipe.seed, frame, plan.effect, plan.activation_at(frame)).sample(
            "offset"
        )
        for frame in (0, 1, 2, 3, 4)
    ]
    assert max(abs(right - left) for left, right in pairwise(values)) < 1
    second_context = EffectExecutionContext(recipe.seed, 31, plan.effect, plan.activation_at(31))
    assert context.rng("layout").random() != second_context.rng("layout").random()
    with pytest.raises(KeyError, match="missing"):
        context.sample("unknown")


@pytest.mark.parametrize(
    ("parameters", "inactive_field", "full_field"),
    [
        (NoiseParameters(amount=20, strength=30), ("amount", 0), ("strength", 30)),
        (PixelationParameters(pixel_size=9), ("pixel_size", 1), ("pixel_size", 9)),
        (HorizontalGlitchParameters(count=6, shift=80), ("count", 0), ("shift", 80)),
        (FrameShiftParameters(max_x=10, max_y=20), ("max_x", 0), ("max_y", 20)),
        (ColorBleedParameters(max_shift=8), ("max_shift", 0), ("max_shift", 8)),
        (ScanLinesParameters(gap=4, darkness=0.4), ("darkness", 1), ("darkness", 0.4)),
        (StaticParameters(intensity=0.4), ("intensity", 0), ("intensity", 0.4)),
        (FlickerParameters(minimum=0.5, maximum=1.5), ("minimum", 1), ("maximum", 1.5)),
    ],
)
def test_parameter_scaling_has_identity_and_full_strength(
    parameters: object,
    inactive_field: tuple[str, float],
    full_field: tuple[str, float],
) -> None:
    inactive = scale_parameters(parameters, 0)  # type: ignore[arg-type]
    full = scale_parameters(parameters, 1)  # type: ignore[arg-type]
    midpoint = scale_parameters(parameters, 0.5)  # type: ignore[arg-type]
    assert getattr(inactive, inactive_field[0]) == inactive_field[1]
    assert getattr(full, full_field[0]) == full_field[1]
    assert midpoint.model_dump() != {}
    with pytest.raises(ValidationError):
        type(midpoint).model_validate({**midpoint.model_dump(), "unexpected": 1})


def test_scaling_rejects_unknown_models() -> None:
    with pytest.raises(TypeError, match="unsupported"):
        scale_parameters(object(), 0.5)  # type: ignore[arg-type]


def test_temporal_execution_skips_zero_and_applies_all_effect_types(frame: np.ndarray) -> None:
    for effect_type in EffectType:
        definition = EFFECT_REGISTRY[effect_type]
        recipe = recipe_v2(
            {
                "id": effect_type.value,
                "type": effect_type.value,
                "parameters": definition.defaults,
                "timing": {"mode": "continuous"},
                "variation": {
                    name: channel.default.model_dump(by_alias=True)
                    for name, channel in definition.variation_channels.items()
                },
            }
        )
        compiled = compile_recipe(recipe, timeline())
        plan = compiled.effects[0]
        active = plan.activation_at(1)
        output = apply_effect_stack(frame, recipe, 1, compiled_recipe=compiled)
        assert output.shape == frame.shape
        assert output.dtype == np.uint8
        inactive = EffectExecutionContext(
            recipe.seed,
            1,
            plan.effect,
            EffectActivation(active=False, effective_intensity=0),
        )
        assert np.array_equal(apply_effect_v2(frame, inactive), frame)
        assert active.active
    with pytest.raises(ValueError, match="compiled"):
        apply_effect_stack(frame, recipe_v2({"id": "x", "type": "noise", "parameters": {}}))


def test_horizontal_glitch_layout_is_held_and_later_event_changes(frame: np.ndarray) -> None:
    recipe = recipe_v2(
        {
            "id": "g",
            "type": "horizontal_glitch",
            "parameters": {"count": 6, "shift": 8},
            "timing": {
                "mode": "events",
                "events": [
                    {"startSeconds": 0, "durationFrames": 8},
                    {"startSeconds": 1, "durationFrames": 8},
                ],
            },
            "envelope": {"attackFrames": 0, "releaseFrames": 0, "curve": "linear"},
            "variation": {
                "layout": {"mode": "perEvent"},
                "offset": {"mode": "smooth", "periodFrames": 4},
            },
        }
    )
    compiled = compile_recipe(recipe, timeline())
    plan = compiled.effects[0]
    first_a = EffectExecutionContext(recipe.seed, 1, plan.effect, plan.activation_at(1))
    first_b = EffectExecutionContext(recipe.seed, 2, plan.effect, plan.activation_at(2))
    second = EffectExecutionContext(recipe.seed, 31, plan.effect, plan.activation_at(31))
    assert first_a.rng("layout").integers(0, 100) == first_b.rng("layout").integers(0, 100)
    assert first_a.rng("layout").integers(0, 100) != second.rng("layout").integers(0, 100)
    assert apply_effect_v2(frame, first_a).shape == frame.shape


def test_disabled_and_zero_intensity_effects_compile_without_events() -> None:
    recipe = RecipeV2(
        seed=1,
        effects=[
            EffectInstanceV2(id="disabled", type="noise", enabled=False),
            EffectInstanceV2(id="dry", type="static", intensity=0),
        ],
    )
    compiled = compile_recipe(recipe, timeline())
    assert all(not plan.events for plan in compiled.effects)


def test_zero_parameters_are_safe_for_active_spatial_effects(frame: np.ndarray) -> None:
    for effect_type, parameters, variation in [
        (
            "horizontal_glitch",
            {"count": 0, "shift": 0},
            {"layout": {"mode": "perEvent"}, "offset": {"mode": "perEvent"}},
        ),
        ("frame_shift", {"max_x": 0, "max_y": 0}, {"offset": {"mode": "perEvent"}}),
    ]:
        recipe = recipe_v2(
            {
                "id": effect_type,
                "type": effect_type,
                "parameters": parameters,
                "timing": {"mode": "continuous"},
                "variation": variation,
            }
        )
        compiled = compile_recipe(recipe, timeline())
        assert np.array_equal(
            apply_effect_stack(frame, recipe, 0, compiled_recipe=compiled),
            frame,
        )

from __future__ import annotations

from copy import deepcopy

import pytest
from pydantic import ValidationError

from glitchcraft.contracts.effects import EffectType, RecipeV2, SporadicTiming
from glitchcraft.contracts.progressive import (
    BASIC_CONTROL_CONTRACT_VERSION,
    BASIC_EFFECT_PROFILE_VERSION,
    BasicEffectControlContract,
    BasicSourceRange,
)
from glitchcraft.effects.progressive import infer_basic_control, resolve_basic_control
from glitchcraft.effects.registry import BASIC_CONTROL_PROFILES, EFFECT_REGISTRY
from glitchcraft.effects.temporal import MediaTimelineContext, compile_recipe


def basic_request(
    effect_type: EffectType,
    intensity: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> BasicEffectControlContract:
    profile = BASIC_CONTROL_PROFILES[effect_type]
    return BasicEffectControlContract(
        effectType=effect_type,
        intensity=intensity,
        minimumDurationFrames=minimum or profile.default_duration_frames[0],
        maximumDurationFrames=maximum or profile.default_duration_frames[1],
    )


@pytest.mark.parametrize("effect_type", list(EffectType))
def test_profiles_are_complete_registry_owned_and_versioned(effect_type: EffectType) -> None:
    profile = BASIC_CONTROL_PROFILES[effect_type]
    assert effect_type in EFFECT_REGISTRY
    assert profile.supported
    assert profile.profile_version == BASIC_EFFECT_PROFILE_VERSION
    assert 0 <= profile.default_intensity <= 100
    assert profile.allowed_duration_frames[0] <= profile.default_duration_frames[0]
    assert profile.default_duration_frames[1] <= profile.allowed_duration_frames[1]
    assert profile.affects_strength
    if profile.timing_mode == "sporadic":
        assert profile.affects_activity
        assert profile.frequency_range
        assert profile.minimum_cooldown_range
        assert profile.maximum_cooldown_range
    else:
        assert not profile.affects_activity
        assert not profile.duration_user_controllable


@pytest.mark.parametrize("effect_type", list(EffectType))
def test_every_effect_maps_five_points_monotonically(effect_type: EffectType) -> None:
    outputs = [
        resolve_basic_control(basic_request(effect_type, intensity))
        for intensity in (0, 25, 50, 75, 100)
    ]
    assert [item.resolved.intensity for item in outputs] == sorted(
        item.resolved.intensity for item in outputs
    )
    assert outputs[0].resolved.intensity == 0
    assert all(item.contract_version == BASIC_CONTROL_CONTRACT_VERSION for item in outputs)
    assert all(item.profile_version == BASIC_EFFECT_PROFILE_VERSION for item in outputs)
    assert outputs == [
        resolve_basic_control(basic_request(effect_type, intensity))
        for intensity in (0, 25, 50, 75, 100)
    ]
    if BASIC_CONTROL_PROFILES[effect_type].timing_mode == "sporadic":
        timings = [item.resolved.timing for item in outputs]
        assert all(isinstance(timing, SporadicTiming) for timing in timings)
        frequencies = [
            timing.frequency_per_minute for timing in timings if isinstance(timing, SporadicTiming)
        ]
        minimum_cooldowns = [
            timing.minimum_cooldown_frames
            for timing in timings
            if isinstance(timing, SporadicTiming)
        ]
        maximum_cooldowns = [
            timing.maximum_cooldown_frames
            for timing in timings
            if isinstance(timing, SporadicTiming)
        ]
        assert frequencies == sorted(frequencies)
        assert minimum_cooldowns == sorted(minimum_cooldowns, reverse=True)
        assert maximum_cooldowns == sorted(maximum_cooldowns, reverse=True)
        assert all(
            output.resolved.envelope.attack_frames + output.resolved.envelope.release_frames
            <= output.resolved.timing.minimum_duration_frames
            for output in outputs
            if isinstance(output.resolved.timing, SporadicTiming)
        )


def test_effect_specific_profiles_retain_natural_character() -> None:
    horizontal = resolve_basic_control(basic_request(EffectType.HORIZONTAL_GLITCH, 50))
    frame_shift = resolve_basic_control(basic_request(EffectType.FRAME_SHIFT, 50))
    flicker = resolve_basic_control(basic_request(EffectType.FLICKER, 50))
    static = resolve_basic_control(basic_request(EffectType.STATIC, 50))
    assert isinstance(horizontal.resolved.timing, SporadicTiming)
    assert isinstance(frame_shift.resolved.timing, SporadicTiming)
    assert isinstance(flicker.resolved.timing, SporadicTiming)
    assert (
        len(
            {
                horizontal.resolved.timing.frequency_per_minute,
                frame_shift.resolved.timing.frequency_per_minute,
                flicker.resolved.timing.frequency_per_minute,
            }
        )
        == 3
    )
    assert horizontal.resolved.variation["layout"].mode == "perEvent"
    assert horizontal.resolved.variation["offset"].mode == "smooth"
    assert static.resolved.timing.mode == "continuous"


@pytest.mark.parametrize("effect_type", list(EffectType))
@pytest.mark.parametrize("intensity", [0, 25, 50, 75, 100])
def test_resolve_then_infer_is_an_exact_round_trip(effect_type: EffectType, intensity: int) -> None:
    request = basic_request(effect_type, intensity)
    resolution = resolve_basic_control(request)
    snapshot = resolution.resolved.model_dump(mode="json", by_alias=True)
    inference = infer_basic_control(effect_type, resolution.resolved)
    assert inference.status == "exact"
    assert inference.intensity == intensity
    assert inference.nearest_intensity == intensity
    assert inference.minimum_duration_frames == request.minimum_duration_frames
    assert inference.maximum_duration_frames == request.maximum_duration_frames
    assert resolution.resolved.model_dump(mode="json", by_alias=True) == snapshot


def test_inference_distinguishes_approximate_strength_and_custom_timing() -> None:
    resolution = resolve_basic_control(basic_request(EffectType.HORIZONTAL_GLITCH, 40))
    approximate = resolution.resolved.model_copy(update={"intensity": 0.51111})
    approximate_result = infer_basic_control(EffectType.HORIZONTAL_GLITCH, approximate)
    assert approximate_result.status == "approximate"
    assert approximate_result.intensity is None
    assert 0 <= approximate_result.nearest_intensity <= 100

    timing = resolution.resolved.timing
    assert isinstance(timing, SporadicTiming)
    custom = resolution.resolved.model_copy(
        update={"timing": timing.model_copy(update={"frequency_per_minute": 7.5})}
    )
    custom_snapshot = deepcopy(custom)
    custom_result = infer_basic_control(EffectType.HORIZONTAL_GLITCH, custom)
    assert custom_result.status == "custom"
    assert custom_result.summary["label"] == "Custom advanced timing"
    assert custom == custom_snapshot


def test_source_range_and_regenerate_warning_are_pure() -> None:
    request = basic_request(EffectType.COLOR_BLEED, 40)
    request = request.model_copy(
        update={
            "source_range": BasicSourceRange(startSeconds=1.25, endSeconds=4.5),
            "regenerate_pattern": True,
        }
    )
    resolution = resolve_basic_control(request)
    assert resolution.resolved.timing.start_seconds == 1.25
    assert resolution.resolved.timing.end_seconds == 4.5
    assert resolution.warnings
    assert infer_basic_control(EffectType.COLOR_BLEED, resolution.resolved).status == "exact"


@pytest.mark.parametrize(("minimum", "maximum"), [(1, 1), (1, 3600), (17, 39)])
def test_duration_ranges_are_preserved_and_envelope_safe(minimum: int, maximum: int) -> None:
    resolution = resolve_basic_control(
        basic_request(EffectType.PIXELATION, 50, minimum=minimum, maximum=maximum)
    )
    timing = resolution.resolved.timing
    assert isinstance(timing, SporadicTiming)
    assert (timing.minimum_duration_frames, timing.maximum_duration_frames) == (
        minimum,
        maximum,
    )
    assert (
        resolution.resolved.envelope.attack_frames + resolution.resolved.envelope.release_frames
        <= minimum
    )


def test_basic_contract_is_strict_and_validates_ranges() -> None:
    payload = {
        "contractVersion": 1,
        "effectType": "horizontal_glitch",
        "intensity": 40,
        "minimumDurationFrames": 6,
        "maximumDurationFrames": 18,
    }
    assert BasicEffectControlContract.model_validate(payload).intensity == 40
    for update in (
        {"intensity": -1},
        {"intensity": 101},
        {"minimumDurationFrames": 19},
        {"unknown": True},
    ):
        with pytest.raises(ValidationError):
            BasicEffectControlContract.model_validate({**payload, **update})


def test_resolver_output_is_a_valid_recipe_v2_effect() -> None:
    resolution = resolve_basic_control(basic_request(EffectType.HORIZONTAL_GLITCH, 40))
    recipe = RecipeV2.model_validate(
        {
            "schemaVersion": 2,
            "seed": 17,
            "effects": [
                {
                    "id": "glitch",
                    "type": "horizontal_glitch",
                    "parameters": {"count": 10, "shift": 20},
                    **resolution.resolved.model_dump(mode="json", by_alias=True),
                }
            ],
        }
    )
    assert recipe.effects[0].timing.mode == "sporadic"


def test_resolved_burst_schedule_is_deterministic_isolated_and_bounded() -> None:
    resolution = resolve_basic_control(basic_request(EffectType.HORIZONTAL_GLITCH, 40))
    effect = {
        "id": "glitch",
        "type": "horizontal_glitch",
        "parameters": {"count": 10, "shift": 20},
        **resolution.resolved.model_dump(mode="json", by_alias=True),
    }
    recipe = RecipeV2.model_validate({"schemaVersion": 2, "seed": 17, "effects": [effect]})
    timeline = MediaTimelineContext.from_source(
        frame_rate="30000/1001", duration_seconds=60, total_frames=1799
    )
    first = compile_recipe(recipe, timeline).effects[0].events
    restarted = (
        compile_recipe(
            RecipeV2.model_validate(recipe.model_dump(mode="json", by_alias=True)),
            timeline,
        )
        .effects[0]
        .events
    )
    assert first == restarted
    assert all(6 <= event.duration_frames <= 18 for event in first)
    changed_seed = (
        compile_recipe(recipe.model_copy(update={"seed": 18}), timeline).effects[0].events
    )
    assert changed_seed != first

    unrelated = {
        "id": "noise",
        "type": "noise",
        "parameters": {"amount": 10, "strength": 10, "monochromatic": False},
        "intensity": 0.5,
        "timing": {"mode": "continuous"},
        "envelope": {},
        "variation": {"detail": {"mode": "perFrame"}},
    }
    reordered = recipe.model_copy(
        update={
            "effects": [
                RecipeV2.model_validate(
                    {"schemaVersion": 2, "seed": 17, "effects": [unrelated]}
                ).effects[0],
                recipe.effects[0],
            ]
        }
    )
    assert compile_recipe(reordered, timeline).effects[1].events == first


def test_progressive_routes_are_strict_deterministic_and_side_effect_free(client) -> None:
    request = basic_request(EffectType.HORIZONTAL_GLITCH, 40).model_dump(mode="json", by_alias=True)
    first = client.post("/api/effects/resolve-basic", json=request)
    second = client.post("/api/effects/resolve-basic", json=request)
    assert first.status_code == second.status_code == 200
    assert first.json == second.json
    assert first.json["profileVersion"] == 1
    assert first.json["resolved"]["timing"]["minimumDurationFrames"] == 6
    assert "path" not in str(first.json).lower()

    inference = client.post(
        "/api/effects/infer-basic",
        json={
            "contractVersion": 1,
            "effectType": "horizontal_glitch",
            "effect": first.json["resolved"],
        },
    )
    assert inference.status_code == 200
    assert inference.json["status"] == "exact"
    assert inference.json["intensity"] == 40

    invalid = client.post(
        "/api/effects/resolve-basic",
        json={**request, "minimumDurationFrames": 19, "maximumDurationFrames": 6},
    )
    assert invalid.status_code == 400
    assert (
        client.post(
            "/api/effects/resolve-basic", json={**request, "effectType": "unknown"}
        ).status_code
        == 400
    )
    assert (
        client.post("/api/effects/resolve-basic", json={**request, "unknown": True}).status_code
        == 400
    )


def test_effect_and_runtime_metadata_expose_progressive_contract(client) -> None:
    payload = client.get("/api/effects").json
    assert payload["basicControlContractVersion"] == 1
    assert payload["basicEffectProfileVersion"] == 1
    assert payload["basicResolver"] == "/api/effects/resolve-basic"
    assert payload["basicInference"] == "/api/effects/infer-basic"
    assert len(payload["effects"]) == 8
    assert all(effect["basicControls"]["supported"] for effect in payload["effects"])
    assert all(effect["basicControls"]["profileVersion"] == 1 for effect in payload["effects"])

    metadata = client.get("/metadata").json
    assert metadata["version"] == "0.3.1"
    assert metadata["supportedRecipeSchemaVersions"] == [1, 2]
    assert metadata["storageSchemaVersion"] == 2
    assert metadata["videoJobSchemaVersion"] == 2
    assert metadata["progressiveEffectControls"]["profileVersion"] == 1
    capabilities = {item["slug"] for item in client.get("/api/capabilities").json["capabilities"]}
    assert {
        "progressive-effect-controls",
        "basic-effect-intensity",
        "effect-burst-range",
        "effect-pattern-regeneration",
    } <= capabilities

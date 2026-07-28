"""Pure resolution and bounded inference for progressive Recipe v2 controls."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

from glitchcraft.contracts.effects import (
    ContinuousTiming,
    EffectEnvelope,
    EffectInstanceV2,
    EffectType,
    SporadicTiming,
)
from glitchcraft.contracts.progressive import (
    BASIC_CONTROL_CONTRACT_VERSION,
    BASIC_EFFECT_PROFILE_VERSION,
    BasicEffectControlContract,
    BasicSourceRange,
    ResolvedBasicEffect,
)
from glitchcraft.effects.registry import (
    BASIC_CONTROL_PROFILES,
    EFFECT_REGISTRY,
    BasicControlProfile,
)


@dataclass(frozen=True)
class BasicResolution:
    contract_version: int
    profile_version: int
    effect_type: EffectType
    resolved: ResolvedBasicEffect
    summary: dict[str, Any]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class BasicInference:
    contract_version: int
    profile_version: int
    effect_type: EffectType
    status: Literal["exact", "approximate", "custom"]
    intensity: int | None
    nearest_intensity: int
    minimum_duration_frames: int
    maximum_duration_frames: int
    summary: dict[str, Any]


def _smoothstep(value: float) -> float:
    bounded = min(1.0, max(0.0, value))
    return bounded * bounded * (3.0 - 2.0 * bounded)


def _interpolate(low: float, high: float, response: float) -> float:
    return low + ((high - low) * response)


def _duration_compatible_envelope(
    envelope: EffectEnvelope, minimum_duration_frames: int
) -> EffectEnvelope:
    attack = min(envelope.attack_frames, minimum_duration_frames // 2)
    release = min(envelope.release_frames, minimum_duration_frames - attack)
    return envelope.model_copy(update={"attack_frames": attack, "release_frames": release})


def _activity_label(intensity: int) -> str:
    if intensity == 0:
        return "Inactive"
    if intensity <= 20:
        return "Very subtle"
    if intensity <= 40:
        return "Occasional"
    if intensity <= 60:
        return "Noticeable"
    if intensity <= 80:
        return "Frequent"
    return "Aggressive"


def _summary(
    *,
    effect_type: EffectType,
    intensity: int,
    resolved: ResolvedBasicEffect,
    minimum_duration_frames: int,
    maximum_duration_frames: int,
) -> dict[str, Any]:
    definition = EFFECT_REGISTRY[effect_type]
    frequency = (
        resolved.timing.frequency_per_minute
        if isinstance(resolved.timing, SporadicTiming)
        else None
    )
    behavior = (
        f"{_activity_label(intensity)} {definition.display_name.lower()}"
        if frequency is not None
        else f"Continuous {_activity_label(intensity).lower()} {definition.display_name.lower()}"
    )
    return {
        "label": behavior,
        "frequencyPerMinute": frequency,
        "durationFrames": {
            "minimum": minimum_duration_frames,
            "maximum": maximum_duration_frames,
        },
        "timingMode": resolved.timing.mode,
        "variation": (
            "Per-frame detail variation"
            if any(item.mode == "perFrame" for item in resolved.variation.values())
            else "Coherent seeded variation"
            if resolved.variation
            else "No stochastic variation"
        ),
    }


def _profile(effect_type: EffectType) -> BasicControlProfile:
    profile = BASIC_CONTROL_PROFILES.get(effect_type)
    if profile is None or not profile.supported:
        raise LookupError(f"Basic controls are not supported for {effect_type.value}.")
    return profile


def resolve_basic_control(request: BasicEffectControlContract) -> BasicResolution:
    """Resolve one Basic macro to strict canonical Recipe v2 effect fields."""

    profile = _profile(request.effect_type)
    allowed_minimum, allowed_maximum = profile.allowed_duration_frames
    if not (
        allowed_minimum
        <= request.minimum_duration_frames
        <= request.maximum_duration_frames
        <= allowed_maximum
    ):
        raise ValueError(
            f"Duration frames must stay between {allowed_minimum} and {allowed_maximum}."
        )

    response = _smoothstep(request.intensity / 100)
    strength = 0.0
    if request.intensity:
        strength = round(_interpolate(*profile.strength_range, response), 4)
    source_range = request.source_range
    start_seconds = source_range.start_seconds if source_range else 0
    end_seconds = source_range.end_seconds if source_range else None
    envelope = profile.envelope.model_copy(deep=True)
    timing: ContinuousTiming | SporadicTiming
    if profile.timing_mode == "sporadic":
        if (
            profile.frequency_range is None
            or profile.minimum_cooldown_range is None
            or profile.maximum_cooldown_range is None
        ):
            raise RuntimeError(f"The Basic profile for {request.effect_type.value} is incomplete.")
        frequency = round(_interpolate(*profile.frequency_range, response), 3)
        minimum_cooldown = round(_interpolate(*profile.minimum_cooldown_range, response))
        maximum_cooldown = round(_interpolate(*profile.maximum_cooldown_range, response))
        timing = SporadicTiming(
            mode="sporadic",
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            frequency_per_minute=frequency,
            minimum_duration_frames=request.minimum_duration_frames,
            maximum_duration_frames=request.maximum_duration_frames,
            minimum_cooldown_frames=minimum_cooldown,
            maximum_cooldown_frames=max(minimum_cooldown, maximum_cooldown),
        )
        envelope = _duration_compatible_envelope(envelope, request.minimum_duration_frames)
    else:
        timing = ContinuousTiming(start_seconds=start_seconds, end_seconds=end_seconds)

    variation = {
        name: specification.model_copy(deep=True)
        for name, specification in profile.variation.items()
    }
    # Validate the complete combination against the authoritative Recipe v2 contract.
    validated = EffectInstanceV2(
        id="basic-resolution",
        type=request.effect_type,
        intensity=strength,
        parameters=EFFECT_REGISTRY[request.effect_type].defaults,
        timing=timing,
        envelope=envelope,
        variation=variation,
    )
    resolved = ResolvedBasicEffect(
        intensity=validated.intensity,
        timing=validated.timing,
        envelope=validated.envelope,
        variation=validated.variation,
    )
    warnings = (
        ("Regenerating changes the root recipe seed for every stochastic effect.",)
        if request.regenerate_pattern
        else ()
    )
    return BasicResolution(
        BASIC_CONTROL_CONTRACT_VERSION,
        BASIC_EFFECT_PROFILE_VERSION,
        request.effect_type,
        resolved,
        _summary(
            effect_type=request.effect_type,
            intensity=request.intensity,
            resolved=resolved,
            minimum_duration_frames=request.minimum_duration_frames,
            maximum_duration_frames=request.maximum_duration_frames,
        ),
        warnings,
    )


def _source_range(effect: ResolvedBasicEffect) -> BasicSourceRange | None:
    timing = effect.timing
    if isinstance(timing, ContinuousTiming | SporadicTiming) and (
        timing.start_seconds != 0 or timing.end_seconds is not None
    ):
        if timing.end_seconds is None:
            return None
        return BasicSourceRange(
            start_seconds=timing.start_seconds,
            end_seconds=timing.end_seconds,
        )
    return None


def _duration_range(effect_type: EffectType, effect: ResolvedBasicEffect) -> tuple[int, int]:
    if isinstance(effect.timing, SporadicTiming):
        return (
            effect.timing.minimum_duration_frames,
            effect.timing.maximum_duration_frames,
        )
    return BASIC_CONTROL_PROFILES[effect_type].default_duration_frames


def _serialized(effect: ResolvedBasicEffect) -> dict[str, Any]:
    return effect.model_dump(mode="json", by_alias=True)


@lru_cache(maxsize=512)
def _candidate_resolutions(
    effect_type: EffectType,
    minimum_duration: int,
    maximum_duration: int,
    start_seconds: float | None,
    end_seconds: float | None,
) -> tuple[BasicResolution, ...]:
    source_range = (
        BasicSourceRange(start_seconds=start_seconds or 0, end_seconds=end_seconds)
        if end_seconds is not None
        else None
    )
    return tuple(
        resolve_basic_control(
            BasicEffectControlContract(
                effect_type=effect_type,
                intensity=intensity,
                minimum_duration_frames=minimum_duration,
                maximum_duration_frames=maximum_duration,
                source_range=source_range,
            )
        )
        for intensity in range(101)
    )


def infer_basic_control(effect_type: EffectType, effect: ResolvedBasicEffect) -> BasicInference:
    """Infer exact/approximate/custom Basic ownership using a bounded search."""

    _profile(effect_type)
    # Validate variation channels and all cross-field constraints before inference.
    validated = EffectInstanceV2(
        id="basic-inference",
        type=effect_type,
        intensity=effect.intensity,
        parameters=EFFECT_REGISTRY[effect_type].defaults,
        timing=deepcopy(effect.timing),
        envelope=deepcopy(effect.envelope),
        variation=deepcopy(effect.variation),
    )
    canonical = ResolvedBasicEffect(
        intensity=validated.intensity,
        timing=validated.timing,
        envelope=validated.envelope,
        variation=validated.variation,
    )
    minimum_duration, maximum_duration = _duration_range(effect_type, canonical)
    source_range = _source_range(canonical)
    candidates = _candidate_resolutions(
        effect_type,
        minimum_duration,
        maximum_duration,
        source_range.start_seconds if source_range else None,
        source_range.end_seconds if source_range else None,
    )
    target = _serialized(canonical)
    exact = next(
        (
            intensity
            for intensity, candidate in enumerate(candidates)
            if _serialized(candidate.resolved) == target
        ),
        None,
    )
    nearest = min(
        range(101),
        key=lambda intensity: abs(candidates[intensity].resolved.intensity - canonical.intensity),
    )
    if exact is not None:
        status: Literal["exact", "approximate", "custom"] = "exact"
    else:
        target_without_strength = {**target, "intensity": 0}
        matching_activity = [
            intensity
            for intensity, candidate in enumerate(candidates)
            if {
                **_serialized(candidate.resolved),
                "intensity": 0,
            }
            == target_without_strength
        ]
        if matching_activity:
            status = "approximate"
            nearest = min(
                matching_activity,
                key=lambda intensity: abs(
                    candidates[intensity].resolved.intensity - canonical.intensity
                ),
            )
        else:
            status = "custom"
    summary = (
        candidates[exact].summary
        if exact is not None
        else {
            **_summary(
                effect_type=effect_type,
                intensity=nearest,
                resolved=canonical,
                minimum_duration_frames=minimum_duration,
                maximum_duration_frames=maximum_duration,
            ),
            "label": (
                f"Approximately Basic Intensity {nearest}"
                if status == "approximate"
                else "Custom advanced timing"
            ),
        }
    )
    return BasicInference(
        BASIC_CONTROL_CONTRACT_VERSION,
        BASIC_EFFECT_PROFILE_VERSION,
        effect_type,
        status,
        exact,
        nearest,
        minimum_duration,
        maximum_duration,
        summary,
    )

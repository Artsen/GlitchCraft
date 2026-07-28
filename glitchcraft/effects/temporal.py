"""Deterministic Recipe v2 timeline compilation and random-access activation."""

from __future__ import annotations

import hashlib
import math
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from glitchcraft.contracts.effects import (
    ContinuousTiming,
    EffectEnvelope,
    EffectInstanceV2,
    EventsTiming,
    PerEventVariation,
    PerFrameVariation,
    RangeTiming,
    RecipeV2,
    SmoothVariation,
    SporadicTiming,
)

MAX_COMPILED_EVENTS = 10000


def _fraction(value: float | int | str) -> Fraction:
    return Fraction(str(value))


@dataclass(frozen=True)
class MediaTimelineContext:
    """Canonical source timeline used by preview, inspection, and rendering."""

    frame_rate: Fraction
    duration: Fraction
    total_frames: int
    media_type: str = "video"

    @classmethod
    def from_source(
        cls,
        *,
        frame_rate: str | float,
        duration_seconds: float,
        total_frames: int | None,
        media_type: str = "video",
    ) -> MediaTimelineContext:
        rate = Fraction(frame_rate) if isinstance(frame_rate, str) else _fraction(frame_rate)
        duration = _fraction(duration_seconds)
        if rate <= 0 or duration <= 0:
            raise ValueError("timeline frame rate and duration must be positive")
        calculated = max(1, math.ceil(duration * rate))
        frames = total_frames if total_frames is not None else calculated
        if frames <= 0:
            raise ValueError("timeline total frames must be positive")
        return cls(rate, duration, frames, media_type)

    @property
    def frame_rate_text(self) -> str:
        return f"{self.frame_rate.numerator}/{self.frame_rate.denominator}"

    @property
    def duration_seconds(self) -> float:
        return float(self.duration)

    def start_frame(self, seconds: float) -> int:
        """Convert seconds to an inclusive frame by flooring, clipped to the source."""

        return min(self.total_frames, max(0, math.floor(_fraction(seconds) * self.frame_rate)))

    def end_frame(self, seconds: float | None) -> int:
        """Convert seconds to an exclusive frame by ceiling, clipped to the source."""

        if seconds is None:
            return self.total_frames
        return min(self.total_frames, max(0, math.ceil(_fraction(seconds) * self.frame_rate)))

    def frame_seconds(self, frame_index: int) -> float:
        return float(Fraction(frame_index, 1) / self.frame_rate)


@dataclass(frozen=True)
class EffectEvent:
    effect_id: str
    event_index: int
    start_frame: int
    end_frame: int
    identity: str

    @property
    def duration_frames(self) -> int:
        return self.end_frame - self.start_frame


@dataclass(frozen=True)
class EffectActivation:
    active: bool
    event_index: int | None = None
    event_relative_frame: int | None = None
    event_duration: int | None = None
    envelope_intensity: float = 0
    configured_intensity: float = 0
    effective_intensity: float = 0
    event_identity: str | None = None


@dataclass(frozen=True)
class CompiledEffectPlan:
    effect: EffectInstanceV2
    events: tuple[EffectEvent, ...]
    starts: tuple[int, ...]

    def activation_at(self, frame_index: int) -> EffectActivation:
        position = bisect_right(self.starts, frame_index) - 1
        if position < 0:
            return EffectActivation(active=False)
        event = self.events[position]
        if frame_index >= event.end_frame:
            return EffectActivation(active=False)
        relative = frame_index - event.start_frame
        envelope = envelope_value(relative, event.duration_frames, self.effect.envelope)
        effective = self.effect.intensity * envelope
        return EffectActivation(
            active=effective > 0,
            event_index=event.event_index,
            event_relative_frame=relative,
            event_duration=event.duration_frames,
            envelope_intensity=envelope,
            configured_intensity=self.effect.intensity,
            effective_intensity=effective,
            event_identity=event.identity,
        )


@dataclass(frozen=True)
class CompiledRecipe:
    recipe: RecipeV2
    timeline: MediaTimelineContext
    effects: tuple[CompiledEffectPlan, ...]

    def activation_at(self, effect_id: str, frame_index: int) -> EffectActivation:
        for plan in self.effects:
            if plan.effect.id == effect_id:
                return plan.activation_at(frame_index)
        raise KeyError(effect_id)


def _seed(root_seed: int, effect_id: str, namespace: str, *parts: object) -> int:
    material = ":".join(
        ["glitchcraft", "v2", namespace, str(root_seed), effect_id, *(str(part) for part in parts)]
    ).encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:16], "big")


def _rng(root_seed: int, effect_id: str, namespace: str, *parts: object) -> np.random.Generator:
    return np.random.default_rng(_seed(root_seed, effect_id, namespace, *parts))


def _event(
    recipe: RecipeV2,
    effect: EffectInstanceV2,
    index: int,
    start: int,
    end: int,
) -> EffectEvent:
    identity = hashlib.sha256(
        f"glitchcraft:v2:event:{recipe.seed}:{effect.id}:{index}:{start}:{end}".encode()
    ).hexdigest()[:24]
    return EffectEvent(effect.id, index, start, end, identity)


def _window(
    timing: ContinuousTiming | RangeTiming | SporadicTiming,
    timeline: MediaTimelineContext,
) -> tuple[int, int]:
    return timeline.start_frame(timing.start_seconds), timeline.end_frame(timing.end_seconds)


def _compile_sporadic(
    recipe: RecipeV2,
    effect: EffectInstanceV2,
    timing: SporadicTiming,
    timeline: MediaTimelineContext,
) -> list[EffectEvent]:
    start, end = _window(timing, timeline)
    if start >= end:
        raise ValueError(f"sporadic window for {effect.id} is outside the source")
    generator = _rng(recipe.seed, effect.id, "schedule")
    nominal_spacing = max(1, round(float(timeline.frame_rate) * 60 / timing.frequency_per_minute))
    initial_quiet = int(generator.integers(0, nominal_spacing + 1))
    cursor = start + initial_quiet
    events: list[EffectEvent] = []
    while cursor < end and len(events) < MAX_COMPILED_EVENTS:
        duration = int(
            generator.integers(
                timing.minimum_duration_frames,
                timing.maximum_duration_frames + 1,
            )
        )
        event_end = cursor + duration
        if event_end > end:
            break
        events.append(_event(recipe, effect, len(events), cursor, event_end))
        cooldown = int(
            generator.integers(
                timing.minimum_cooldown_frames,
                timing.maximum_cooldown_frames + 1,
            )
        )
        baseline = duration + cooldown
        extra_limit = max(0, nominal_spacing - baseline) * 2
        extra_quiet = int(generator.integers(0, extra_limit + 1)) if extra_limit else 0
        cursor = event_end + cooldown + extra_quiet
    return events


def _compile_events(
    recipe: RecipeV2,
    effect: EffectInstanceV2,
    timing: EventsTiming,
    timeline: MediaTimelineContext,
) -> list[EffectEvent]:
    events: list[EffectEvent] = []
    previous_end = -1
    for manual in timing.events:
        start = timeline.start_frame(manual.start_seconds)
        end = min(timeline.total_frames, start + manual.duration_frames)
        if start >= timeline.total_frames:
            raise ValueError(f"manual event for {effect.id} starts outside the source")
        if start < previous_end:
            raise ValueError(f"manual events for {effect.id} overlap after frame conversion")
        if effect.envelope.attack_frames + effect.envelope.release_frames > end - start:
            raise ValueError(f"envelope exceeds a clipped manual event for {effect.id}")
        events.append(_event(recipe, effect, len(events), start, end))
        previous_end = end
    return events


def _compile_effect(
    recipe: RecipeV2,
    effect: EffectInstanceV2,
    timeline: MediaTimelineContext,
) -> CompiledEffectPlan:
    timing = effect.timing
    if not effect.enabled or effect.intensity == 0:
        events: list[EffectEvent] = []
    elif isinstance(timing, SporadicTiming):
        events = _compile_sporadic(recipe, effect, timing, timeline)
    elif isinstance(timing, EventsTiming):
        events = _compile_events(recipe, effect, timing, timeline)
    else:
        start, end = _window(timing, timeline)
        if start >= end:
            raise ValueError(f"timing window for {effect.id} is outside the source")
        else:
            duration = end - start
            if effect.envelope.attack_frames + effect.envelope.release_frames > duration:
                raise ValueError(f"envelope exceeds the configured range for {effect.id}")
            events = [_event(recipe, effect, 0, start, end)]
    if len(events) >= MAX_COMPILED_EVENTS:
        raise ValueError(f"compiled schedule for {effect.id} reaches the safe event limit")
    return CompiledEffectPlan(effect, tuple(events), tuple(event.start_frame for event in events))


def compile_recipe(recipe: RecipeV2, timeline: MediaTimelineContext) -> CompiledRecipe:
    """Compile immutable, bounded effect intervals once for random-access evaluation."""

    from glitchcraft.effects.registry import apply_recipe_v2_defaults

    canonical = apply_recipe_v2_defaults(recipe)
    return CompiledRecipe(
        canonical,
        timeline,
        tuple(_compile_effect(canonical, effect, timeline) for effect in canonical.effects),
    )


def _curve(value: float, curve: str) -> float:
    value = min(1.0, max(0.0, value))
    if curve == "linear":
        return value
    if curve == "easeIn":
        return value * value
    if curve == "easeOut":
        return 1 - (1 - value) * (1 - value)
    if curve == "easeInOut":
        return value * value * (3 - 2 * value)
    if curve == "sharp":
        return value**4
    raise ValueError(f"unknown envelope curve: {curve}")


def envelope_value(relative_frame: int, duration: int, envelope: EffectEnvelope) -> float:
    """Evaluate an inclusive-start/exclusive-end envelope for one active interval."""

    if relative_frame < 0 or relative_frame >= duration:
        return 0
    attack = envelope.attack_frames
    release = envelope.release_frames
    if attack and relative_frame < attack:
        return _curve((relative_frame + 1) / attack, envelope.curve.value)
    if release and relative_frame >= duration - release:
        return _curve((duration - relative_frame - 1) / release, envelope.curve.value)
    return 1


@dataclass(frozen=True)
class EffectExecutionContext:
    """Typed random and temporal inputs supplied to a Recipe v2 operation."""

    root_seed: int
    frame_index: int
    effect: EffectInstanceV2
    activation: EffectActivation

    def _variation(self, channel: str) -> PerFrameVariation | PerEventVariation | SmoothVariation:
        specification = self.effect.variation.get(channel)
        if specification is None:
            raise KeyError(f"missing variation channel: {channel}")
        return specification

    def rng(self, channel: str, lane: int = 0) -> np.random.Generator:
        specification = self._variation(channel)
        if isinstance(specification, PerEventVariation):
            position = self.activation.event_index
        else:
            position = self.frame_index
        return _rng(self.root_seed, self.effect.id, f"variation:{channel}", position, lane)

    def sample(self, channel: str, lane: int = 0) -> float:
        specification = self._variation(channel)
        if not isinstance(specification, SmoothVariation):
            return float(self.rng(channel, lane).random())
        relative = self.activation.event_relative_frame or 0
        lower = relative // specification.period_frames
        fraction = (relative % specification.period_frames) / specification.period_frames
        smooth_fraction = fraction * fraction * (3 - 2 * fraction)
        left = float(
            _rng(
                self.root_seed,
                self.effect.id,
                f"smooth:{channel}",
                self.activation.event_index,
                lower,
                lane,
            ).random()
        )
        right = float(
            _rng(
                self.root_seed,
                self.effect.id,
                f"smooth:{channel}",
                self.activation.event_index,
                lower + 1,
                lane,
            ).random()
        )
        return left + (right - left) * smooth_fraction

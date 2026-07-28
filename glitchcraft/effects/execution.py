"""Recipe v2 effect execution with centralized intensity scaling."""

from __future__ import annotations

from typing import cast

import cv2
import numpy as np

from glitchcraft.contracts.effects import (
    ColorBleedParameters,
    EffectType,
    FlickerParameters,
    FrameShiftParameters,
    HorizontalGlitchParameters,
    NoiseParameters,
    ParameterModel,
    PixelationParameters,
    ScanLinesParameters,
    StaticParameters,
)
from glitchcraft.effects.registry import get_effect_definition
from glitchcraft.effects.temporal import EffectExecutionContext
from glitchcraft.media.color import RGBFrame, validate_rgb


def scale_parameters(parameters: ParameterModel, intensity: float) -> ParameterModel:
    """Scale a valid parameter model toward its visually inactive identity."""

    amount = min(1.0, max(0.0, intensity))
    if isinstance(parameters, NoiseParameters):
        return parameters.model_copy(
            update={
                "amount": parameters.amount * amount,
                "strength": round(parameters.strength * amount),
            }
        )
    if isinstance(parameters, PixelationParameters):
        return parameters.model_copy(
            update={"pixel_size": max(1, round(1 + (parameters.pixel_size - 1) * amount))}
        )
    if isinstance(parameters, HorizontalGlitchParameters):
        return parameters.model_copy(
            update={
                "count": max(0, round(parameters.count * amount)),
                "shift": max(0, round(parameters.shift * amount)),
            }
        )
    if isinstance(parameters, FrameShiftParameters):
        return parameters.model_copy(
            update={
                "max_x": max(0, round(parameters.max_x * amount)),
                "max_y": max(0, round(parameters.max_y * amount)),
            }
        )
    if isinstance(parameters, ColorBleedParameters):
        return parameters.model_copy(
            update={"max_shift": max(0, round(parameters.max_shift * amount))}
        )
    if isinstance(parameters, ScanLinesParameters):
        return parameters.model_copy(update={"darkness": 1 + (parameters.darkness - 1) * amount})
    if isinstance(parameters, StaticParameters):
        return parameters.model_copy(update={"intensity": parameters.intensity * amount})
    if isinstance(parameters, FlickerParameters):
        return parameters.model_copy(
            update={
                "minimum": 1 + (parameters.minimum - 1) * amount,
                "maximum": 1 + (parameters.maximum - 1) * amount,
            }
        )
    raise TypeError(f"unsupported parameter model: {type(parameters).__name__}")


def _blend(source: RGBFrame, transformed: RGBFrame, amount: float) -> RGBFrame:
    if amount >= 1:
        return transformed
    return cast(
        RGBFrame,
        np.rint(source.astype(np.float32) * (1 - amount) + transformed.astype(np.float32) * amount)
        .clip(0, 255)
        .astype(np.uint8),
    )


def _horizontal_glitch(
    frame: RGBFrame,
    parameters: HorizontalGlitchParameters,
    context: EffectExecutionContext,
) -> RGBFrame:
    output = frame.copy()
    intensity = context.activation.effective_intensity
    if parameters.count == 0 or parameters.shift == 0 or intensity <= 0:
        return output
    layout = context.rng("layout")
    low = max(1, parameters.count - 2)
    actual_count = int(layout.integers(low, parameters.count + 3))
    applied_count = max(0, round(actual_count * intensity))
    height = output.shape[0]
    maximum_band_height = max(1, height // 10)
    bands = [
        (
            int(layout.integers(0, height)),
            int(layout.integers(1, maximum_band_height + 1)),
        )
        for _ in range(actual_count)
    ]
    for lane, (start, band_height) in enumerate(bands[:applied_count]):
        end = min(height, start + band_height)
        shift = round((context.sample("offset", lane) * 2 - 1) * parameters.shift * intensity)
        if shift:
            output[start:end, :] = np.roll(output[start:end, :], shift, axis=1)
    return output


def _frame_shift(
    frame: RGBFrame,
    parameters: FrameShiftParameters,
    context: EffectExecutionContext,
) -> RGBFrame:
    intensity = context.activation.effective_intensity
    dx = round((context.sample("offset", 0) * 2 - 1) * parameters.max_x * intensity)
    dy = round((context.sample("offset", 1) * 2 - 1) * parameters.max_y * intensity)
    if dx == 0 and dy == 0:
        return frame.copy()
    matrix = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    height, width, _ = frame.shape
    return cast(
        RGBFrame,
        cv2.warpAffine(
            frame,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0),
        ),
    )


def _color_bleed(
    frame: RGBFrame,
    parameters: ColorBleedParameters,
    context: EffectExecutionContext,
) -> RGBFrame:
    intensity = context.activation.effective_intensity
    red = round((context.sample("channels", 0) * 2 - 1) * parameters.max_shift * intensity)
    blue = round((context.sample("channels", 1) * 2 - 1) * parameters.max_shift * intensity)
    output = frame.copy()
    output[:, :, 0] = np.roll(frame[:, :, 0], red, axis=1)
    output[:, :, 2] = np.roll(frame[:, :, 2], blue, axis=1)
    return output


def _flicker(
    frame: RGBFrame,
    parameters: FlickerParameters,
    context: EffectExecutionContext,
) -> RGBFrame:
    intensity = context.activation.effective_intensity
    minimum = 1 + (parameters.minimum - 1) * intensity
    maximum = 1 + (parameters.maximum - 1) * intensity
    factor = minimum + (maximum - minimum) * context.sample("level")
    return np.clip(frame.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def apply_effect_v2(frame: RGBFrame, context: EffectExecutionContext) -> RGBFrame:
    """Apply one active effect using its temporal execution context."""

    intensity = context.activation.effective_intensity
    if intensity <= 0:
        return frame.copy()
    parameters = context.effect.parameter_model()
    effect_type = context.effect.type
    if effect_type == EffectType.HORIZONTAL_GLITCH:
        assert isinstance(parameters, HorizontalGlitchParameters)
        return _horizontal_glitch(frame, parameters, context)
    if effect_type == EffectType.FRAME_SHIFT:
        assert isinstance(parameters, FrameShiftParameters)
        return _frame_shift(frame, parameters, context)
    if effect_type == EffectType.COLOR_BLEED:
        assert isinstance(parameters, ColorBleedParameters)
        return _color_bleed(frame, parameters, context)
    if effect_type == EffectType.FLICKER:
        assert isinstance(parameters, FlickerParameters)
        return _flicker(frame, parameters, context)

    scaled = scale_parameters(parameters, intensity)
    definition = get_effect_definition(effect_type)
    channel = next(iter(context.effect.variation), None)
    generator = context.rng(channel) if channel is not None else np.random.default_rng(0)
    transformed = validate_rgb(definition.operation(frame, scaled, generator))
    if effect_type == EffectType.PIXELATION and 0 < intensity < 1:
        return _blend(frame, transformed, intensity)
    return transformed

"""Individual RGB uint8 effect operations."""

from collections.abc import Callable
from typing import cast

import cv2
import numpy as np

from glitchcraft.contracts.effects import (
    ColorBleedParameters,
    FlickerParameters,
    FrameShiftParameters,
    HorizontalGlitchParameters,
    NoiseParameters,
    ParameterModel,
    PixelationParameters,
    ScanLinesParameters,
    StaticParameters,
)
from glitchcraft.media.color import RGBFrame

Operation = Callable[[RGBFrame, ParameterModel, np.random.Generator], RGBFrame]


def noise(frame: RGBFrame, params: ParameterModel, rng: np.random.Generator) -> RGBFrame:
    assert isinstance(params, NoiseParameters)
    output = frame.copy()
    total_pixels = output.shape[0] * output.shape[1]
    count = min(total_pixels, int((params.amount / 100) * total_pixels))
    if count == 0 or params.strength == 0:
        return output
    indices = rng.choice(total_pixels, count, replace=False)
    coordinates = np.unravel_index(indices, output.shape[:2])
    y_coords = coordinates[0]
    x_coords = coordinates[1]
    if params.monochromatic:
        mono_delta = rng.integers(-params.strength, params.strength + 1, count).reshape(-1, 1)
        original = output[y_coords, x_coords].mean(axis=1, keepdims=True)
        changed = np.clip(original + mono_delta, 0, 255).astype(np.uint8)
        output[y_coords, x_coords] = np.repeat(changed, 3, axis=1)
    else:
        color_delta = rng.integers(-params.strength, params.strength + 1, (count, 3))
        original = output[y_coords, x_coords].astype(np.int16)
        output[y_coords, x_coords] = np.clip(original + color_delta, 0, 255).astype(np.uint8)
    return output


def pixelation(frame: RGBFrame, params: ParameterModel, _rng: np.random.Generator) -> RGBFrame:
    assert isinstance(params, PixelationParameters)
    if params.pixel_size == 1:
        return frame.copy()
    height, width, _ = frame.shape
    reduced = cv2.resize(
        frame,
        (max(1, width // params.pixel_size), max(1, height // params.pixel_size)),
        interpolation=cv2.INTER_LINEAR,
    )
    return cast(
        RGBFrame,
        cv2.resize(reduced, (width, height), interpolation=cv2.INTER_NEAREST),
    )


def horizontal_glitch(
    frame: RGBFrame, params: ParameterModel, rng: np.random.Generator
) -> RGBFrame:
    """Displace complete horizontal bands, wrapping at frame edges."""
    assert isinstance(params, HorizontalGlitchParameters)
    output = frame.copy()
    height = output.shape[0]
    if params.count == 0 or params.shift == 0:
        return output
    low = max(1, params.count - 2)
    high = params.count + 2
    actual_count = int(rng.integers(low, high + 1))
    max_band_height = max(1, height // 10)
    for _ in range(actual_count):
        start = int(rng.integers(0, height))
        band_height = int(rng.integers(1, max_band_height + 1))
        end = min(height, start + band_height)
        shift = int(rng.integers(-params.shift, params.shift + 1))
        output[start:end, :] = np.roll(output[start:end, :], shift, axis=1)
    return output


def frame_shift(frame: RGBFrame, params: ParameterModel, rng: np.random.Generator) -> RGBFrame:
    """Translate the full frame with a constant black border."""
    assert isinstance(params, FrameShiftParameters)
    if params.max_x == 0 and params.max_y == 0:
        return frame.copy()
    dx = int(rng.integers(-params.max_x, params.max_x + 1)) if params.max_x else 0
    dy = int(rng.integers(-params.max_y, params.max_y + 1)) if params.max_y else 0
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


def color_bleed(frame: RGBFrame, params: ParameterModel, rng: np.random.Generator) -> RGBFrame:
    """Shift red and blue channels horizontally; green remains fixed."""
    assert isinstance(params, ColorBleedParameters)
    output = frame.copy()
    if params.max_shift == 0:
        return output
    red_shift = int(rng.integers(-params.max_shift, params.max_shift + 1))
    blue_shift = int(rng.integers(-params.max_shift, params.max_shift + 1))
    output[:, :, 0] = np.roll(frame[:, :, 0], red_shift, axis=1)
    output[:, :, 2] = np.roll(frame[:, :, 2], blue_shift, axis=1)
    return output


def scan_lines(frame: RGBFrame, params: ParameterModel, _rng: np.random.Generator) -> RGBFrame:
    """Multiply every gap-th row by darkness (1 is unchanged, 0 is black)."""
    assert isinstance(params, ScanLinesParameters)
    output = frame.copy()
    if params.darkness == 1:
        return output
    output[:: params.gap] = np.rint(output[:: params.gap] * params.darkness).astype(np.uint8)
    return output


def static(frame: RGBFrame, params: ParameterModel, rng: np.random.Generator) -> RGBFrame:
    assert isinstance(params, StaticParameters)
    output = frame.copy()
    if params.intensity == 0:
        return output
    mask = rng.random(output.shape) < params.intensity
    values = rng.integers(0, 256, output.shape, dtype=np.uint8)
    output[mask] = values[mask]
    return output


def flicker(frame: RGBFrame, params: ParameterModel, rng: np.random.Generator) -> RGBFrame:
    assert isinstance(params, FlickerParameters)
    factor = (
        params.minimum
        if params.minimum == params.maximum
        else float(rng.uniform(params.minimum, params.maximum))
    )
    if factor == 1:
        return frame.copy()
    return np.clip(frame.astype(np.float32) * factor, 0, 255).astype(np.uint8)

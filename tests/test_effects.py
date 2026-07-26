import hashlib
import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from glitchcraft.contracts.effects import EffectInstance, Recipe
from glitchcraft.effects.engine import apply_effect_stack
from glitchcraft.effects.registry import EFFECT_REGISTRY
from glitchcraft.errors import EffectProcessingError

EFFECT_CASES = [
    ("noise", {"amount": 50, "strength": 30}, True),
    ("pixelation", {"pixel_size": 3}, False),
    ("horizontal_glitch", {"count": 4, "shift": 3}, True),
    ("frame_shift", {"max_x": 2, "max_y": 2}, True),
    ("color_bleed", {"max_shift": 3}, True),
    ("scan_lines", {"gap": 2, "darkness": 0.3}, False),
    ("static", {"intensity": 0.5}, True),
    ("flicker", {"minimum": 0.5, "maximum": 0.8}, True),
]


def recipe(effect_type: str, parameters: dict, seed: int = 123) -> Recipe:
    return Recipe(
        seed=seed,
        effects=[EffectInstance(id=f"{effect_type}-1", type=effect_type, parameters=parameters)],
    )


@pytest.mark.parametrize(("effect_type", "parameters", "stochastic"), EFFECT_CASES)
def test_effect_shape_type_immutability_and_determinism(
    frame: np.ndarray, effect_type: str, parameters: dict, stochastic: bool
) -> None:
    original = frame.copy()
    treatment = recipe(effect_type, parameters)
    first = apply_effect_stack(frame, treatment)
    second = apply_effect_stack(frame, treatment)
    assert np.array_equal(frame, original)
    assert first.shape == frame.shape
    assert first.dtype == np.uint8
    assert np.array_equal(first, second)
    assert EFFECT_REGISTRY[treatment.effects[0].type].stochastic is stochastic


@pytest.mark.parametrize(
    ("effect_type", "parameters"),
    [
        ("noise", {"amount": 0, "strength": 10}),
        ("noise", {"amount": 10, "strength": 0}),
        ("pixelation", {"pixel_size": 1}),
        ("horizontal_glitch", {"count": 0, "shift": 10}),
        ("horizontal_glitch", {"count": 10, "shift": 0}),
        ("frame_shift", {"max_x": 0, "max_y": 0}),
        ("color_bleed", {"max_shift": 0}),
        ("scan_lines", {"gap": 1, "darkness": 1}),
        ("static", {"intensity": 0}),
        ("flicker", {"minimum": 1, "maximum": 1}),
    ],
)
def test_no_op_boundaries(frame: np.ndarray, effect_type: str, parameters: dict) -> None:
    assert np.array_equal(frame, apply_effect_stack(frame, recipe(effect_type, parameters)))


@pytest.mark.parametrize(
    ("effect_type", "parameters"),
    [
        ("noise", {"amount": 100, "strength": 100}),
        ("horizontal_glitch", {"count": 10, "shift": 10}),
        ("frame_shift", {"max_x": 10, "max_y": 10}),
        ("color_bleed", {"max_shift": 10}),
        ("static", {"intensity": 1}),
        ("flicker", {"minimum": 0, "maximum": 2}),
    ],
)
def test_stochastic_effects_change_with_seed(
    frame: np.ndarray, effect_type: str, parameters: dict
) -> None:
    left = apply_effect_stack(frame, recipe(effect_type, parameters, 1))
    right = apply_effect_stack(frame, recipe(effect_type, parameters, 999))
    assert not np.array_equal(left, right)


@pytest.mark.parametrize(
    ("effect_type", "parameters"),
    [
        ("pixelation", {"pixel_size": 2}),
        ("scan_lines", {"gap": 2, "darkness": 0.5}),
        ("flicker", {"minimum": 0.5, "maximum": 0.5}),
    ],
)
def test_deterministic_effects_ignore_seed(
    frame: np.ndarray, effect_type: str, parameters: dict
) -> None:
    assert np.array_equal(
        apply_effect_stack(frame, recipe(effect_type, parameters, 1)),
        apply_effect_stack(frame, recipe(effect_type, parameters, 999)),
    )


@pytest.mark.parametrize(("effect_type", "parameters", "_"), EFFECT_CASES)
def test_tiny_images_are_safe(effect_type: str, parameters: dict, _: bool) -> None:
    tiny = np.array([[[11, 22, 33]]], dtype=np.uint8)
    result = apply_effect_stack(tiny, recipe(effect_type, parameters))
    assert result.shape == (1, 1, 3)


def test_monochromatic_noise_changes_selected_pixels_to_gray() -> None:
    frame = np.full((3, 3, 3), [10, 100, 220], dtype=np.uint8)
    result = apply_effect_stack(
        frame,
        recipe("noise", {"amount": 100, "strength": 10, "monochromatic": True}),
    )
    assert np.array_equal(result[:, :, 0], result[:, :, 1])
    assert np.array_equal(result[:, :, 1], result[:, :, 2])


def test_color_bleed_uses_rgb_channel_order() -> None:
    frame = np.zeros((2, 12, 3), dtype=np.uint8)
    frame[:, :, 0] = np.arange(12)
    frame[:, :, 1] = 80
    frame[:, :, 2] = np.arange(12) + 100
    result = apply_effect_stack(frame, recipe("color_bleed", {"max_shift": 4}))
    assert np.array_equal(result[:, :, 1], frame[:, :, 1])
    assert sorted(result[0, :, 0]) == sorted(frame[0, :, 0])
    assert sorted(result[0, :, 2]) == sorted(frame[0, :, 2])


def test_disabled_effect_is_retained_but_skipped(frame: np.ndarray) -> None:
    treatment = Recipe(
        seed=1,
        effects=[
            EffectInstance(
                id="disabled",
                type="static",
                enabled=False,
                parameters={"intensity": 1},
            )
        ],
    )
    assert treatment.effects[0].enabled is False
    assert np.array_equal(frame, apply_effect_stack(frame, treatment))


def test_order_is_meaningful(frame: np.ndarray) -> None:
    scan = EffectInstance(id="scan", type="scan_lines", parameters={"gap": 2, "darkness": 0})
    shift = EffectInstance(id="shift", type="frame_shift", parameters={"max_x": 0, "max_y": 2})
    first = apply_effect_stack(frame, Recipe(seed=15, effects=[scan, shift]))
    second = apply_effect_stack(frame, Recipe(seed=15, effects=[shift, scan]))
    assert not np.array_equal(first, second)


def test_duplicate_types_have_isolated_random_streams(frame: np.ndarray) -> None:
    second = EffectInstance(id="second", type="static", parameters={"intensity": 0.3})
    base = Recipe(seed=9, effects=[second])
    with_extra_disabled = Recipe(
        seed=9,
        effects=[
            EffectInstance(
                id="first",
                type="noise",
                enabled=False,
                parameters={"amount": 100, "strength": 100},
            ),
            second,
        ],
    )
    assert np.array_equal(
        apply_effect_stack(frame, base),
        apply_effect_stack(frame, with_extra_disabled),
    )


def test_frame_index_is_reproducible_and_changes_stochastic_output(frame: np.ndarray) -> None:
    treatment = recipe("static", {"intensity": 0.5})
    assert np.array_equal(
        apply_effect_stack(frame, treatment, frame_index=3),
        apply_effect_stack(frame, treatment, frame_index=3),
    )
    assert not np.array_equal(
        apply_effect_stack(frame, treatment, frame_index=3),
        apply_effect_stack(frame, treatment, frame_index=4),
    )


def test_cross_process_determinism() -> None:
    payload = json.dumps(
        {
            "schemaVersion": 1,
            "seed": 184729,
            "effects": [
                {
                    "id": "effect-1",
                    "type": "noise",
                    "parameters": {"amount": 50, "strength": 18},
                }
            ],
        }
    )
    code = f"""
import hashlib
import numpy as np
from glitchcraft.contracts.effects import Recipe
from glitchcraft.effects.engine import apply_effect_stack
recipe = Recipe.model_validate({payload})
frame = np.arange(120, dtype=np.uint8).reshape(5, 8, 3)
print(hashlib.sha256(apply_effect_stack(frame, recipe, 7).tobytes()).hexdigest())
"""
    hashes = [
        subprocess.check_output([sys.executable, "-c", code], text=True).strip() for _ in range(2)
    ]
    assert hashes[0] == hashes[1]
    assert len(hashes[0]) == len(hashlib.sha256().hexdigest())


def test_invalid_frame_and_wrapped_operation_failure(frame: np.ndarray, monkeypatch) -> None:
    with pytest.raises(ValueError):
        apply_effect_stack(frame.astype(np.float32), Recipe(seed=1))

    treatment = recipe("noise", {"amount": 1})
    definition = EFFECT_REGISTRY[treatment.effects[0].type]

    def fail(*_args):
        raise RuntimeError("private detail")

    monkeypatch.setitem(
        EFFECT_REGISTRY, treatment.effects[0].type, replace(definition, operation=fail)
    )
    with pytest.raises(EffectProcessingError, match="noise-1"):
        apply_effect_stack(frame, treatment)

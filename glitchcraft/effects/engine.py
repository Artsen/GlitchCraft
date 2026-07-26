"""Ordered deterministic effect-pipeline execution."""

import numpy as np
from numpy.typing import NDArray

from glitchcraft.contracts.effects import Recipe
from glitchcraft.effects.randomness import effect_rng
from glitchcraft.effects.registry import get_effect_definition
from glitchcraft.errors import EffectProcessingError
from glitchcraft.media.color import RGBFrame, validate_rgb


def apply_effect_stack(
    frame_rgb: NDArray[np.generic],
    recipe: Recipe,
    frame_index: int = 0,
) -> RGBFrame:
    """Apply enabled effects in recipe order and return a caller-independent frame."""
    source = validate_rgb(frame_rgb)
    output = source.copy()
    for effect in recipe.effects:
        if not effect.enabled:
            continue
        definition = get_effect_definition(effect.type)
        rng = effect_rng(recipe.seed, effect.id, frame_index)
        try:
            output = validate_rgb(definition.operation(output, effect.parameter_model(), rng))
        except Exception as exc:
            raise EffectProcessingError(effect.id, effect.type.value, str(exc)) from exc
    return output

"""Ordered deterministic effect-pipeline execution."""

import numpy as np
from numpy.typing import NDArray

from glitchcraft.contracts.effects import Recipe, RecipeDocument, RecipeV2
from glitchcraft.effects.execution import apply_effect_v2
from glitchcraft.effects.randomness import effect_rng
from glitchcraft.effects.registry import get_effect_definition
from glitchcraft.effects.temporal import CompiledRecipe, EffectExecutionContext
from glitchcraft.errors import EffectProcessingError
from glitchcraft.media.color import RGBFrame, validate_rgb


def apply_effect_stack(
    frame_rgb: NDArray[np.generic],
    recipe: RecipeDocument,
    frame_index: int = 0,
    *,
    compiled_recipe: CompiledRecipe | None = None,
) -> RGBFrame:
    """Apply enabled effects in recipe order and return a caller-independent frame."""
    source = validate_rgb(frame_rgb)
    output = source.copy()
    if isinstance(recipe, RecipeV2):
        if compiled_recipe is None:
            raise ValueError("Recipe v2 requires a compiled temporal plan")
        for plan in compiled_recipe.effects:
            activation = plan.activation_at(frame_index)
            if not activation.active:
                continue
            context = EffectExecutionContext(recipe.seed, frame_index, plan.effect, activation)
            try:
                output = validate_rgb(apply_effect_v2(output, context))
            except Exception as exc:
                raise EffectProcessingError(
                    plan.effect.id, plan.effect.type.value, str(exc)
                ) from exc
        return output

    assert isinstance(recipe, Recipe)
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

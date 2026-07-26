"""Contracts for source-aware image preview and export."""

from typing import Annotated

from pydantic import Field

from glitchcraft.contracts.effects import MAX_SEED, ContractModel, Recipe


class ImageRecipeRequest(ContractModel):
    recipe: Recipe


class ImageSourceOptions(ContractModel):
    seed: Annotated[int | None, Field(ge=0, le=MAX_SEED)] = None

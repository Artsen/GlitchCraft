import pytest

from glitchcraft.effects.randomness import derive_seed, effect_rng


def test_stable_seed_components_and_rng() -> None:
    assert derive_seed(1, "effect", 2) == derive_seed(1, "effect", 2)
    assert derive_seed(1, "effect", 2) != derive_seed(2, "effect", 2)
    assert derive_seed(1, "effect", 2) != derive_seed(1, "other", 2)
    assert derive_seed(1, "effect", 2) != derive_seed(1, "effect", 3)
    assert effect_rng(1, "x", 0).integers(1000) == effect_rng(1, "x", 0).integers(1000)


def test_negative_frame_is_rejected() -> None:
    with pytest.raises(ValueError):
        derive_seed(1, "effect", -1)

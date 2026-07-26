from glitchcraft.contracts.effects import EffectType
from glitchcraft.effects.registry import EFFECT_REGISTRY, get_effect_definition


def test_registry_is_complete_and_has_control_metadata() -> None:
    assert set(EFFECT_REGISTRY) == set(EffectType)
    for effect_type, definition in EFFECT_REGISTRY.items():
        assert definition.type is effect_type
        assert definition.display_name
        assert definition.description
        assert definition.media_types == ("image", "video")
        assert definition.defaults
        assert definition.parameters
        assert get_effect_definition(effect_type) is definition

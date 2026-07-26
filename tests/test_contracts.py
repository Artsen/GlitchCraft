import pytest
from pydantic import ValidationError

from glitchcraft.contracts.effects import EffectInstance, Recipe
from glitchcraft.contracts.legacy import FullVideoRequest, LegacyParameters


def test_recipe_alias_and_stable_serialization() -> None:
    recipe = Recipe.model_validate(
        {
            "schemaVersion": 1,
            "seed": 42,
            "effects": [{"id": "one", "type": "noise", "parameters": {}}],
        }
    )
    assert recipe.model_dump(by_alias=True)["schemaVersion"] == 1
    assert recipe.effects[0].parameters == {
        "amount": 10.0,
        "strength": 10,
        "monochromatic": False,
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"schemaVersion": 2, "seed": 1, "effects": []},
        {"schemaVersion": 1, "seed": -1, "effects": []},
        {"schemaVersion": 1, "seed": 2**63, "effects": []},
        {"schemaVersion": 1, "seed": 1, "effects": [], "surprise": True},
        {
            "schemaVersion": 1,
            "seed": 1,
            "effects": [{"id": "x", "type": "unknown", "parameters": {}}],
        },
        {
            "schemaVersion": 1,
            "seed": 1,
            "effects": [
                {"id": "x", "type": "noise", "parameters": {}},
                {"id": "x", "type": "static", "parameters": {}},
            ],
        },
    ],
)
def test_recipe_rejects_invalid_contract(payload: dict) -> None:
    with pytest.raises(ValidationError):
        Recipe.model_validate(payload)


def test_unknown_parameter_is_rejected() -> None:
    with pytest.raises(ValidationError, match="extra"):
        EffectInstance(
            id="noise",
            type="noise",
            parameters={"amount": 1, "unknown": 2},
        )


@pytest.mark.parametrize(
    ("effect_type", "parameters"),
    [
        ("noise", {"amount": -1}),
        ("pixelation", {"pixel_size": 0}),
        ("horizontal_glitch", {"count": -1}),
        ("frame_shift", {"max_x": -1}),
        ("color_bleed", {"max_shift": -1}),
        ("scan_lines", {"gap": 0}),
        ("static", {"intensity": 1.1}),
        ("flicker", {"minimum": 1.1, "maximum": 0.9}),
    ],
)
def test_effect_parameter_boundaries(effect_type: str, parameters: dict) -> None:
    with pytest.raises(ValidationError):
        EffectInstance(id="effect", type=effect_type, parameters=parameters)


def test_legacy_translation_preserves_order_and_external_distortion_name() -> None:
    recipe = LegacyParameters(seed=7, glitch=True, distortion=True, static=True).to_recipe()
    assert [item.type.value for item in recipe.effects] == [
        "noise",
        "pixelation",
        "horizontal_glitch",
        "frame_shift",
        "color_bleed",
        "scan_lines",
        "static",
        "flicker",
    ]
    assert recipe.effects[3].id == "legacy-distortion"


def test_legacy_generates_seed_and_rejects_bad_flicker() -> None:
    assert 0 <= LegacyParameters().to_recipe().seed < 2**63
    with pytest.raises(ValidationError):
        LegacyParameters(flicker_min=2, flicker_max=1)


def test_full_video_request_rejects_unknown_json() -> None:
    with pytest.raises(ValidationError):
        FullVideoRequest(
            input_file="in.mp4",
            output_file="out.mp4",
            unexpected=True,
        )

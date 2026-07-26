from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from glitchcraft.application import create_app


def image_file(
    *,
    size: tuple[int, int] = (8, 6),
    color: tuple[int, int, int] = (20, 90, 200),
    image_format: str = "PNG",
) -> BytesIO:
    stream = BytesIO()
    Image.new("RGB", size, color).save(stream, image_format)
    stream.seek(0)
    return stream


def upload_source(client, *, seed: int | None = 123, filename: str = "example.png"):
    data = {"image": (image_file(), filename)}
    if seed is not None:
        data["seed"] = str(seed)
    return client.post(
        "/api/image-sources",
        data=data,
        content_type="multipart/form-data",
    )


def recipe(
    seed: int = 123,
    *,
    effect_type: str = "noise",
    parameters: dict | None = None,
) -> dict:
    return {
        "recipe": {
            "schemaVersion": 1,
            "seed": seed,
            "effects": [
                {
                    "id": "effect-1",
                    "type": effect_type,
                    "enabled": True,
                    "parameters": parameters
                    or {"amount": 100, "strength": 40, "monochromatic": False},
                }
            ],
        }
    }


def decode_rgb(data: bytes) -> np.ndarray:
    with Image.open(BytesIO(data)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def test_successful_upload_returns_opaque_metadata_without_processing(client, app) -> None:
    response = upload_source(client, seed=456)
    assert response.status_code == 201
    assert response.json == {
        "sourceId": response.json["sourceId"],
        "originalName": "example.png",
        "width": 8,
        "height": 6,
        "format": "PNG",
        "originalUrl": f"/api/image-sources/{response.json['sourceId']}/original",
        "seed": 456,
    }
    assert len(response.json["sourceId"]) >= 32
    assert str(Path(app.config["UPLOAD_FOLDER"])) not in response.text
    assert not list(Path(app.config["OUTPUT_FOLDER"]).glob("*.png"))


def test_upload_generates_seed_when_absent(client) -> None:
    response = upload_source(client, seed=None)
    assert response.status_code == 201
    assert 0 <= response.json["seed"] < 2**63


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"image": (image_file(), "source.exe")}, "Unsupported image extension"),
        ({"image": (BytesIO(b"not an image"), "source.png")}, "could not be decoded"),
        (
            {"image": (image_file(image_format="GIF"), "source.png")},
            "format is not supported",
        ),
        ({"seed": "1"}, "Select an image"),
    ],
)
def test_upload_rejects_invalid_images(client, data: dict, message: str) -> None:
    response = client.post(
        "/api/image-sources",
        data=data,
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert message in response.json["message"]


def test_upload_rejects_pixel_limit_and_unknown_field(client, app) -> None:
    app.config["MAX_IMAGE_PIXELS"] = 10
    too_large = upload_source(client)
    assert too_large.status_code == 400
    assert "pixel count" in too_large.json["message"]

    unknown = client.post(
        "/api/image-sources",
        data={"image": (image_file(size=(1, 1)), "x.png"), "unknown": "value"},
        content_type="multipart/form-data",
    )
    assert unknown.status_code == 400


def test_original_is_inline_no_store_and_unknown_is_404(client) -> None:
    uploaded = upload_source(client)
    response = client.get(uploaded.json["originalUrl"])
    assert response.status_code == 200
    assert response.mimetype == "image/png"
    assert response.headers["Content-Disposition"] == "inline"
    assert "no-store" in response.headers["Cache-Control"]
    assert client.get("/api/image-sources/not-real/original").status_code == 404


def test_preview_is_deterministic_png_and_creates_no_output(client, app) -> None:
    source_id = upload_source(client).json["sourceId"]
    endpoint = f"/api/image-sources/{source_id}/preview"
    first = client.post(endpoint, json=recipe())
    second = client.post(endpoint, json=recipe())
    assert first.status_code == 200
    assert first.mimetype == "image/png"
    assert "no-store" in first.headers["Cache-Control"]
    assert first.data == second.data
    assert not list((Path(app.config["DATA_ROOT"]) / "outputs" / "images").glob("*.png"))


def test_stochastic_preview_changes_by_seed_but_deterministic_does_not(client) -> None:
    source_id = upload_source(client).json["sourceId"]
    endpoint = f"/api/image-sources/{source_id}/preview"
    stochastic_a = client.post(endpoint, json=recipe(1)).data
    stochastic_b = client.post(endpoint, json=recipe(2)).data
    assert stochastic_a != stochastic_b

    pixel = {"pixel_size": 3}
    deterministic_a = client.post(
        endpoint, json=recipe(1, effect_type="pixelation", parameters=pixel)
    ).data
    deterministic_b = client.post(
        endpoint, json=recipe(2, effect_type="pixelation", parameters=pixel)
    ).data
    assert deterministic_a == deterministic_b


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {"recipe": {"schemaVersion": 1, "seed": 1, "effects": []}, "unknown": True},
        {"recipe": {"schemaVersion": 2, "seed": 1, "effects": []}},
        {"recipe": {"schemaVersion": 1, "seed": -1, "effects": []}},
    ],
)
def test_preview_rejects_invalid_contracts(client, payload) -> None:
    source_id = upload_source(client).json["sourceId"]
    response = client.post(
        f"/api/image-sources/{source_id}/preview",
        json=payload,
    )
    assert response.status_code == 400
    assert response.json["status"] == "error"


def test_unknown_source_preview_and_export_return_404(client) -> None:
    assert client.post("/api/image-sources/missing/preview", json=recipe()).status_code == 404
    assert client.post("/api/image-sources/missing/export", json=recipe()).status_code == 404


def test_export_creates_one_opaque_output_identical_to_preview(client, app) -> None:
    uploaded = upload_source(client)
    source_id = uploaded.json["sourceId"]
    endpoint = f"/api/image-sources/{source_id}"
    preview = client.post(f"{endpoint}/preview", json=recipe())
    exported = client.post(f"{endpoint}/export", json=recipe())
    assert exported.status_code == 201
    assert exported.json["fileName"] == "example-glitchcraft.png"
    assert "outputId" in exported.json
    assert str(Path(app.config["OUTPUT_FOLDER"])) not in exported.text
    managed_outputs = Path(app.config["DATA_ROOT"]) / "outputs" / "images"
    assert len(list(managed_outputs.glob("*.png"))) == 1

    inline = client.get(exported.json["previewUrl"])
    download = client.get(exported.json["downloadUrl"])
    assert inline.status_code == 200
    assert inline.headers["Content-Disposition"] == "inline"
    assert download.status_code == 200
    assert download.headers["Content-Disposition"].startswith("attachment;")
    assert decode_rgb(preview.data).tolist() == decode_rgb(inline.data).tolist()
    assert inline.data == download.data


def test_unknown_outputs_return_404(client) -> None:
    assert client.get("/api/image-outputs/missing").status_code == 404
    assert client.get("/api/image-outputs/missing/download").status_code == 404


def test_unexpected_image_failures_are_controlled(client, monkeypatch) -> None:
    monkeypatch.setattr(
        "glitchcraft.web.routes.inspect_image",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("private path")),
    )
    uploaded = upload_source(client)
    assert uploaded.status_code == 500
    assert uploaded.json == {"status": "error", "message": "Image upload failed."}

    monkeypatch.undo()
    source_id = upload_source(client).json["sourceId"]
    monkeypatch.setattr(
        "glitchcraft.web.routes._process_source",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("private path")),
    )
    preview = client.post(f"/api/image-sources/{source_id}/preview", json=recipe())
    assert preview.status_code == 500
    assert "private path" not in preview.text

    monkeypatch.undo()
    source_id = upload_source(client).json["sourceId"]
    monkeypatch.setattr(
        "glitchcraft.web.routes.save_image_rgb",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("private path")),
    )
    exported = client.post(f"/api/image-sources/{source_id}/export", json=recipe())
    assert exported.status_code == 500
    assert "private path" not in exported.text


def test_sources_outputs_and_recipe_survive_application_restart(app) -> None:
    first_client = app.test_client()
    uploaded = upload_source(first_client)
    source_id = uploaded.json["sourceId"]
    preview = first_client.post(f"/api/image-sources/{source_id}/preview", json=recipe())
    exported = first_client.post(f"/api/image-sources/{source_id}/export", json=recipe())
    output_id = exported.json["outputId"]

    restarted = create_app(
        {
            "TESTING": True,
            "UPLOAD_FOLDER": app.config["UPLOAD_FOLDER"],
            "OUTPUT_FOLDER": app.config["OUTPUT_FOLDER"],
            "PREVIEW_FOLDER": app.config["PREVIEW_FOLDER"],
            "DATA_ROOT": app.config["DATA_ROOT"],
            "MANIFEST_PATH": app.config["MANIFEST_PATH"],
            "TEMPORARY_FOLDER": app.config["TEMPORARY_FOLDER"],
        }
    )
    client = restarted.test_client()
    assert client.get(f"/api/image-sources/{source_id}/original").status_code == 200
    restored_preview = client.post(f"/api/image-sources/{source_id}/preview", json=recipe())
    assert restored_preview.data == preview.data
    assert client.post(f"/api/image-sources/{source_id}/export", json=recipe()).status_code == 201
    assert client.get(f"/api/image-outputs/{output_id}").status_code == 200
    assert client.get(f"/api/image-outputs/{output_id}/download").status_code == 200
    metadata = client.get(f"/api/image-outputs/{output_id}/metadata").json
    assert metadata["recipe"] == recipe()["recipe"]
    assert metadata["seed"] == 123


def test_library_metadata_sorting_deletion_and_cascade(client) -> None:
    first = upload_source(client, filename="first.png").json
    second = upload_source(client, filename="second.png").json
    exported = client.post(f"/api/image-sources/{first['sourceId']}/export", json=recipe()).json

    sources = client.get("/api/image-sources").json["sources"]
    assert [item["sourceId"] for item in sources] == [
        second["sourceId"],
        first["sourceId"],
    ]
    assert sources[1]["outputCount"] == 1
    assert client.get(f"/api/image-sources/{first['sourceId']}").status_code == 200
    outputs = client.get("/api/image-outputs").json["outputs"]
    assert outputs[0]["outputId"] == exported["outputId"]
    assert "storedName" not in str(outputs)

    conflict = client.delete(f"/api/image-sources/{first['sourceId']}")
    assert conflict.status_code == 409
    malformed = client.delete(f"/api/image-sources/{first['sourceId']}?cascade=sometimes")
    assert malformed.status_code == 400
    deleted = client.delete(f"/api/image-sources/{first['sourceId']}?cascade=true")
    assert deleted.json["deletedOutputs"] == 1
    assert client.get(f"/api/image-outputs/{exported['outputId']}").status_code == 404
    assert client.delete(f"/api/image-sources/{second['sourceId']}").status_code == 200


def test_output_remains_available_when_missing_source_is_reconciled(app) -> None:
    client = app.test_client()
    source_id = upload_source(client).json["sourceId"]
    output_id = client.post(f"/api/image-sources/{source_id}/export", json=recipe()).json[
        "outputId"
    ]
    manifest = Path(app.config["MANIFEST_PATH"])
    payload = __import__("json").loads(manifest.read_text(encoding="utf-8"))
    stored_name = payload["sources"][source_id]["storedName"]
    (Path(app.config["DATA_ROOT"]) / Path(*stored_name.split("/"))).unlink()

    restarted = create_app(
        {
            "TESTING": True,
            "DATA_ROOT": app.config["DATA_ROOT"],
            "MANIFEST_PATH": app.config["MANIFEST_PATH"],
            "TEMPORARY_FOLDER": app.config["TEMPORARY_FOLDER"],
            "UPLOAD_FOLDER": app.config["UPLOAD_FOLDER"],
            "OUTPUT_FOLDER": app.config["OUTPUT_FOLDER"],
            "PREVIEW_FOLDER": app.config["PREVIEW_FOLDER"],
        }
    )
    restarted_client = restarted.test_client()
    assert restarted_client.get(f"/api/image-sources/{source_id}").status_code == 404
    assert restarted_client.get(f"/api/image-outputs/{output_id}").status_code == 200
    metadata = restarted_client.get(f"/api/image-outputs/{output_id}/metadata").json
    assert metadata["sourceAvailable"] is False


@pytest.mark.parametrize(
    "path",
    [
        "/api/image-sources?surprise=true",
        "/api/image-outputs?surprise=true",
    ],
)
def test_library_lists_reject_unknown_query_parameters(client, path: str) -> None:
    assert client.get(path).status_code == 400


def test_output_delete_and_metadata_validation(client) -> None:
    source_id = upload_source(client).json["sourceId"]
    output_id = client.post(f"/api/image-sources/{source_id}/export", json=recipe()).json[
        "outputId"
    ]
    assert client.get(f"/api/image-outputs/{output_id}/metadata?unknown=true").status_code == 400
    assert client.delete(f"/api/image-outputs/{output_id}?unknown=true").status_code == 400
    deleted = client.delete(f"/api/image-outputs/{output_id}")
    assert deleted.json == {"status": "deleted", "outputId": output_id}
    assert client.delete(f"/api/image-outputs/{output_id}").status_code == 404


def test_export_rejects_non_object_json(client) -> None:
    source_id = upload_source(client).json["sourceId"]
    assert (
        client.post(
            f"/api/image-sources/{source_id}/export",
            json=[],
        ).status_code
        == 400
    )

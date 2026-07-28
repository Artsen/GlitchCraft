from __future__ import annotations

import json
import os
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

import glitchcraft.application as application_module
from glitchcraft.application import create_app
from glitchcraft.service_contract import CAPABILITY_SLUGS
from glitchcraft.version import APP_ID, APP_VERSION


def test_static_manifest_runtime_version_and_endpoint_consistency(client) -> None:
    manifest_response = client.get("/app-manifest.json")
    manifest = manifest_response.json
    metadata = client.get("/metadata").json

    assert manifest_response.status_code == 200
    assert manifest["id"] == metadata["id"] == APP_ID
    assert manifest["version"] == metadata["version"] == APP_VERSION
    assert tuple(manifest["capabilities"]) == CAPABILITY_SLUGS
    assert manifest["defaults"] == {
        "webAddress": "http://127.0.0.1:5000",
        "apiAddress": "http://127.0.0.1:5000",
    }
    for endpoint in manifest["endpoints"].values():
        assert client.get(endpoint).status_code in {200, 503}
    assert client.get(manifest["icon"]).status_code == 200


def test_application_derives_managed_paths_from_configured_or_default_root(
    tmp_path: Path, monkeypatch
) -> None:
    configured = create_app(
        {
            "TESTING": True,
            "DATA_ROOT": str(tmp_path / "configured"),
            "UPLOAD_FOLDER": str(tmp_path / "uploads"),
            "OUTPUT_FOLDER": str(tmp_path / "outputs"),
            "PREVIEW_FOLDER": str(tmp_path / "previews"),
        }
    )
    assert configured.config["MANIFEST_PATH"] == str(tmp_path / "configured" / "manifest.json")
    assert configured.config["TEMPORARY_FOLDER"] == str(tmp_path / "configured" / "temporary")

    fake_module = tmp_path / "package" / "application.py"
    monkeypatch.setattr(application_module, "__file__", str(fake_module))
    default = create_app()
    assert Path(default.config["DATA_ROOT"]) == tmp_path / "data"


def test_metadata_is_request_derived_redacted_and_truthful(client, app) -> None:
    response = client.get("/metadata", base_url="http://127.0.0.1:5000")
    payload = response.json
    serialized = json.dumps(payload)
    assert payload["runtime"] == {
        "webAddress": "http://127.0.0.1:5000",
        "apiAddress": "http://127.0.0.1:5000",
        "localOnly": True,
    }
    assert payload["storageSchemaVersion"] == 2
    assert payload["recipeSchemaVersion"] == 2
    assert payload["supportedRecipeSchemaVersions"] == [1, 2]
    assert payload["videoJobSchemaVersion"] == 2
    assert payload["videoJobs"]["pollingModel"] == "client-polling"
    assert payload["videoJobs"]["runtimeUpdateFrequencyHz"] == 4
    assert "applying_effects" in payload["videoJobs"]["telemetryPhases"]
    assert set(payload["effectTypes"])
    assert str(app.config["DATA_ROOT"]) not in serialized
    assert "example.png" not in serialized
    assert client.get("/metadata?unknown=true").status_code == 400


def test_health_is_lightweight_even_when_storage_is_unavailable(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    manifest = data / "manifest.json"
    backup = data / "manifest.json.bak"
    manifest.write_text("{bad", encoding="utf-8")
    backup.write_text("{bad-too", encoding="utf-8")
    app = create_app(
        {
            "TESTING": True,
            "DATA_ROOT": str(data),
            "MANIFEST_PATH": str(manifest),
            "TEMPORARY_FOLDER": str(data / "temporary"),
            "UPLOAD_FOLDER": str(tmp_path / "uploads"),
            "OUTPUT_FOLDER": str(tmp_path / "outputs"),
            "PREVIEW_FOLDER": str(tmp_path / "previews"),
        }
    )
    client = app.test_client()
    assert client.get("/health").json == {
        "status": "ok",
        "service": APP_ID,
        "version": APP_VERSION,
    }
    assert client.get("/ready").status_code == 503
    assert client.get("/ready").json["state"] == "not_ready"
    upload = client.post("/api/image-sources", data={})
    assert upload.status_code == 400
    cleanup = client.post("/api/storage/cleanup", json={})
    assert cleanup.status_code == 503
    assert manifest.read_text(encoding="utf-8") == "{bad"
    assert backup.read_text(encoding="utf-8") == "{bad-too"


def test_readiness_degrades_without_ffmpeg(client, monkeypatch) -> None:
    monkeypatch.setattr(
        "glitchcraft.service_contract.shutil.which",
        lambda executable: None if executable == "ffmpeg" else "available",
    )
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json["state"] == "degraded"
    assert response.json["checks"]["videoProcessing"]["state"] == "unavailable"


def test_readiness_is_not_ready_when_temporary_storage_is_not_writable(
    client, app, monkeypatch
) -> None:
    repository = app.extensions["image_repository"]
    monkeypatch.setattr(repository, "is_writable", lambda: False)
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json["state"] == "not_ready"


def test_capabilities_are_structured_and_do_not_overclaim(client) -> None:
    response = client.get("/api/capabilities")
    payload = response.json
    telemetry = next(
        item for item in payload["capabilities"] if item["slug"] == "video-render-telemetry"
    )
    assert telemetry["slug"] == "video-render-telemetry"
    assert telemetry["exists"] is True
    assert telemetry["optional"] is True
    assert isinstance(telemetry["available"], bool)
    slugs = {item["slug"] for item in payload["capabilities"]}
    assert set(CAPABILITY_SLUGS).issubset(slugs)
    assert "persistent-video-library" in json.dumps(payload)
    assert "video-job-cancellation" in slugs
    assert "bounded-video-jobs" in slugs
    assert "audio-preservation" not in json.dumps(payload)
    assert payload["outputFormats"] == [{"format": "PNG", "mimeType": "image/png"}]


def test_storage_status_cleanup_and_public_json_are_redacted(client, app) -> None:
    temporary = Path(app.config["TEMPORARY_FOLDER"]) / "old.tmp"
    temporary.write_bytes(b"temporary")
    os.utime(temporary, (1, 1))
    orphan_folder = Path(app.config["DATA_ROOT"]) / "outputs" / "images"
    orphan = orphan_folder / "orphan.png"
    orphan.write_bytes(b"orphan")
    os.utime(orphan, (1, 1))

    status = client.get("/api/storage")
    assert status.status_code == 200
    assert status.json["orphanFileCount"] == 1
    assert status.json["temporaryBytes"] == len(b"temporary")
    serialized = status.text
    assert str(app.config["DATA_ROOT"]) not in serialized
    assert "orphan.png" not in serialized

    safe_default = client.post("/api/storage/cleanup", json={})
    assert safe_default.json["dryRun"] is True
    assert temporary.exists() and orphan.exists()
    too_young = client.post(
        "/api/storage/cleanup",
        json={
            "dryRun": False,
            "removeOrphans": True,
            "orphanMinimumAgeHours": 1,
        },
    )
    assert too_young.status_code == 400
    cleanup = client.post(
        "/api/storage/cleanup",
        json={
            "dryRun": False,
            "removeTemporary": True,
            "removeOrphans": True,
            "orphanMinimumAgeHours": 24,
        },
    )
    assert cleanup.status_code == 200
    assert cleanup.json["temporaryFiles"] == 1
    assert cleanup.json["orphanFiles"] == 1
    assert not temporary.exists() and not orphan.exists()


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"unknown": True},
        {"orphanMinimumAgeHours": 0},
        {"orphanMinimumAgeHours": 100000},
    ],
)
def test_cleanup_rejects_invalid_contracts(client, payload) -> None:
    assert client.post("/api/storage/cleanup", json=payload).status_code == 400


def test_unavailable_storage_disables_asset_apis(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text("{bad", encoding="utf-8")
    (data / "manifest.json.bak").write_text("{bad", encoding="utf-8")
    app = create_app(
        {
            "TESTING": True,
            "DATA_ROOT": str(data),
            "MANIFEST_PATH": str(data / "manifest.json"),
            "TEMPORARY_FOLDER": str(data / "temporary"),
            "UPLOAD_FOLDER": str(tmp_path / "uploads"),
            "OUTPUT_FOLDER": str(tmp_path / "outputs"),
            "PREVIEW_FOLDER": str(tmp_path / "previews"),
        }
    )
    client = app.test_client()
    image = BytesIO()
    Image.new("RGB", (2, 2), (20, 30, 40)).save(image, "PNG")
    image.seek(0)

    upload = client.post(
        "/api/image-sources",
        data={"image": (image, "example.png")},
        content_type="multipart/form-data",
    )
    assert upload.status_code == 503
    assert client.get("/api/image-sources").status_code == 503
    assert client.get("/api/image-outputs").status_code == 503
    assert client.get("/api/image-sources/unknown").status_code == 503
    assert client.get("/api/image-outputs/unknown/metadata").status_code == 503

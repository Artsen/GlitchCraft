from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from glitchcraft.storage.contracts import (
    ImageOutputRecord,
    ImageSourceRecord,
    ManifestDocument,
)
from glitchcraft.storage.errors import ManifestReadError, ManifestWriteError
from glitchcraft.storage.manifest import AtomicManifestWriter, load_manifest
from glitchcraft.storage.repository import ImageAssetRepository


def valid_source() -> dict:
    return {
        "id": "abcdefghijklmnop",
        "kind": "image",
        "originalName": "example.png",
        "storedName": "sources/images/abcdefghijklmnop.png",
        "format": "PNG",
        "mimeType": "image/png",
        "width": 2,
        "height": 3,
        "seed": 7,
        "createdAt": "2026-07-26T03:00:00Z",
    }


def valid_output() -> dict:
    return {
        "id": "qrstuvwxyzABCDEF",
        "kind": "image",
        "sourceId": "abcdefghijklmnop",
        "fileName": "example-glitchcraft.png",
        "storedName": "outputs/images/qrstuvwxyzABCDEF.png",
        "mimeType": "image/png",
        "width": 2,
        "height": 3,
        "recipe": {"schemaVersion": 1, "seed": 7, "effects": []},
        "createdAt": "2026-07-26T03:01:00Z",
    }


def test_manifest_models_accept_valid_document_and_reject_unknown_fields() -> None:
    document = ManifestDocument.model_validate(
        {
            "schemaVersion": 1,
            "sources": {"abcdefghijklmnop": valid_source()},
            "outputs": {"qrstuvwxyzABCDEF": valid_output()},
        }
    )
    assert document.outputs["qrstuvwxyzABCDEF"].recipe.seed == 7

    payload = valid_source() | {"futureField": True}
    with pytest.raises(ValidationError):
        ImageSourceRecord.model_validate(payload)


@pytest.mark.parametrize(
    ("model", "field", "value"),
    [
        (ImageSourceRecord, "storedName", "C:/private/source.png"),
        (ImageSourceRecord, "storedName", "sources/images/../private.png"),
        (ImageSourceRecord, "storedName", "outputs/images/source.png"),
        (ImageOutputRecord, "storedName", "/outputs/images/result.png"),
        (ImageOutputRecord, "storedName", "outputs\\images\\result.png"),
    ],
)
def test_managed_paths_reject_absolute_traversal_and_wrong_boundaries(
    model, field: str, value: str
) -> None:
    payload = valid_source() if model is ImageSourceRecord else valid_output()
    payload[field] = value
    with pytest.raises(ValidationError):
        model.model_validate(payload)


def test_manifest_rejects_schema_keys_and_embedded_recipe_errors() -> None:
    with pytest.raises(ValidationError):
        ManifestDocument.model_validate({"schemaVersion": 2})
    with pytest.raises(ValidationError):
        ManifestDocument.model_validate(
            {"schemaVersion": 1, "sources": {"different": valid_source()}}
        )
    output = valid_output()
    output["recipe"] = {"schemaVersion": 1, "seed": -1, "effects": []}
    with pytest.raises(ValidationError):
        ImageOutputRecord.model_validate(output)


def test_manifest_rejects_naive_dates_and_non_normal_paths() -> None:
    source = valid_source()
    source["createdAt"] = "2026-07-26T03:00:00"
    with pytest.raises(ValidationError):
        ImageSourceRecord.model_validate(source)
    source = valid_source()
    source["storedName"] = "sources/images"
    with pytest.raises(ValidationError):
        ImageSourceRecord.model_validate(source)
    output = valid_output()
    output["createdAt"] = "2026-07-26T03:00:00"
    with pytest.raises(ValidationError):
        ImageOutputRecord.model_validate(output)
    output = valid_output()
    output["storedName"] = "outputs/images"
    with pytest.raises(ValidationError):
        ImageOutputRecord.model_validate(output)
    source = valid_source()
    source["storedName"] = "sources//images/example.png"
    with pytest.raises(ValidationError):
        ImageSourceRecord.model_validate(source)
    with pytest.raises(ValidationError):
        ManifestDocument.model_validate(
            {"schemaVersion": 1, "outputs": {"different": valid_output()}}
        )


def test_asset_metadata_requires_utc_and_consistent_formats() -> None:
    source = valid_source()
    source["createdAt"] = "2026-07-26T08:00:00+05:00"
    with pytest.raises(ValidationError):
        ImageSourceRecord.model_validate(source)
    source = valid_source()
    source["mimeType"] = "image/jpeg"
    with pytest.raises(ValidationError):
        ImageSourceRecord.model_validate(source)
    source = valid_source()
    source["storedName"] = "sources/images/abcdefghijklmnop.jpg"
    with pytest.raises(ValidationError):
        ImageSourceRecord.model_validate(source)
    output = valid_output()
    output["storedName"] = "outputs/images/qrstuvwxyzABCDEF.jpg"
    with pytest.raises(ValidationError):
        ImageOutputRecord.model_validate(output)


def test_atomic_writer_creates_stable_primary_and_backup(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    writer = AtomicManifestWriter(path, tmp_path / "manifest.json.bak")
    empty = ManifestDocument(schema_version=1)
    writer.write(empty)
    first = path.read_bytes()
    assert load_manifest(path) == empty
    assert (tmp_path / "manifest.json.bak").read_bytes() == first

    changed = ManifestDocument.model_validate(
        {
            "schemaVersion": 1,
            "sources": {"abcdefghijklmnop": valid_source()},
        }
    )
    writer.write(changed)
    assert load_manifest(path) == changed
    assert (tmp_path / "manifest.json.bak").read_bytes() == first


def test_failed_atomic_replace_keeps_previous_manifest(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "manifest.json"
    writer = AtomicManifestWriter(path, tmp_path / "manifest.json.bak")
    empty = ManifestDocument(schema_version=1)
    writer.write(empty)
    previous = path.read_bytes()
    original_replace = writer._replace

    def fail_primary(source: Path, destination: Path) -> None:
        if destination == path:
            raise OSError("interrupted")
        original_replace(source, destination)

    monkeypatch.setattr(writer, "_replace", fail_primary)
    with pytest.raises(Exception, match="could not be saved"):
        writer.write(
            ManifestDocument.model_validate(
                {
                    "schemaVersion": 1,
                    "sources": {"abcdefghijklmnop": valid_source()},
                }
            )
        )
    assert path.read_bytes() == previous
    assert not list(tmp_path.glob(".manifest-*.tmp"))


def test_manifest_read_and_temporary_write_failures_are_typed(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(ManifestReadError):
        load_manifest(tmp_path)

    writer = AtomicManifestWriter(tmp_path / "manifest.json", tmp_path / "manifest.json.bak")
    monkeypatch.setattr(
        "glitchcraft.storage.manifest.os.fdopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("interrupted")),
    )
    with pytest.raises(ManifestWriteError):
        writer.write(ManifestDocument(schema_version=1))
    assert not list(tmp_path.glob(".manifest-*.tmp"))


def test_backup_recovery_and_both_invalid_are_non_destructive(tmp_path: Path) -> None:
    store = ImageAssetRepository(
        tmp_path / "data",
        tmp_path / "data" / "manifest.json",
        tmp_path / "data" / "temporary",
    )
    primary = store.manifest_path
    backup = store.backup_path
    valid_backup = backup.read_bytes()
    primary.write_text("{broken", encoding="utf-8")

    recovered = ImageAssetRepository(tmp_path / "data", primary, tmp_path / "data" / "temporary")
    assert recovered.available
    assert recovered.last_report.recovered_from_backup
    assert load_manifest(primary).schema_version == 1
    assert list(recovered.recovery_folder.glob("reconciliation-*.json"))

    primary.write_text("{still-broken", encoding="utf-8")
    backup.write_text("{also-broken", encoding="utf-8")
    primary_before = primary.read_bytes()
    backup_before = backup.read_bytes()
    unavailable = ImageAssetRepository(tmp_path / "data", primary, tmp_path / "data" / "temporary")
    assert not unavailable.available
    assert primary.read_bytes() == primary_before
    assert backup.read_bytes() == backup_before
    assert valid_backup != backup_before


def test_missing_primary_recovers_backup_and_invalid_primary_without_backup_fails(
    tmp_path: Path,
) -> None:
    store = ImageAssetRepository(
        tmp_path / "data",
        tmp_path / "data" / "manifest.json",
        tmp_path / "data" / "temporary",
    )
    store.manifest_path.unlink()
    recovered = ImageAssetRepository(
        tmp_path / "data",
        tmp_path / "data" / "manifest.json",
        tmp_path / "data" / "temporary",
    )
    assert recovered.available
    assert recovered.warning
    assert recovered.last_report.state == "recovered"

    other = tmp_path / "other"
    other.mkdir()
    primary = other / "manifest.json"
    primary.write_text("{invalid", encoding="utf-8")
    unavailable = ImageAssetRepository(other, primary, other / "temporary")
    assert not unavailable.available
    assert unavailable.warning == "Persistent storage is unavailable."


def test_reconciliation_removes_missing_records_but_reports_orphans(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    source_folder = data / "sources" / "images"
    output_folder = data / "outputs" / "images"
    source_folder.mkdir(parents=True)
    output_folder.mkdir(parents=True)
    (output_folder / "orphan.png").write_bytes(b"orphan")
    manifest = {
        "schemaVersion": 1,
        "sources": {"abcdefghijklmnop": valid_source()},
        "outputs": {"qrstuvwxyzABCDEF": valid_output()},
    }
    (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (data / "manifest.json.bak").write_text(json.dumps(manifest), encoding="utf-8")

    store = ImageAssetRepository(data, data / "manifest.json", data / "temporary")
    assert store.list_sources() == []
    assert store.list_outputs() == []
    assert store.last_report.missing_sources == 1
    assert store.last_report.missing_outputs == 1
    assert store.last_report.orphan_outputs == 1
    assert (output_folder / "orphan.png").exists()

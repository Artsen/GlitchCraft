from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from glitchcraft.contracts.effects import Recipe
from glitchcraft.storage.contracts import CleanupRequest
from glitchcraft.storage.errors import (
    AssetConflictError,
    AssetNotFoundError,
    ManagedPathError,
    ManifestWriteError,
)
from glitchcraft.storage.repository import ImageAssetRepository


def repository(tmp_path: Path) -> ImageAssetRepository:
    return ImageAssetRepository(
        tmp_path / "data",
        tmp_path / "data" / "manifest.json",
        tmp_path / "data" / "temporary",
        temporary_maximum_age=10,
    )


def create_source(store: ImageAssetRepository, name: str = "example.png"):
    staged = store.new_temporary_path(".png")
    staged.write_bytes(b"source")
    return store.create_source(
        staged_path=staged,
        extension="png",
        original_name=name,
        image_format="PNG",
        mime_type="image/png",
        width=8,
        height=6,
        seed=123,
    )


def create_output(store: ImageAssetRepository, source_id: str):
    staged = store.new_temporary_path(".png")
    staged.write_bytes(b"output")
    return store.create_output(
        staged_path=staged,
        source_id=source_id,
        file_name="example-glitchcraft.png",
        width=8,
        height=6,
        recipe=Recipe(seed=123),
    )


def test_records_persist_and_lists_are_caller_independent(tmp_path: Path) -> None:
    store = repository(tmp_path)
    older = create_source(store, "older.png")
    newer = create_source(store, "newer.png")
    output = create_output(store, older.id)

    restarted = repository(tmp_path)
    assert restarted.get_source(older.id) == older
    assert restarted.get_output(output.id) == output
    assert [record.id for record in restarted.list_sources()] == [newer.id, older.id]
    assert restarted.output_count(older.id) == 1
    assert restarted.source_available(older.id)


def test_managed_filenames_derive_only_from_opaque_ids(tmp_path: Path) -> None:
    store = repository(tmp_path)
    source = create_source(store, "private customer name.png")
    output = create_output(store, source.id)
    manifest = json.loads(store.manifest_path.read_text(encoding="utf-8"))

    assert manifest["sources"][source.id]["originalName"] == "private customer name.png"
    assert manifest["sources"][source.id]["storedName"] == f"sources/images/{source.id}.png"
    assert manifest["outputs"][output.id]["storedName"] == f"outputs/images/{output.id}.png"
    assert str(tmp_path) not in store.manifest_path.read_text(encoding="utf-8")


def test_leases_block_deletion_and_release_after_use(tmp_path: Path) -> None:
    store = repository(tmp_path)
    source = create_source(store)
    output = create_output(store, source.id)

    with store.lease_output(output.id), pytest.raises(AssetConflictError):
        store.delete_output(output.id)
    store.delete_output(output.id)
    with pytest.raises(AssetNotFoundError):
        store.get_output(output.id)


def test_source_delete_conflict_and_atomic_cascade(tmp_path: Path) -> None:
    store = repository(tmp_path)
    source = create_source(store)
    create_output(store, source.id)

    with pytest.raises(AssetConflictError):
        store.delete_source(source.id, cascade=False)
    assert store.delete_source(source.id, cascade=True) == 1
    assert store.list_sources() == []
    assert store.list_outputs() == []


def test_failed_manifest_mutation_preserves_state_and_installed_files(
    tmp_path: Path, monkeypatch
) -> None:
    store = repository(tmp_path)
    source = create_source(store)
    output = create_output(store, source.id)
    previous = store.manifest_path.read_bytes()

    def fail_replace(_source: Path, destination: Path) -> None:
        if destination == store.manifest_path:
            raise OSError("simulated interruption")
        os.replace(_source, destination)

    monkeypatch.setattr(store._writer, "_replace", fail_replace)
    with pytest.raises(ManifestWriteError):
        store.delete_output(output.id)
    assert store.manifest_path.read_bytes() == previous
    assert store.get_output(output.id).id == output.id


def test_concurrent_mutations_are_sequential_and_complete(tmp_path: Path) -> None:
    store = repository(tmp_path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(lambda index: create_source(store, f"{index}.png"), range(8)))

    assert len({record.id for record in records}) == 8
    assert len(repository(tmp_path).list_sources()) == 8


def test_cleanup_is_safe_by_default_and_requires_orphan_opt_in(tmp_path: Path, monkeypatch) -> None:
    store = repository(tmp_path)
    source = create_source(store)
    orphan = store.source_folder / "orphan.png"
    orphan.write_bytes(b"orphan")
    temporary = store.new_temporary_path(".tmp")
    temporary.write_bytes(b"temporary")
    old = 1
    os.utime(orphan, (old, old))
    os.utime(temporary, (old, old))

    dry = store.cleanup(
        CleanupRequest(
            dry_run=True,
            remove_temporary=True,
            remove_orphans=True,
            orphan_minimum_age_hours=1,
        )
    )
    assert dry.temporary_files == 1
    assert dry.orphan_files == 1
    assert orphan.exists() and temporary.exists()

    removed = store.cleanup(
        CleanupRequest(
            dry_run=False,
            remove_temporary=True,
            remove_orphans=True,
            orphan_minimum_age_hours=1,
        )
    )
    assert removed.temporary_bytes == len(b"temporary")
    assert not orphan.exists() and not temporary.exists()
    assert store.get_source(source.id).id == source.id


def test_unknown_assets_are_typed(tmp_path: Path) -> None:
    store = repository(tmp_path)
    with pytest.raises(AssetNotFoundError):
        store.get_source("missing")
    with pytest.raises(AssetNotFoundError):
        store.delete_output("missing")
    with pytest.raises(AssetNotFoundError):
        store.delete_source("missing", cascade=False)
    staged = store.new_temporary_path(".png")
    staged.write_bytes(b"output")
    with pytest.raises(AssetNotFoundError):
        store.create_output(
            staged_path=staged,
            source_id="abcdefghijklmnop",
            file_name="missing.png",
            width=1,
            height=1,
            recipe=Recipe(seed=1),
        )


def test_repository_rejects_locations_outside_data_root(tmp_path: Path) -> None:
    with pytest.raises(ManagedPathError):
        ImageAssetRepository(
            tmp_path / "data",
            tmp_path / "outside.json",
            tmp_path / "data" / "temporary",
        )
    with pytest.raises(ManagedPathError):
        ImageAssetRepository(
            tmp_path / "data",
            tmp_path / "data" / "manifest.json",
            tmp_path / "outside-temporary",
        )


def test_creation_failures_remove_installed_files(tmp_path: Path, monkeypatch) -> None:
    store = repository(tmp_path)
    source = create_source(store)
    staged_source = store.new_temporary_path(".png")
    staged_source.write_bytes(b"new source")
    monkeypatch.setattr(
        store._writer,
        "write",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ManifestWriteError("failed")),
    )
    with pytest.raises(ManifestWriteError):
        store.create_source(
            staged_path=staged_source,
            extension="png",
            original_name="failed.png",
            image_format="PNG",
            mime_type="image/png",
            width=1,
            height=1,
            seed=1,
        )
    assert len(list(store.source_folder.iterdir())) == 1

    staged_output = store.new_temporary_path(".png")
    staged_output.write_bytes(b"new output")
    with pytest.raises(ManifestWriteError):
        store.create_output(
            staged_path=staged_output,
            source_id=source.id,
            file_name="failed.png",
            width=1,
            height=1,
            recipe=Recipe(seed=1),
        )
    assert list(store.output_folder.iterdir()) == []


def test_conflicting_generated_paths_are_rejected(tmp_path: Path, monkeypatch) -> None:
    store = repository(tmp_path)
    source = create_source(store)
    monkeypatch.setattr(store, "_new_id", lambda: source.id)
    staged = store.new_temporary_path(".png")
    staged.write_bytes(b"duplicate")
    with pytest.raises(AssetConflictError):
        store.create_source(
            staged_path=staged,
            extension="png",
            original_name="duplicate.png",
            image_format="PNG",
            mime_type="image/png",
            width=1,
            height=1,
            seed=1,
        )


def test_status_and_writable_failures_are_redacted(tmp_path: Path, monkeypatch) -> None:
    store = repository(tmp_path)
    monkeypatch.setattr(
        "glitchcraft.storage.repository.shutil.disk_usage",
        lambda _path: (_ for _ in ()).throw(OSError("private drive")),
    )
    assert store.status()["freeBytes"] is None
    monkeypatch.setattr(
        "glitchcraft.storage.repository.tempfile.mkstemp",
        lambda **_kwargs: (_ for _ in ()).throw(OSError("private directory")),
    )
    assert not store.is_writable()


def test_cleanup_can_skip_each_category_and_normalizes_suffix(tmp_path: Path) -> None:
    store = repository(tmp_path)
    assert store.new_temporary_path("unsafe").suffix == ".tmp"
    subdirectory = store.temporary_folder / "nested"
    subdirectory.mkdir()
    result = store.cleanup(
        CleanupRequest(
            dry_run=True,
            remove_temporary=False,
            remove_orphans=False,
        )
    )
    assert result.temporary_files == 0
    assert result.orphan_files == 0


def test_status_counts_both_asset_types_and_ignores_missing_files(tmp_path: Path) -> None:
    store = repository(tmp_path)
    source = create_source(store)
    output = create_output(store, source.id)
    status = store.status()
    assert status["sourceBytes"] == len(b"source")
    assert status["outputBytes"] == len(b"output")

    source_path = store.data_root / Path(*source.stored_name.split("/"))
    output_path = store.data_root / Path(*output.stored_name.split("/"))
    source_path.unlink()
    output_path.unlink()
    missing = store.status()
    assert missing["sourceBytes"] == 0
    assert missing["outputBytes"] == 0


def test_resolver_rejects_wrong_prefix_and_escape(tmp_path: Path) -> None:
    store = repository(tmp_path)
    with pytest.raises(ManagedPathError):
        store._resolve("outputs/images/file.png", "sources/images")
    with pytest.raises(ManagedPathError):
        store._resolve("sources/images/../../../../outside.png", "sources/images")

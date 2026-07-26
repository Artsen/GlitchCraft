"""Thread-safe, single-process repository for persistent image assets."""

from __future__ import annotations

import json
import logging
import os
import secrets
import shutil
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock

from pydantic import ValidationError

from glitchcraft.contracts.effects import Recipe
from glitchcraft.storage.contracts import (
    CleanupRequest,
    CleanupResult,
    ImageOutputRecord,
    ImageSourceRecord,
    ManifestDocument,
    ReconciliationReport,
)
from glitchcraft.storage.errors import (
    AssetConflictError,
    AssetNotFoundError,
    ManagedPathError,
    ManifestReadError,
    ManifestValidationError,
    ManifestWriteError,
    StorageUnavailableError,
)
from glitchcraft.storage.manifest import AtomicManifestWriter, load_manifest
from glitchcraft.version import MANIFEST_SCHEMA_VERSION

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(UTC)


class ImageAssetRepository:
    """Own managed paths, persistence, leases, reconciliation, and cleanup.

    Writes are safe between threads in one application process. Multiple writer
    processes sharing a data root are intentionally unsupported.
    """

    def __init__(
        self,
        data_root: Path,
        manifest_path: Path,
        temporary_folder: Path,
        *,
        temporary_maximum_age: float = 86400,
    ) -> None:
        self.data_root = data_root.resolve()
        self.manifest_path = manifest_path.resolve()
        self.backup_path = self.manifest_path.with_name(f"{self.manifest_path.name}.bak")
        self.temporary_folder = temporary_folder.resolve()
        for managed_path in (self.manifest_path, self.temporary_folder):
            try:
                managed_path.relative_to(self.data_root)
            except ValueError as exc:
                raise ManagedPathError(
                    "Managed storage locations must remain inside the data root."
                ) from exc
        self.source_folder = self.data_root / "sources" / "images"
        self.output_folder = self.data_root / "outputs" / "images"
        self.recovery_folder = self.data_root / "recovery"
        self.temporary_maximum_age = temporary_maximum_age
        self._lock = RLock()
        self._leases: dict[tuple[str, str], int] = {}
        self._manifest = ManifestDocument(
            schema_version=MANIFEST_SCHEMA_VERSION, sources={}, outputs={}
        )
        self._available = True
        self._warning: str | None = None
        self._writer = AtomicManifestWriter(self.manifest_path, self.backup_path)
        self._last_report = ReconciliationReport(
            state="clean",
            occurred_at=_utc_now(),
        )
        self._initialize()

    @property
    def available(self) -> bool:
        with self._lock:
            return self._available

    @property
    def warning(self) -> str | None:
        with self._lock:
            return self._warning

    @property
    def last_report(self) -> ReconciliationReport:
        with self._lock:
            return self._last_report.model_copy(deep=True)

    def _initialize(self) -> None:
        for folder in (
            self.data_root,
            self.source_folder,
            self.output_folder,
            self.temporary_folder,
            self.recovery_folder,
        ):
            folder.mkdir(parents=True, exist_ok=True)

        recovered = False
        if self.manifest_path.exists():
            try:
                manifest = load_manifest(self.manifest_path)
            except (ManifestReadError, ManifestValidationError) as primary_error:
                manifest = self._recover_backup(primary_error)
                recovered = True
        elif self.backup_path.exists():
            try:
                manifest = load_manifest(self.backup_path)
                self._writer.write(manifest, preserve_backup=True)
                recovered = True
                self._warning = "The primary manifest was restored from backup."
            except (ManifestReadError, ManifestValidationError, ManifestWriteError) as exc:
                self._mark_unavailable(exc)
                return
        else:
            manifest = ManifestDocument(
                schema_version=MANIFEST_SCHEMA_VERSION, sources={}, outputs={}
            )
            try:
                self._writer.write(manifest)
            except ManifestWriteError as exc:
                self._mark_unavailable(exc)
                return

        self._manifest = manifest
        self._reconcile(recovered=recovered)

    def _recover_backup(self, primary_error: Exception) -> ManifestDocument:
        if not self.backup_path.exists():
            self._mark_unavailable(primary_error)
            return self._manifest
        try:
            manifest = load_manifest(self.backup_path)
            self._writer.write(manifest, preserve_backup=True)
            self._warning = "The primary manifest was restored from backup."
            return manifest
        except (ManifestReadError, ManifestValidationError, ManifestWriteError) as exc:
            self._mark_unavailable(exc)
            return self._manifest

    def _mark_unavailable(self, exc: Exception) -> None:
        logger.error("Persistent storage is unavailable: %s", exc)
        self._available = False
        self._warning = "Persistent storage is unavailable."
        self._last_report = ReconciliationReport(
            state="unavailable",
            occurred_at=_utc_now(),
        )

    def _require_available(self) -> None:
        if not self._available:
            raise StorageUnavailableError("Persistent image storage is unavailable.")

    def _reconcile(self, *, recovered: bool) -> None:
        if not self._available:
            return
        sources = dict(self._manifest.sources)
        outputs = dict(self._manifest.outputs)
        missing_sources = [
            asset_id
            for asset_id, record in sources.items()
            if not self._resolve(record.stored_name, "sources/images").is_file()
        ]
        missing_outputs = [
            asset_id
            for asset_id, record in outputs.items()
            if not self._resolve(record.stored_name, "outputs/images").is_file()
        ]
        for asset_id in missing_sources:
            sources.pop(asset_id)
        for asset_id in missing_outputs:
            outputs.pop(asset_id)

        changed = bool(missing_sources or missing_outputs)
        if changed:
            next_manifest = ManifestDocument(
                schema_version=MANIFEST_SCHEMA_VERSION,
                sources=sources,
                outputs=outputs,
            )
            try:
                self._writer.write(next_manifest)
                self._manifest = next_manifest
            except ManifestWriteError as exc:
                self._mark_unavailable(exc)
                return

        orphan_sources, orphan_outputs = self._orphan_paths()
        state = "recovered" if recovered else ("changed" if changed else "clean")
        self._last_report = ReconciliationReport(
            state=state,
            recovered_from_backup=recovered,
            missing_sources=len(missing_sources),
            missing_outputs=len(missing_outputs),
            orphan_sources=len(orphan_sources),
            orphan_outputs=len(orphan_outputs),
            manifest_changed=changed,
            occurred_at=_utc_now(),
        )
        if recovered or changed:
            self._write_recovery_report(self._last_report)

    def _write_recovery_report(self, report: ReconciliationReport) -> None:
        name = f"reconciliation-{_utc_now().strftime('%Y%m%dT%H%M%S%fZ')}.json"
        path = self.recovery_folder / name
        try:
            path.write_text(
                json.dumps(report.model_dump(mode="json", by_alias=True), indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError:
            logger.exception("Could not write a local storage recovery report")

    def new_temporary_path(self, suffix: str) -> Path:
        with self._lock:
            self._require_available()
            safe_suffix = suffix if suffix.startswith(".") and suffix[1:].isalnum() else ".tmp"
            descriptor, name = tempfile.mkstemp(
                prefix="asset-", suffix=safe_suffix, dir=self.temporary_folder
            )
            os.close(descriptor)
            return Path(name)

    def create_source(
        self,
        *,
        staged_path: Path,
        extension: str,
        original_name: str,
        image_format: str,
        mime_type: str,
        width: int,
        height: int,
        seed: int,
    ) -> ImageSourceRecord:
        with self._lock:
            self._require_available()
            asset_id = self._new_id()
            stored_name = f"sources/images/{asset_id}.{extension.lower()}"
            final_path = self._resolve(stored_name, "sources/images")
            record = ImageSourceRecord(
                id=asset_id,
                original_name=original_name,
                stored_name=stored_name,
                format=image_format,
                mime_type=mime_type,
                width=width,
                height=height,
                seed=seed,
                created_at=_utc_now(),
            )
            if final_path.exists():
                raise AssetConflictError("A managed source already exists.")
            try:
                os.replace(staged_path, final_path)
                next_manifest = self._manifest.model_copy(
                    update={"sources": {**self._manifest.sources, asset_id: record}}
                )
                next_manifest = ManifestDocument.model_validate(next_manifest.model_dump())
                self._writer.write(next_manifest)
            except (OSError, ValidationError, ManifestWriteError) as exc:
                final_path.unlink(missing_ok=True)
                if isinstance(exc, ManifestWriteError):
                    raise
                raise ManifestWriteError("The image source could not be saved.") from exc
            self._manifest = next_manifest
            self._leases[("source", asset_id)] = 0
            return record.model_copy(deep=True)

    def create_output(
        self,
        *,
        staged_path: Path,
        source_id: str,
        file_name: str,
        width: int,
        height: int,
        recipe: Recipe,
    ) -> ImageOutputRecord:
        with self._lock:
            self._require_available()
            if source_id not in self._manifest.sources:
                raise AssetNotFoundError("Unknown image source.")
            asset_id = self._new_id()
            stored_name = f"outputs/images/{asset_id}.png"
            final_path = self._resolve(stored_name, "outputs/images")
            record = ImageOutputRecord(
                id=asset_id,
                source_id=source_id,
                file_name=file_name,
                stored_name=stored_name,
                width=width,
                height=height,
                recipe=recipe,
                created_at=_utc_now(),
            )
            if final_path.exists():
                raise AssetConflictError("A managed output already exists.")
            try:
                os.replace(staged_path, final_path)
                next_manifest = self._manifest.model_copy(
                    update={"outputs": {**self._manifest.outputs, asset_id: record}}
                )
                next_manifest = ManifestDocument.model_validate(next_manifest.model_dump())
                self._writer.write(next_manifest)
            except (OSError, ValidationError, ManifestWriteError) as exc:
                final_path.unlink(missing_ok=True)
                if isinstance(exc, ManifestWriteError):
                    raise
                raise ManifestWriteError("The image output could not be saved.") from exc
            self._manifest = next_manifest
            self._leases[("output", asset_id)] = 0
            return record.model_copy(deep=True)

    def get_source(self, asset_id: str) -> ImageSourceRecord:
        with self._lock:
            self._require_available()
            record = self._manifest.sources.get(asset_id)
            if record is None or not self._resolve(record.stored_name, "sources/images").is_file():
                raise AssetNotFoundError("Unknown image source.")
            return record.model_copy(deep=True)

    def get_output(self, asset_id: str) -> ImageOutputRecord:
        with self._lock:
            self._require_available()
            record = self._manifest.outputs.get(asset_id)
            if record is None or not self._resolve(record.stored_name, "outputs/images").is_file():
                raise AssetNotFoundError("Unknown image output.")
            return record.model_copy(deep=True)

    def list_sources(self) -> list[ImageSourceRecord]:
        with self._lock:
            self._require_available()
            return sorted(
                (record.model_copy(deep=True) for record in self._manifest.sources.values()),
                key=lambda record: record.created_at,
                reverse=True,
            )

    def list_outputs(self) -> list[ImageOutputRecord]:
        with self._lock:
            self._require_available()
            return sorted(
                (record.model_copy(deep=True) for record in self._manifest.outputs.values()),
                key=lambda record: record.created_at,
                reverse=True,
            )

    def output_count(self, source_id: str) -> int:
        with self._lock:
            return sum(record.source_id == source_id for record in self._manifest.outputs.values())

    def source_available(self, source_id: str) -> bool:
        with self._lock:
            record = self._manifest.sources.get(source_id)
            return (
                record is not None and self._resolve(record.stored_name, "sources/images").is_file()
            )

    @contextmanager
    def lease_source(self, asset_id: str) -> Iterator[tuple[ImageSourceRecord, Path]]:
        with self._lease("source", asset_id) as value:
            record, path = value
            yield record, path  # type: ignore[misc]

    @contextmanager
    def lease_output(self, asset_id: str) -> Iterator[tuple[ImageOutputRecord, Path]]:
        with self._lease("output", asset_id) as value:
            record, path = value
            yield record, path  # type: ignore[misc]

    @contextmanager
    def _lease(
        self, kind: str, asset_id: str
    ) -> Iterator[tuple[ImageSourceRecord | ImageOutputRecord, Path]]:
        with self._lock:
            record = self.get_source(asset_id) if kind == "source" else self.get_output(asset_id)
            key = (kind, asset_id)
            self._leases[key] = self._leases.get(key, 0) + 1
            path = self._resolve(record.stored_name, f"{kind}s/images")
        try:
            yield record, path
        finally:
            with self._lock:
                self._leases[key] = max(0, self._leases.get(key, 1) - 1)

    def delete_output(self, asset_id: str) -> None:
        with self._lock:
            self._require_available()
            record = self._manifest.outputs.get(asset_id)
            if record is None:
                raise AssetNotFoundError("Unknown image output.")
            self._ensure_not_leased("output", asset_id)
            self._delete_records([], [record])

    def delete_source(self, asset_id: str, *, cascade: bool) -> int:
        with self._lock:
            self._require_available()
            source = self._manifest.sources.get(asset_id)
            if source is None:
                raise AssetNotFoundError("Unknown image source.")
            outputs = [
                record for record in self._manifest.outputs.values() if record.source_id == asset_id
            ]
            if outputs and not cascade:
                raise AssetConflictError("The image source still has exported outputs.")
            self._ensure_not_leased("source", asset_id)
            for output in outputs:
                self._ensure_not_leased("output", output.id)
            self._delete_records([source], outputs)
            return len(outputs)

    def _delete_records(
        self,
        sources: list[ImageSourceRecord],
        outputs: list[ImageOutputRecord],
    ) -> None:
        moved: list[tuple[Path, Path]] = []
        try:
            for kind, records in (("sources/images", sources), ("outputs/images", outputs)):
                for record in records:
                    original = self._resolve(record.stored_name, kind)
                    if original.exists():
                        quarantine = self.temporary_folder / f"delete-{secrets.token_hex(16)}"
                        os.replace(original, quarantine)
                        moved.append((original, quarantine))
            next_sources = dict(self._manifest.sources)
            next_outputs = dict(self._manifest.outputs)
            for record in sources:
                next_sources.pop(record.id, None)
            for record in outputs:
                next_outputs.pop(record.id, None)
            next_manifest = ManifestDocument(
                schema_version=MANIFEST_SCHEMA_VERSION,
                sources=next_sources,
                outputs=next_outputs,
            )
            self._writer.write(next_manifest)
        except (OSError, ManifestWriteError) as exc:
            for original, quarantine in reversed(moved):
                if quarantine.exists():
                    os.replace(quarantine, original)
            if isinstance(exc, ManifestWriteError):
                raise
            raise ManifestWriteError("The asset deletion could not be saved.") from exc
        self._manifest = next_manifest
        for _, quarantine in moved:
            try:
                quarantine.unlink(missing_ok=True)
            except OSError:
                logger.exception("Could not remove a committed deletion quarantine file")

    def _ensure_not_leased(self, kind: str, asset_id: str) -> None:
        if self._leases.get((kind, asset_id), 0):
            raise AssetConflictError("The image asset is currently in use.")

    def status(self) -> dict[str, object]:
        with self._lock:
            source_bytes = self._referenced_bytes(self._manifest.sources.values())
            output_bytes = self._referenced_bytes(self._manifest.outputs.values())
            temporary_bytes = self._folder_bytes(self.temporary_folder)
            orphan_sources, orphan_outputs = self._orphan_paths()
            try:
                free_bytes: int | None = shutil.disk_usage(self.data_root).free
            except OSError:
                free_bytes = None
            return {
                "schemaVersion": MANIFEST_SCHEMA_VERSION,
                "manifestState": "available" if self._available else "unavailable",
                "sourceCount": len(self._manifest.sources),
                "outputCount": len(self._manifest.outputs),
                "sourceBytes": source_bytes,
                "outputBytes": output_bytes,
                "temporaryBytes": temporary_bytes,
                "orphanFileCount": len(orphan_sources) + len(orphan_outputs),
                "missingRecordCount": (
                    self._last_report.missing_sources + self._last_report.missing_outputs
                ),
                "freeBytes": free_bytes,
                "cleanupAvailable": self._available,
                "writable": self.is_writable(),
                "reconciliation": self._last_report.model_dump(mode="json", by_alias=True),
            }

    def is_writable(self) -> bool:
        with self._lock:
            if not self._available:
                return False
            try:
                descriptor, name = tempfile.mkstemp(
                    prefix=".write-check-", dir=self.temporary_folder
                )
                os.close(descriptor)
                Path(name).unlink()
                return True
            except OSError:
                return False

    def cleanup(self, options: CleanupRequest) -> CleanupResult:
        with self._lock:
            self._require_available()
            now = _utc_now().timestamp()
            temporary = [
                path
                for path in self.temporary_folder.iterdir()
                if path.is_file() and now - path.stat().st_mtime >= self.temporary_maximum_age
            ]
            orphan_sources, orphan_outputs = self._orphan_paths()
            orphan_cutoff = options.orphan_minimum_age_hours * 3600
            orphans = [
                path
                for path in (*orphan_sources, *orphan_outputs)
                if now - path.stat().st_mtime >= orphan_cutoff
            ]
            selected_temporary = temporary if options.remove_temporary else []
            selected_orphans = orphans if options.remove_orphans else []
            result = CleanupResult(
                dry_run=options.dry_run,
                temporary_files=len(selected_temporary),
                temporary_bytes=sum(path.stat().st_size for path in selected_temporary),
                orphan_files=len(selected_orphans),
                orphan_bytes=sum(path.stat().st_size for path in selected_orphans),
            )
            if not options.dry_run:
                for path in (*selected_temporary, *selected_orphans):
                    path.unlink(missing_ok=True)
                self._refresh_orphan_report()
            return result

    def _refresh_orphan_report(self) -> None:
        orphan_sources, orphan_outputs = self._orphan_paths()
        self._last_report = self._last_report.model_copy(
            update={
                "orphan_sources": len(orphan_sources),
                "orphan_outputs": len(orphan_outputs),
            }
        )

    def _orphan_paths(self) -> tuple[list[Path], list[Path]]:
        referenced_sources = {
            self._resolve(record.stored_name, "sources/images")
            for record in self._manifest.sources.values()
        }
        referenced_outputs = {
            self._resolve(record.stored_name, "outputs/images")
            for record in self._manifest.outputs.values()
        }
        source_orphans = [
            path
            for path in self.source_folder.iterdir()
            if path.is_file() and path.resolve() not in referenced_sources
        ]
        output_orphans = [
            path
            for path in self.output_folder.iterdir()
            if path.is_file() and path.resolve() not in referenced_outputs
        ]
        return source_orphans, output_orphans

    def _resolve(self, stored_name: str, expected_prefix: str) -> Path:
        if not stored_name.startswith(f"{expected_prefix}/"):
            raise ManagedPathError("The managed asset path is invalid.")
        candidate = (self.data_root / Path(*stored_name.split("/"))).resolve()
        try:
            candidate.relative_to(self.data_root)
        except ValueError as exc:
            raise ManagedPathError("The managed asset path is invalid.") from exc
        return candidate

    def _referenced_bytes(self, records: Iterable[ImageSourceRecord | ImageOutputRecord]) -> int:
        total = 0
        for record in records:
            path = self._resolve(
                record.stored_name,
                "sources/images" if isinstance(record, ImageSourceRecord) else "outputs/images",
            )
            if path.is_file():
                total += path.stat().st_size
        return total

    @staticmethod
    def _folder_bytes(folder: Path) -> int:
        return sum(path.stat().st_size for path in folder.iterdir() if path.is_file())

    @staticmethod
    def _new_id() -> str:
        return secrets.token_urlsafe(24)

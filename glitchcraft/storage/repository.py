"""Thread-safe, single-process repository for persistent media assets and jobs."""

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

from glitchcraft.contracts.effects import Recipe, RecipeDocument
from glitchcraft.jobs.telemetry import (
    VideoJobMilestone,
    VideoJobPhase,
    VideoJobTimingSummary,
)
from glitchcraft.storage.contracts import (
    CleanupRequest,
    CleanupResult,
    ImageOutputRecord,
    ImageSourceRecord,
    ManifestDocument,
    ReconciliationReport,
    VideoJobRecord,
    VideoJobState,
    VideoOutputRecord,
    VideoSourceRecord,
    validate_job_transition,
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
from glitchcraft.storage.manifest import (
    AtomicManifestWriter,
    LoadedManifest,
    load_manifest_versioned,
)
from glitchcraft.version import MANIFEST_SCHEMA_VERSION

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(UTC)


class MediaAssetRepository:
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
        video_job_maximum_attempts: int = 2,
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
        self.image_source_folder = self.data_root / "sources" / "images"
        self.video_source_folder = self.data_root / "sources" / "videos"
        self.image_output_folder = self.data_root / "outputs" / "images"
        self.video_output_folder = self.data_root / "outputs" / "videos"
        self.video_job_temporary_folder = self.temporary_folder / "video-jobs"
        # Compatibility attributes retained for the established image API.
        self.source_folder = self.image_source_folder
        self.output_folder = self.image_output_folder
        self.recovery_folder = self.data_root / "recovery"
        self.temporary_maximum_age = temporary_maximum_age
        self.video_job_maximum_attempts = video_job_maximum_attempts
        self._lock = RLock()
        self._leases: dict[tuple[str, str], int] = {}
        self._manifest = ManifestDocument(
            schema_version=MANIFEST_SCHEMA_VERSION, sources={}, outputs={}, jobs={}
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
            self.video_source_folder,
            self.video_output_folder,
            self.video_job_temporary_folder,
            self.temporary_folder,
            self.recovery_folder,
        ):
            folder.mkdir(parents=True, exist_ok=True)

        recovered = False
        if self.manifest_path.exists():
            try:
                loaded = load_manifest_versioned(self.manifest_path)
                manifest = self._finish_migration(loaded, self.manifest_path)
            except (ManifestReadError, ManifestValidationError) as primary_error:
                manifest = self._recover_backup(primary_error)
                recovered = True
            except ManifestWriteError as exc:
                self._mark_unavailable(exc)
                return
        elif self.backup_path.exists():
            try:
                loaded = load_manifest_versioned(self.backup_path)
                manifest = self._finish_migration(loaded, self.backup_path)
                self._writer.write(manifest, preserve_backup=True)
                recovered = True
                self._warning = (
                    "The primary manifest was restored from backup and migrated."
                    if loaded.migrated
                    else "The primary manifest was restored from backup."
                )
            except (ManifestReadError, ManifestValidationError, ManifestWriteError) as exc:
                self._mark_unavailable(exc)
                return
        else:
            manifest = ManifestDocument(
                schema_version=MANIFEST_SCHEMA_VERSION, sources={}, outputs={}, jobs={}
            )
            try:
                self._writer.write(manifest)
            except ManifestWriteError as exc:
                self._mark_unavailable(exc)
                return

        self._manifest = manifest
        self._reconcile(recovered=recovered)

    def _finish_migration(self, loaded: LoadedManifest, source_path: Path) -> ManifestDocument:
        if not loaded.migrated:
            return loaded.document
        stamp = _utc_now().strftime("%Y%m%dT%H%M%S%fZ")
        recovery_path = self.recovery_folder / f"manifest-v1-{stamp}.json"
        try:
            recovery_path.write_bytes(loaded.raw_bytes)
            if source_path == self.manifest_path:
                self._writer.write(loaded.document)
            self._warning = "The storage manifest was safely migrated from schema version 1."
        except OSError as exc:
            raise ManifestWriteError("The pre-migration manifest could not be preserved.") from exc
        return loaded.document

    def _recover_backup(self, primary_error: Exception) -> ManifestDocument:
        if not self.backup_path.exists():
            self._mark_unavailable(primary_error)
            return self._manifest
        try:
            loaded = load_manifest_versioned(self.backup_path)
            manifest = self._finish_migration(loaded, self.backup_path)
            self._writer.write(manifest, preserve_backup=True)
            self._warning = (
                "The primary manifest was restored from backup and migrated."
                if loaded.migrated
                else "The primary manifest was restored from backup."
            )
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
            raise StorageUnavailableError("Persistent media storage is unavailable.")

    def _reconcile(self, *, recovered: bool) -> None:
        if not self._available:
            return
        sources = dict(self._manifest.sources)
        outputs = dict(self._manifest.outputs)
        jobs = dict(self._manifest.jobs)
        missing_sources = [
            asset_id
            for asset_id, record in sources.items()
            if not self._resolve(record.stored_name, f"sources/{record.kind}s").is_file()
        ]
        missing_outputs = [
            asset_id
            for asset_id, record in outputs.items()
            if not self._resolve(record.stored_name, f"outputs/{record.kind}s").is_file()
        ]
        for asset_id in missing_sources:
            sources.pop(asset_id)
        for asset_id in missing_outputs:
            outputs.pop(asset_id)

        failed_jobs = 0
        recovered_jobs = 0
        now = _utc_now()
        for job_id, job in list(jobs.items()):
            if job.state.terminal and job.state != VideoJobState.COMPLETED:
                continue
            matching_output = next(
                (
                    output
                    for output in outputs.values()
                    if isinstance(output, VideoOutputRecord) and output.job_id == job_id
                ),
                None,
            )
            if matching_output is not None and job.state != VideoJobState.COMPLETED:
                jobs[job_id] = VideoJobRecord.model_validate(
                    job.model_copy(
                        update={
                            "state": VideoJobState.COMPLETED,
                            "phase": VideoJobPhase.COMPLETED,
                            "output_id": matching_output.id,
                            "progress": 100,
                            "stage": "completed",
                            "updated_at": now,
                            "completed_at": now,
                            "error_code": None,
                            "error_message": None,
                            "milestones": (
                                *job.milestones[-31:],
                                VideoJobMilestone(
                                    phase=VideoJobPhase.COMPLETED,
                                    timestamp=now,
                                    progress=100,
                                ),
                            ),
                        }
                    ).model_dump()
                )
                recovered_jobs += 1
            elif job.source_id not in sources or (
                job.state == VideoJobState.COMPLETED
                and (job.output_id is None or job.output_id in missing_outputs)
            ):
                jobs[job_id] = VideoJobRecord.model_validate(
                    job.model_copy(
                        update={
                            "state": VideoJobState.FAILED,
                            "phase": VideoJobPhase.FAILED,
                            "output_id": None,
                            "stage": "failed",
                            "updated_at": now,
                            "completed_at": now,
                            "error_code": "reconciliation_missing_media",
                            "error_message": "Required persistent media is unavailable.",
                            "timing_summary": None,
                            "milestones": (
                                *job.milestones[-31:],
                                VideoJobMilestone(
                                    phase=VideoJobPhase.FAILED,
                                    timestamp=now,
                                    progress=job.progress,
                                ),
                            ),
                        }
                    ).model_dump()
                )
                failed_jobs += 1

        changed = bool(missing_sources or missing_outputs or failed_jobs or recovered_jobs)
        if changed:
            next_manifest = ManifestDocument(
                schema_version=MANIFEST_SCHEMA_VERSION,
                sources=sources,
                outputs=outputs,
                jobs=jobs,
            )
            try:
                self._writer.write(next_manifest)
                self._manifest = next_manifest
            except ManifestWriteError as exc:
                self._mark_unavailable(exc)
                return

        orphan_sources, orphan_outputs = self._orphan_paths()
        migrated = self._warning is not None and "migrated" in self._warning
        state = (
            "migrated"
            if migrated
            else ("recovered" if recovered else ("changed" if changed else "clean"))
        )
        self._last_report = ReconciliationReport(
            state=state,
            recovered_from_backup=recovered,
            missing_sources=len(missing_sources),
            missing_outputs=len(missing_outputs),
            migrated_from_schema_version=1 if migrated else None,
            orphan_image_sources=len(orphan_sources["image"]),
            orphan_video_sources=len(orphan_sources["video"]),
            orphan_image_outputs=len(orphan_outputs["image"]),
            orphan_video_outputs=len(orphan_outputs["video"]),
            recovered_jobs=recovered_jobs,
            failed_jobs=failed_jobs,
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

    def new_video_job_temporary_path(self, job_id: str, suffix: str) -> Path:
        with self._lock:
            self._require_available()
            if not job_id or any(
                character not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
                for character in job_id
            ):
                raise ManagedPathError("The video job temporary path is invalid.")
            folder = self.video_job_temporary_folder / job_id
            folder.mkdir(parents=True, exist_ok=True)
            safe_suffix = suffix if suffix.startswith(".") and suffix[1:].isalnum() else ".tmp"
            descriptor, name = tempfile.mkstemp(prefix="job-", suffix=safe_suffix, dir=folder)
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
            if not isinstance(self._manifest.sources[source_id], ImageSourceRecord):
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
            if (
                not isinstance(record, ImageSourceRecord)
                or not self._resolve(record.stored_name, "sources/images").is_file()
            ):
                raise AssetNotFoundError("Unknown image source.")
            return record.model_copy(deep=True)

    def get_output(self, asset_id: str) -> ImageOutputRecord:
        with self._lock:
            self._require_available()
            record = self._manifest.outputs.get(asset_id)
            if (
                not isinstance(record, ImageOutputRecord)
                or not self._resolve(record.stored_name, "outputs/images").is_file()
            ):
                raise AssetNotFoundError("Unknown image output.")
            return record.model_copy(deep=True)

    def list_sources(self) -> list[ImageSourceRecord]:
        with self._lock:
            self._require_available()
            return sorted(
                (
                    record.model_copy(deep=True)
                    for record in self._manifest.sources.values()
                    if isinstance(record, ImageSourceRecord)
                ),
                key=lambda record: record.created_at,
                reverse=True,
            )

    def list_outputs(self) -> list[ImageOutputRecord]:
        with self._lock:
            self._require_available()
            return sorted(
                (
                    record.model_copy(deep=True)
                    for record in self._manifest.outputs.values()
                    if isinstance(record, ImageOutputRecord)
                ),
                key=lambda record: record.created_at,
                reverse=True,
            )

    def output_count(self, source_id: str) -> int:
        with self._lock:
            return sum(
                isinstance(record, ImageOutputRecord) and record.source_id == source_id
                for record in self._manifest.outputs.values()
            )

    def source_available(self, source_id: str) -> bool:
        with self._lock:
            record = self._manifest.sources.get(source_id)
            return (
                isinstance(record, ImageSourceRecord)
                and self._resolve(record.stored_name, "sources/images").is_file()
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
            if not isinstance(record, ImageOutputRecord):
                raise AssetNotFoundError("Unknown image output.")
            self._ensure_not_leased("output", asset_id)
            self._delete_records([], [record])

    def delete_source(self, asset_id: str, *, cascade: bool) -> int:
        with self._lock:
            self._require_available()
            source = self._manifest.sources.get(asset_id)
            if not isinstance(source, ImageSourceRecord):
                raise AssetNotFoundError("Unknown image source.")
            outputs = [
                record
                for record in self._manifest.outputs.values()
                if isinstance(record, ImageOutputRecord) and record.source_id == asset_id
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
                jobs=self._manifest.jobs,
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

    def create_video_source(
        self,
        *,
        staged_path: Path,
        extension: str,
        original_name: str,
        container: str,
        mime_type: str,
        width: int,
        height: int,
        duration_seconds: float,
        frame_rate: str,
        frame_count: int | None,
        video_codec: str,
        has_audio: bool,
        audio_codec: str | None,
        file_size: int,
        seed: int,
        pixel_format: str | None,
    ) -> VideoSourceRecord:
        with self._lock:
            self._require_available()
            asset_id = self._new_id()
            stored_name = f"sources/videos/{asset_id}.{extension.lower()}"
            final_path = self._resolve(stored_name, "sources/videos")
            record = VideoSourceRecord(
                id=asset_id,
                original_name=original_name,
                stored_name=stored_name,
                container=container,
                mime_type=mime_type,
                width=width,
                height=height,
                duration_seconds=duration_seconds,
                frame_rate=frame_rate,
                frame_count=frame_count,
                video_codec=video_codec,
                has_audio=has_audio,
                audio_codec=audio_codec,
                file_size=file_size,
                seed=seed,
                pixel_format=pixel_format,
                created_at=_utc_now(),
            )
            try:
                os.replace(staged_path, final_path)
                next_manifest = self._validated_manifest(
                    sources={**self._manifest.sources, asset_id: record}
                )
                self._writer.write(next_manifest)
            except (OSError, ValidationError, ManifestWriteError) as exc:
                final_path.unlink(missing_ok=True)
                if isinstance(exc, ManifestWriteError):
                    raise
                raise ManifestWriteError("The video source could not be saved.") from exc
            self._manifest = next_manifest
            return record.model_copy(deep=True)

    def get_video_source(self, asset_id: str) -> VideoSourceRecord:
        with self._lock:
            self._require_available()
            record = self._manifest.sources.get(asset_id)
            if (
                not isinstance(record, VideoSourceRecord)
                or not self._resolve(record.stored_name, "sources/videos").is_file()
            ):
                raise AssetNotFoundError("Unknown video source.")
            return record.model_copy(deep=True)

    def list_video_sources(self) -> list[VideoSourceRecord]:
        with self._lock:
            self._require_available()
            return sorted(
                (
                    record.model_copy(deep=True)
                    for record in self._manifest.sources.values()
                    if isinstance(record, VideoSourceRecord)
                ),
                key=lambda record: record.created_at,
                reverse=True,
            )

    @contextmanager
    def lease_video_source(self, asset_id: str) -> Iterator[tuple[VideoSourceRecord, Path]]:
        with self._lock:
            record = self.get_video_source(asset_id)
            key = ("video-source", asset_id)
            self._leases[key] = self._leases.get(key, 0) + 1
            path = self._resolve(record.stored_name, "sources/videos")
        try:
            yield record, path
        finally:
            with self._lock:
                self._leases[key] = max(0, self._leases.get(key, 1) - 1)

    def create_video_job(
        self, *, source_id: str, recipe: RecipeDocument, audio_mode: str
    ) -> VideoJobRecord:
        with self._lock:
            self.get_video_source(source_id)
            job_id = self._new_id()
            now = _utc_now()
            record = VideoJobRecord(
                id=job_id,
                source_id=source_id,
                recipe=recipe,
                audio_mode=audio_mode,
                created_at=now,
                updated_at=now,
                milestones=(
                    VideoJobMilestone(
                        phase=VideoJobPhase.WAITING,
                        timestamp=now,
                        progress=0,
                    ),
                ),
            )
            next_manifest = self._validated_manifest(jobs={**self._manifest.jobs, job_id: record})
            self._writer.write(next_manifest)
            self._manifest = next_manifest
            return record.model_copy(deep=True)

    def get_video_job(self, job_id: str) -> VideoJobRecord:
        with self._lock:
            self._require_available()
            record = self._manifest.jobs.get(job_id)
            if record is None:
                raise AssetNotFoundError("Unknown video job.")
            return record.model_copy(deep=True)

    def list_video_jobs(self) -> list[VideoJobRecord]:
        with self._lock:
            self._require_available()
            return sorted(
                (record.model_copy(deep=True) for record in self._manifest.jobs.values()),
                key=lambda record: record.created_at,
                reverse=True,
            )

    def update_video_job(
        self,
        job_id: str,
        *,
        state: VideoJobState | None = None,
        phase: VideoJobPhase | None = None,
        progress: int | None = None,
        stage: str | None = None,
        cancellation_requested: bool | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        increment_attempt: bool = False,
        recovered_after_restart: bool | None = None,
        timing_summary: VideoJobTimingSummary | None = None,
        last_frames_processed: int | None = None,
        last_total_frames: int | None = None,
    ) -> VideoJobRecord:
        with self._lock:
            current = self.get_video_job(job_id)
            if state is not None and state != current.state:
                validate_job_transition(current.state, state)
            now = _utc_now()
            changes: dict[str, object] = {"updated_at": now}
            if state is not None:
                changes["state"] = state
                if state == VideoJobState.PREPARING and current.started_at is None:
                    changes["started_at"] = now
                if state.terminal:
                    changes["completed_at"] = now
            if phase is not None:
                changes["phase"] = phase
                if phase != current.phase:
                    milestone_progress = progress if progress is not None else current.progress
                    changes["milestones"] = (
                        *current.milestones[-31:],
                        VideoJobMilestone(
                            phase=phase,
                            timestamp=now,
                            progress=milestone_progress,
                        ),
                    )
            if progress is not None:
                changes["progress"] = progress
            if stage is not None:
                changes["stage"] = stage
            if cancellation_requested is not None:
                changes["cancellation_requested"] = cancellation_requested
            if error_code is not None:
                changes["error_code"] = error_code
            if error_message is not None:
                changes["error_message"] = error_message
            if increment_attempt:
                changes["attempt"] = current.attempt + 1
            if recovered_after_restart is not None:
                changes["recovered_after_restart"] = recovered_after_restart
            if timing_summary is not None:
                changes["timing_summary"] = timing_summary
            if last_frames_processed is not None:
                changes["last_frames_processed"] = last_frames_processed
            if last_total_frames is not None:
                changes["last_total_frames"] = last_total_frames
            record = VideoJobRecord.model_validate(current.model_copy(update=changes).model_dump())
            next_manifest = self._validated_manifest(jobs={**self._manifest.jobs, job_id: record})
            self._writer.write(next_manifest)
            self._manifest = next_manifest
            return record.model_copy(deep=True)

    def request_video_job_cancellation(self, job_id: str) -> VideoJobRecord:
        with self._lock:
            current = self.get_video_job(job_id)
            if current.state.terminal:
                return current
            if current.state == VideoJobState.QUEUED:
                return self.update_video_job(
                    job_id,
                    state=VideoJobState.CANCELED,
                    phase=VideoJobPhase.CANCELED,
                    progress=current.progress,
                    stage="canceled",
                    cancellation_requested=True,
                )
            return self.update_video_job(job_id, cancellation_requested=True)

    def delete_video_job(self, job_id: str) -> None:
        with self._lock:
            job = self.get_video_job(job_id)
            if not job.state.terminal:
                raise AssetConflictError("Only terminal video jobs can be deleted.")
            next_jobs = dict(self._manifest.jobs)
            next_jobs.pop(job_id)
            next_manifest = self._validated_manifest(jobs=next_jobs)
            self._writer.write(next_manifest)
            self._manifest = next_manifest

    def complete_video_job(
        self,
        *,
        job_id: str,
        staged_path: Path,
        file_name: str,
        width: int,
        height: int,
        duration_seconds: float,
        frame_rate: str,
        has_audio: bool,
        file_size: int,
        timing_summary: VideoJobTimingSummary | None = None,
        last_frames_processed: int | None = None,
        last_total_frames: int | None = None,
    ) -> VideoOutputRecord:
        with self._lock:
            job = self.get_video_job(job_id)
            if job.state != VideoJobState.MUXING:
                raise AssetConflictError("The video job is not ready to complete.")
            output_id = self._new_id()
            stored_name = f"outputs/videos/{output_id}.mp4"
            final_path = self._resolve(stored_name, "outputs/videos")
            output = VideoOutputRecord(
                id=output_id,
                source_id=job.source_id,
                job_id=job.id,
                file_name=file_name,
                stored_name=stored_name,
                width=width,
                height=height,
                duration_seconds=duration_seconds,
                frame_rate=frame_rate,
                audio_mode=job.audio_mode,
                has_audio=has_audio,
                audio_codec="aac" if has_audio else None,
                file_size=file_size,
                recipe=job.recipe,
                created_at=_utc_now(),
            )
            completed = VideoJobRecord.model_validate(
                job.model_copy(
                    update={
                        "state": VideoJobState.COMPLETED,
                        "phase": VideoJobPhase.COMPLETED,
                        "progress": 100,
                        "stage": "completed",
                        "output_id": output_id,
                        "updated_at": _utc_now(),
                        "completed_at": _utc_now(),
                        "timing_summary": timing_summary,
                        "last_frames_processed": last_frames_processed,
                        "last_total_frames": last_total_frames,
                        "milestones": (
                            *job.milestones[-31:],
                            VideoJobMilestone(
                                phase=VideoJobPhase.COMPLETED,
                                timestamp=_utc_now(),
                                progress=100,
                            ),
                        ),
                    }
                ).model_dump()
            )
            try:
                os.replace(staged_path, final_path)
                next_manifest = self._validated_manifest(
                    outputs={**self._manifest.outputs, output_id: output},
                    jobs={**self._manifest.jobs, job_id: completed},
                )
                self._writer.write(next_manifest)
            except (OSError, ValidationError, ManifestWriteError) as exc:
                final_path.unlink(missing_ok=True)
                if isinstance(exc, ManifestWriteError):
                    raise
                raise ManifestWriteError("The video output could not be committed.") from exc
            self._manifest = next_manifest
            return output.model_copy(deep=True)

    def get_video_output(self, asset_id: str) -> VideoOutputRecord:
        with self._lock:
            record = self._manifest.outputs.get(asset_id)
            if (
                not isinstance(record, VideoOutputRecord)
                or not self._resolve(record.stored_name, "outputs/videos").is_file()
            ):
                raise AssetNotFoundError("Unknown video output.")
            return record.model_copy(deep=True)

    def list_video_outputs(self) -> list[VideoOutputRecord]:
        with self._lock:
            self._require_available()
            return sorted(
                (
                    record.model_copy(deep=True)
                    for record in self._manifest.outputs.values()
                    if isinstance(record, VideoOutputRecord)
                ),
                key=lambda record: record.created_at,
                reverse=True,
            )

    @contextmanager
    def lease_video_output(self, asset_id: str) -> Iterator[tuple[VideoOutputRecord, Path]]:
        with self._lock:
            record = self.get_video_output(asset_id)
            key = ("video-output", asset_id)
            self._leases[key] = self._leases.get(key, 0) + 1
            path = self._resolve(record.stored_name, "outputs/videos")
        try:
            yield record, path
        finally:
            with self._lock:
                self._leases[key] = max(0, self._leases.get(key, 1) - 1)

    def delete_video_output(self, asset_id: str) -> None:
        with self._lock:
            record = self.get_video_output(asset_id)
            self._ensure_not_leased("video-output", asset_id)
            self._delete_video_records([], [record], [])

    def delete_video_source(self, asset_id: str, *, cascade: bool) -> tuple[int, int]:
        with self._lock:
            source = self.get_video_source(asset_id)
            jobs = [job for job in self._manifest.jobs.values() if job.source_id == asset_id]
            if any(not job.state.terminal for job in jobs):
                raise AssetConflictError("The video source has an active processing job.")
            outputs = [
                record
                for record in self._manifest.outputs.values()
                if isinstance(record, VideoOutputRecord) and record.source_id == asset_id
            ]
            if (outputs or jobs) and not cascade:
                raise AssetConflictError("The video source still has outputs or job history.")
            self._ensure_not_leased("video-source", asset_id)
            for output in outputs:
                self._ensure_not_leased("video-output", output.id)
            self._delete_video_records([source], outputs, jobs)
            return len(outputs), len(jobs)

    def _delete_video_records(
        self,
        sources: list[VideoSourceRecord],
        outputs: list[VideoOutputRecord],
        jobs: list[VideoJobRecord],
    ) -> None:
        moved: list[tuple[Path, Path]] = []
        try:
            media_records: list[VideoSourceRecord | VideoOutputRecord] = [
                *sources,
                *outputs,
            ]
            for record in media_records:
                prefix = (
                    f"{'sources' if isinstance(record, VideoSourceRecord) else 'outputs'}/videos"
                )
                original = self._resolve(record.stored_name, prefix)
                if original.exists():
                    quarantine = self.temporary_folder / f"delete-{secrets.token_hex(16)}"
                    os.replace(original, quarantine)
                    moved.append((original, quarantine))
            next_sources = dict(self._manifest.sources)
            next_outputs = dict(self._manifest.outputs)
            next_jobs = dict(self._manifest.jobs)
            for source_record in sources:
                next_sources.pop(source_record.id, None)
            for output_record in outputs:
                next_outputs.pop(output_record.id, None)
            for job_record in jobs:
                next_jobs.pop(job_record.id, None)
            next_manifest = ManifestDocument(
                sources=next_sources,
                outputs=next_outputs,
                jobs=next_jobs,
            )
            self._writer.write(next_manifest)
        except (OSError, ManifestWriteError) as exc:
            for original, quarantine in reversed(moved):
                if quarantine.exists():
                    os.replace(quarantine, original)
            if isinstance(exc, ManifestWriteError):
                raise
            raise ManifestWriteError("The video asset deletion could not be saved.") from exc
        self._manifest = next_manifest
        for _, quarantine in moved:
            quarantine.unlink(missing_ok=True)

    def recover_video_jobs(self) -> list[VideoJobRecord]:
        """Requeue interrupted work, bounded by the persisted attempt limit."""

        recovered: list[VideoJobRecord] = []
        for job in self.list_video_jobs():
            if job.state.terminal:
                continue
            self._remove_video_job_temporary_files(job.id)
            if job.cancellation_requested:
                recovered.append(
                    self.update_video_job(
                        job.id,
                        state=VideoJobState.CANCELED,
                        phase=VideoJobPhase.CANCELED,
                        stage="canceled",
                        timing_summary=VideoJobTimingSummary(
                            frames_processed=job.last_frames_processed,
                            terminal_phase=VideoJobPhase.CANCELED,
                            ended_during_phase=job.phase,
                        ),
                    )
                )
                continue
            if job.attempt >= self.video_job_maximum_attempts:
                recovered.append(
                    self.update_video_job(
                        job.id,
                        state=VideoJobState.FAILED,
                        phase=VideoJobPhase.FAILED,
                        stage="failed",
                        error_code="restart_attempts_exhausted",
                        error_message="The job exceeded its restart recovery limit.",
                        timing_summary=VideoJobTimingSummary(
                            frames_processed=job.last_frames_processed,
                            terminal_phase=VideoJobPhase.FAILED,
                            ended_during_phase=job.phase,
                            error_code="restart_attempts_exhausted",
                        ),
                    )
                )
                continue
            if job.state != VideoJobState.QUEUED:
                # Recovery is the sole controlled backward transition.
                with self._lock:
                    reset = VideoJobRecord.model_validate(
                        job.model_copy(
                            update={
                                "state": VideoJobState.QUEUED,
                                "phase": VideoJobPhase.WAITING,
                                "stage": "queued",
                                "progress": 0,
                                "updated_at": _utc_now(),
                                "attempt": job.attempt + 1,
                                "recovered_after_restart": True,
                                "milestones": (
                                    *job.milestones[-31:],
                                    VideoJobMilestone(
                                        phase=VideoJobPhase.WAITING,
                                        timestamp=_utc_now(),
                                        progress=0,
                                    ),
                                ),
                            }
                        ).model_dump()
                    )
                    next_manifest = self._validated_manifest(
                        jobs={**self._manifest.jobs, job.id: reset}
                    )
                    self._writer.write(next_manifest)
                    self._manifest = next_manifest
                    recovered.append(reset)
            else:
                recovered.append(job)
        return recovered

    def _remove_video_job_temporary_files(self, job_id: str) -> None:
        folder = self.video_job_temporary_folder / job_id
        try:
            if folder.is_dir():
                for path in folder.iterdir():
                    if path.is_file():
                        path.unlink()
                folder.rmdir()
        except OSError:
            logger.exception("Could not remove interrupted video job temporary files")

    def _validated_manifest(self, **updates: object) -> ManifestDocument:
        return ManifestDocument.model_validate(
            self._manifest.model_copy(update=updates).model_dump()
        )

    def status(self) -> dict[str, object]:
        with self._lock:
            image_sources = [
                record
                for record in self._manifest.sources.values()
                if isinstance(record, ImageSourceRecord)
            ]
            video_sources = [
                record
                for record in self._manifest.sources.values()
                if isinstance(record, VideoSourceRecord)
            ]
            image_outputs = [
                record
                for record in self._manifest.outputs.values()
                if isinstance(record, ImageOutputRecord)
            ]
            video_outputs = [
                record
                for record in self._manifest.outputs.values()
                if isinstance(record, VideoOutputRecord)
            ]
            image_source_bytes = self._referenced_bytes(image_sources)
            video_source_bytes = self._referenced_bytes(video_sources)
            image_output_bytes = self._referenced_bytes(image_outputs)
            video_output_bytes = self._referenced_bytes(video_outputs)
            source_bytes = image_source_bytes + video_source_bytes
            output_bytes = image_output_bytes + video_output_bytes
            temporary_bytes = self._folder_bytes(self.temporary_folder)
            temporary_job_bytes = self._folder_bytes(self.video_job_temporary_folder)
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
                "imageSourceBytes": image_source_bytes,
                "videoSourceBytes": video_source_bytes,
                "imageOutputBytes": image_output_bytes,
                "videoOutputBytes": video_output_bytes,
                "temporaryBytes": temporary_bytes,
                "temporaryJobBytes": temporary_job_bytes,
                "orphanFileCount": sum(map(len, orphan_sources.values()))
                + sum(map(len, orphan_outputs.values())),
                "imageSourceCount": sum(
                    isinstance(record, ImageSourceRecord)
                    for record in self._manifest.sources.values()
                ),
                "videoSourceCount": sum(
                    isinstance(record, VideoSourceRecord)
                    for record in self._manifest.sources.values()
                ),
                "imageOutputCount": sum(
                    isinstance(record, ImageOutputRecord)
                    for record in self._manifest.outputs.values()
                ),
                "videoOutputCount": sum(
                    isinstance(record, VideoOutputRecord)
                    for record in self._manifest.outputs.values()
                ),
                "videoJobCount": len(self._manifest.jobs),
                "activeVideoJobCount": sum(
                    not record.state.terminal for record in self._manifest.jobs.values()
                ),
                "videoJobsByState": {
                    state.value: sum(
                        record.state == state for record in self._manifest.jobs.values()
                    )
                    for state in VideoJobState
                },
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
            active_job_folders = {
                (self.video_job_temporary_folder / job.id).resolve()
                for job in self._manifest.jobs.values()
                if not job.state.terminal
            }
            temporary = [
                path
                for path in self.temporary_folder.rglob("*")
                if path.is_file()
                and not any(root in path.resolve().parents for root in active_job_folders)
                and now - path.stat().st_mtime >= self.temporary_maximum_age
            ]
            orphan_sources, orphan_outputs = self._orphan_paths()
            orphan_cutoff = options.orphan_minimum_age_hours * 3600
            orphans = [
                path
                for path in (
                    *orphan_sources["image"],
                    *orphan_sources["video"],
                    *orphan_outputs["image"],
                    *orphan_outputs["video"],
                )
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
                "orphan_image_sources": len(orphan_sources["image"]),
                "orphan_video_sources": len(orphan_sources["video"]),
                "orphan_image_outputs": len(orphan_outputs["image"]),
                "orphan_video_outputs": len(orphan_outputs["video"]),
            }
        )

    def _orphan_paths(self) -> tuple[dict[str, list[Path]], dict[str, list[Path]]]:
        referenced_sources = {
            kind: {
                self._resolve(record.stored_name, f"sources/{kind}s")
                for record in self._manifest.sources.values()
                if record.kind == kind
            }
            for kind in ("image", "video")
        }
        referenced_outputs = {
            kind: {
                self._resolve(record.stored_name, f"outputs/{kind}s")
                for record in self._manifest.outputs.values()
                if record.kind == kind
            }
            for kind in ("image", "video")
        }
        source_folders = {"image": self.image_source_folder, "video": self.video_source_folder}
        output_folders = {"image": self.image_output_folder, "video": self.video_output_folder}
        return (
            {
                kind: [
                    path
                    for path in folder.iterdir()
                    if path.is_file() and path.resolve() not in referenced_sources[kind]
                ]
                for kind, folder in source_folders.items()
            },
            {
                kind: [
                    path
                    for path in folder.iterdir()
                    if path.is_file() and path.resolve() not in referenced_outputs[kind]
                ]
                for kind, folder in output_folders.items()
            },
        )

    def _resolve(self, stored_name: str, expected_prefix: str) -> Path:
        if not stored_name.startswith(f"{expected_prefix}/"):
            raise ManagedPathError("The managed asset path is invalid.")
        candidate = (self.data_root / Path(*stored_name.split("/"))).resolve()
        try:
            candidate.relative_to(self.data_root)
        except ValueError as exc:
            raise ManagedPathError("The managed asset path is invalid.") from exc
        return candidate

    def _referenced_bytes(
        self,
        records: Iterable[
            ImageSourceRecord | VideoSourceRecord | ImageOutputRecord | VideoOutputRecord
        ],
    ) -> int:
        total = 0
        for record in records:
            path = self._resolve(
                record.stored_name,
                (
                    f"sources/{record.kind}s"
                    if isinstance(record, ImageSourceRecord | VideoSourceRecord)
                    else f"outputs/{record.kind}s"
                ),
            )
            if path.is_file():
                total += path.stat().st_size
        return total

    @staticmethod
    def _folder_bytes(folder: Path) -> int:
        return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())

    @staticmethod
    def _new_id() -> str:
        return secrets.token_urlsafe(24)


# Compatibility import for applications built against the image-only repository.
ImageAssetRepository = MediaAssetRepository

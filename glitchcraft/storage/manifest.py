"""Validated loading and atomic replacement of the storage manifest."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from pydantic import ValidationError

from glitchcraft.storage.contracts import ManifestDocument
from glitchcraft.storage.errors import (
    ManifestReadError,
    ManifestValidationError,
    ManifestWriteError,
)


def serialize_manifest(manifest: ManifestDocument) -> bytes:
    payload = manifest.model_dump(mode="json", by_alias=True)
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()


def load_manifest(path: Path) -> ManifestDocument:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ManifestReadError("The storage manifest could not be read.") from exc
    try:
        value = json.loads(raw)
        return ManifestDocument.model_validate(value)
    except (json.JSONDecodeError, UnicodeDecodeError, ValidationError) as exc:
        raise ManifestValidationError("The storage manifest is invalid.") from exc


class AtomicManifestWriter:
    """Persist complete manifests with same-filesystem replacement and backup."""

    def __init__(self, path: Path, backup_path: Path) -> None:
        self.path = path
        self.backup_path = backup_path

    def write(self, manifest: ManifestDocument, *, preserve_backup: bool = False) -> None:
        data = serialize_manifest(manifest)
        temporary: Path | None = None
        try:
            temporary = self._write_temporary(self.path.parent, data)
            if self.path.exists() and not preserve_backup:
                self._write_backup(self.path.read_bytes())
            self._replace(temporary, self.path)
            temporary = None
            self._fsync_directory(self.path.parent)
            if not self.backup_path.exists():
                self._write_backup(data)
        except (OSError, ManifestWriteError) as exc:
            raise ManifestWriteError("The storage manifest could not be saved.") from exc
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _write_backup(self, data: bytes) -> None:
        temporary = self._write_temporary(self.backup_path.parent, data)
        try:
            self._replace(temporary, self.backup_path)
            self._fsync_directory(self.backup_path.parent)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _write_temporary(folder: Path, data: bytes) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=folder)
        path = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                descriptor = -1
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        except Exception:
            if descriptor >= 0:
                os.close(descriptor)
            path.unlink(missing_ok=True)
            raise
        return path

    @staticmethod
    def _replace(source: Path, destination: Path) -> None:
        os.replace(source, destination)

    @staticmethod
    def _fsync_directory(folder: Path) -> None:
        if os.name == "nt":
            return
        descriptor = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

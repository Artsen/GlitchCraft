"""Opaque, thread-safe identity for temporary image sources and outputs."""

from __future__ import annotations

import secrets
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Generic, TypeVar

RecordT = TypeVar("RecordT", bound="ImageAssetRecord")


@dataclass(frozen=True)
class ImageAssetRecord:
    id: str
    path: Path
    display_name: str
    width: int
    height: int
    created_at: float


@dataclass(frozen=True)
class ImageSourceRecord(ImageAssetRecord):
    original_name: str
    image_format: str
    mime_type: str
    seed: int


@dataclass(frozen=True)
class ImageOutputRecord(ImageAssetRecord):
    source_id: str
    recipe_json: str
    seed: int
    mime_type: str = "image/png"


class _ImageAssetStore(Generic[RecordT]):
    """Store records independently of paths visible to the browser."""

    def __init__(self, maximum_age: float = 86400) -> None:
        self.maximum_age = maximum_age
        self._records: dict[str, RecordT] = {}
        self._leases: dict[str, int] = {}
        self._lock = RLock()

    def _new_id(self) -> str:
        return secrets.token_urlsafe(24)

    def _add(self, record: RecordT) -> RecordT:
        with self._lock:
            self._records[record.id] = record
            self._leases[record.id] = 0
        return record

    def get(self, asset_id: str) -> RecordT | None:
        with self._lock:
            record = self._records.get(asset_id)
            if record is None or self._is_expired(record, time.time()):
                return None
            if not record.path.is_file():
                self._discard_locked(asset_id)
                return None
            return record

    @contextmanager
    def lease(self, asset_id: str) -> Iterator[RecordT]:
        with self._lock:
            record = self.get(asset_id)
            if record is None:
                raise KeyError(asset_id)
            self._leases[asset_id] += 1
        try:
            yield record
        finally:
            with self._lock:
                if asset_id in self._leases:
                    self._leases[asset_id] = max(0, self._leases[asset_id] - 1)

    def known_paths(self) -> set[Path]:
        with self._lock:
            return {record.path.resolve() for record in self._records.values()}

    def cleanup_expired(self, now: float | None = None) -> int:
        current = time.time() if now is None else now
        removed = 0
        with self._lock:
            for asset_id, record in list(self._records.items()):
                if self._leases[asset_id] == 0 and self._is_expired(record, current):
                    record.path.unlink(missing_ok=True)
                    self._discard_locked(asset_id)
                    removed += 1
        return removed

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)

    def _is_expired(self, record: RecordT, now: float) -> bool:
        return now - record.created_at >= self.maximum_age

    def _discard_locked(self, asset_id: str) -> None:
        self._records.pop(asset_id, None)
        self._leases.pop(asset_id, None)


class ImageSourceStore(_ImageAssetStore[ImageSourceRecord]):
    def create(
        self,
        *,
        path: Path,
        original_name: str,
        display_name: str,
        width: int,
        height: int,
        image_format: str,
        mime_type: str,
        seed: int,
        created_at: float | None = None,
    ) -> ImageSourceRecord:
        return self._add(
            ImageSourceRecord(
                id=self._new_id(),
                path=path,
                original_name=original_name,
                display_name=display_name,
                width=width,
                height=height,
                image_format=image_format,
                mime_type=mime_type,
                seed=seed,
                created_at=time.time() if created_at is None else created_at,
            )
        )


class ImageOutputStore(_ImageAssetStore[ImageOutputRecord]):
    def create(
        self,
        *,
        path: Path,
        source_id: str,
        display_name: str,
        recipe_json: str,
        seed: int,
        width: int,
        height: int,
        created_at: float | None = None,
    ) -> ImageOutputRecord:
        return self._add(
            ImageOutputRecord(
                id=self._new_id(),
                path=path,
                source_id=source_id,
                display_name=display_name,
                recipe_json=recipe_json,
                seed=seed,
                width=width,
                height=height,
                created_at=time.time() if created_at is None else created_at,
            )
        )

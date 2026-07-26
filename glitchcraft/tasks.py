"""Temporary thread-safe in-memory background task state."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from threading import Lock
from typing import Literal, TypedDict

TaskStatus = Literal["processing", "completed", "failed"]


class TaskRecord(TypedDict, total=False):
    status: TaskStatus
    result: str | None
    message: str
    progress: int


@dataclass
class TaskStore:
    """A process-local store; persistence is intentionally deferred."""

    def __post_init__(self) -> None:
        self._records: dict[str, TaskRecord] = {}
        self._lock = Lock()

    def create(self, task_id: str) -> None:
        with self._lock:
            self._records[task_id] = {
                "status": "processing",
                "result": None,
                "progress": 0,
            }

    def update(self, task_id: str, **changes: object) -> None:
        with self._lock:
            record = self._records[task_id]
            record.update(changes)  # type: ignore[typeddict-item]

    def get(self, task_id: str) -> TaskRecord | None:
        with self._lock:
            record = self._records.get(task_id)
            return deepcopy(record) if record is not None else None

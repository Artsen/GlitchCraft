"""Lightweight local cleanup scheduler, started only by the launcher."""

import logging
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from threading import Event, Thread

logger = logging.getLogger(__name__)


def remove_expired_files(
    folders: Iterable[Path],
    maximum_age: float = 86400,
    protected_paths: Iterable[Path] = (),
) -> None:
    cutoff = time.time() - maximum_age
    protected = {path.resolve() for path in protected_paths}
    for folder in folders:
        for path in folder.iterdir():
            if path.is_file() and path.resolve() not in protected and path.stat().st_mtime < cutoff:
                try:
                    path.unlink()
                except OSError:
                    logger.exception("Could not remove expired file %s", path)


class CleanupScheduler:
    def __init__(
        self,
        folders: Iterable[Path],
        interval: float = 3600,
        protected_paths: Callable[[], Iterable[Path]] | None = None,
        before_cleanup: Callable[[], None] | None = None,
    ) -> None:
        self.folders = tuple(folders)
        self.interval = interval
        self.protected_paths = protected_paths or (lambda: ())
        self.before_cleanup = before_cleanup or (lambda: None)
        self._stop = Event()
        self._thread = Thread(target=self._run, name="glitchcraft-cleanup", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.before_cleanup()
            remove_expired_files(
                self.folders,
                protected_paths=self.protected_paths(),
            )

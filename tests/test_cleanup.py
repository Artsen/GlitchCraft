import os
import time
from pathlib import Path

from glitchcraft.cleanup import CleanupScheduler, remove_expired_files


def test_remove_expired_files_only_removes_old_files(tmp_path: Path) -> None:
    old = tmp_path / "old.tmp"
    recent = tmp_path / "recent.tmp"
    old.write_text("old")
    recent.write_text("recent")
    timestamp = time.time() - 100
    os.utime(old, (timestamp, timestamp))
    remove_expired_files([tmp_path], maximum_age=50)
    assert not old.exists()
    assert recent.exists()


def test_remove_expired_files_preserves_registered_paths(tmp_path: Path) -> None:
    protected = tmp_path / "protected.tmp"
    protected.write_text("active")
    timestamp = time.time() - 100
    os.utime(protected, (timestamp, timestamp))
    remove_expired_files([tmp_path], maximum_age=50, protected_paths=[protected])
    assert protected.exists()


def test_remove_expired_files_logs_unlink_failure(tmp_path: Path, monkeypatch, caplog) -> None:
    old = tmp_path / "old.tmp"
    old.write_text("old")
    timestamp = time.time() - 100
    os.utime(old, (timestamp, timestamp))

    def fail(_self):
        raise OSError("locked")

    monkeypatch.setattr(Path, "unlink", fail)
    remove_expired_files([tmp_path], maximum_age=50)
    assert "Could not remove expired file" in caplog.text


def test_cleanup_scheduler_starts_and_stops(tmp_path: Path) -> None:
    calls: list[str] = []
    scheduler = CleanupScheduler(
        [tmp_path],
        interval=0.01,
        before_cleanup=lambda: calls.append("cleanup"),
    )
    scheduler.start()
    time.sleep(0.03)
    scheduler.stop()
    assert scheduler._stop.is_set()
    assert calls

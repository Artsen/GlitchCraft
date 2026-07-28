import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from glitchcraft.contracts.effects import Recipe, RecipeV2
from glitchcraft.errors import ExternalToolError, MediaReadError, MediaWriteError
from glitchcraft.media.color import bgr_to_rgb, rgb_to_bgr, validate_rgb
from glitchcraft.media.ffmpeg import reencode_for_browser
from glitchcraft.media.image_io import load_image_rgb, save_image_rgb
from glitchcraft.media.video import create_video_preview, create_video_preview_at, process_video


def test_rgb_bgr_round_trip_with_distinct_channels() -> None:
    rgb = np.array([[[11, 77, 203]]], dtype=np.uint8)
    bgr = rgb_to_bgr(rgb)
    assert bgr.tolist() == [[[203, 77, 11]]]
    assert np.array_equal(bgr_to_rgb(bgr), rgb)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((2, 2), dtype=np.uint8),
        np.zeros((2, 2, 4), dtype=np.uint8),
        np.zeros((2, 2, 3), dtype=np.float32),
    ],
)
def test_validate_rgb_rejects_bad_arrays(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        validate_rgb(bad)


def test_image_io_round_trip(tmp_path: Path) -> None:
    frame = np.full((3, 4, 3), [10, 80, 230], dtype=np.uint8)
    path = tmp_path / "frame.png"
    save_image_rgb(frame, path)
    assert np.array_equal(load_image_rgb(path), frame)
    with pytest.raises(MediaReadError):
        load_image_rgb(tmp_path / "missing.png")


def test_image_write_failure_is_typed(tmp_path: Path, monkeypatch) -> None:
    frame = np.zeros((1, 1, 3), dtype=np.uint8)

    class BrokenImage:
        def save(self, _path):
            raise OSError("disk full")

    monkeypatch.setattr("glitchcraft.media.image_io.Image.fromarray", lambda _frame: BrokenImage())
    with pytest.raises(MediaWriteError):
        save_image_rgb(frame, tmp_path / "nope.png")


class FakeCapture:
    def __init__(
        self,
        frames: list[np.ndarray],
        *,
        opened: bool = True,
        fps: float = 24,
        width: int = 4,
        height: int = 3,
    ) -> None:
        self.frames = list(frames)
        self.opened = opened
        self.fps = fps
        self.width = width
        self.height = height
        self.released = False
        self.position = 0.0

    def isOpened(self) -> bool:
        return self.opened

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def get(self, property_id: int) -> float:
        values = {
            cv2.CAP_PROP_FPS: self.fps,
            cv2.CAP_PROP_FRAME_WIDTH: self.width,
            cv2.CAP_PROP_FRAME_HEIGHT: self.height,
            cv2.CAP_PROP_FRAME_COUNT: len(self.frames),
        }
        return values[property_id]

    def set(self, _property_id: int, value: float) -> bool:
        self.position = value
        return True

    def release(self) -> None:
        self.released = True


class FakeWriter:
    def __init__(self, opened: bool = True) -> None:
        self.opened = opened
        self.frames: list[np.ndarray] = []
        self.released = False

    def isOpened(self) -> bool:
        return self.opened

    def write(self, frame: np.ndarray) -> None:
        self.frames.append(frame.copy())

    def release(self) -> None:
        self.released = True


def test_preview_and_full_video_share_frame_zero(tmp_path: Path, monkeypatch) -> None:
    bgr = np.full((3, 4, 3), [200, 90, 20], dtype=np.uint8)
    recipe = Recipe(seed=5)
    preview_capture = FakeCapture([bgr])
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoCapture", lambda _path: preview_capture)
    preview = tmp_path / "preview.png"
    create_video_preview(tmp_path / "source.mp4", preview, recipe)
    assert np.array_equal(load_image_rgb(preview), bgr_to_rgb(bgr))
    assert preview_capture.released

    full_capture = FakeCapture([bgr])
    writer = FakeWriter()
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoCapture", lambda _path: full_capture)
    monkeypatch.setattr(
        "glitchcraft.media.video.cv2.VideoWriter",
        lambda *_args, **_kwargs: writer,
    )
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoWriter_fourcc", lambda *_args: 1)
    progress: list[tuple[int, int | None]] = []
    process_video(
        tmp_path / "source.mp4",
        tmp_path / "out.mp4",
        recipe,
        lambda snapshot: progress.append((snapshot.frames_processed, snapshot.total_frames)),
    )
    assert np.array_equal(writer.frames[0], bgr)
    assert progress == [(1, 1)]
    assert writer.released and full_capture.released


def test_recipe_v2_preview_matches_preencode_processing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bgr = np.full((3, 4, 3), [200, 90, 20], dtype=np.uint8)
    recipe = RecipeV2.model_validate(
        {
            "schemaVersion": 2,
            "seed": 5,
            "effects": [
                {
                    "id": "scan",
                    "type": "scan_lines",
                    "parameters": {"gap": 2, "darkness": 0.5},
                    "timing": {"mode": "continuous"},
                }
            ],
        }
    )
    activations: list[tuple[tuple[str, float], ...]] = []
    preview_capture = FakeCapture([bgr], fps=24)
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoCapture", lambda _path: preview_capture)
    preview = tmp_path / "preview-v2.png"
    frame_index = create_video_preview_at(
        tmp_path / "source.mp4",
        preview,
        recipe,
        timestamp_seconds=0,
        activation_hook=lambda _frame, active: activations.append(active),
    )
    assert frame_index == 0
    assert activations == [(("scan", 1.0),)]

    full_capture = FakeCapture([bgr], fps=24)
    writer = FakeWriter()
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoCapture", lambda _path: full_capture)
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoWriter", lambda *_args: writer)
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoWriter_fourcc", lambda *_args: 1)
    process_video(tmp_path / "source.mp4", tmp_path / "out.mp4", recipe)
    assert np.array_equal(load_image_rgb(preview), bgr_to_rgb(writer.frames[0]))


def test_video_read_and_write_failures_are_typed(tmp_path: Path, monkeypatch) -> None:
    recipe = Recipe(seed=1)
    monkeypatch.setattr(
        "glitchcraft.media.video.cv2.VideoCapture",
        lambda _path: FakeCapture([], opened=False),
    )
    with pytest.raises(MediaReadError, match="opened"):
        create_video_preview(tmp_path / "bad.mp4", tmp_path / "preview.png", recipe)
    with pytest.raises(MediaReadError, match="opened"):
        process_video(tmp_path / "bad.mp4", tmp_path / "out.mp4", recipe)

    monkeypatch.setattr(
        "glitchcraft.media.video.cv2.VideoCapture",
        lambda _path: FakeCapture([], opened=True),
    )
    with pytest.raises(MediaReadError, match="preview"):
        create_video_preview(tmp_path / "empty.mp4", tmp_path / "preview.png", recipe)

    monkeypatch.setattr(
        "glitchcraft.media.video.cv2.VideoCapture",
        lambda _path: FakeCapture([], fps=0),
    )
    with pytest.raises(MediaReadError, match="metadata"):
        process_video(tmp_path / "bad-meta.mp4", tmp_path / "out.mp4", recipe)

    monkeypatch.setattr(
        "glitchcraft.media.video.cv2.VideoCapture",
        lambda _path: FakeCapture([]),
    )
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoWriter", lambda *_args: FakeWriter(False))
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoWriter_fourcc", lambda *_args: 1)
    with pytest.raises(MediaWriteError):
        process_video(tmp_path / "source.mp4", tmp_path / "out.mp4", recipe)


def test_video_with_no_frames_is_rejected(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoCapture", lambda _path: FakeCapture([]))
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoWriter", lambda *_args: FakeWriter())
    monkeypatch.setattr("glitchcraft.media.video.cv2.VideoWriter_fourcc", lambda *_args: 1)
    with pytest.raises(MediaReadError, match="no readable frames"):
        process_video(tmp_path / "empty.mp4", tmp_path / "out.mp4", Recipe(seed=1))


def test_ffmpeg_failure_is_typed_and_removes_temporary(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "video.mp4"
    path.write_bytes(b"source")

    def fail(*_args, **_kwargs):
        (tmp_path / "video_h264.mp4").write_bytes(b"partial")
        raise subprocess.CalledProcessError(1, "ffmpeg")

    monkeypatch.setattr("glitchcraft.media.ffmpeg.subprocess.run", fail)
    with pytest.raises(ExternalToolError):
        reencode_for_browser(path)
    assert not (tmp_path / "video_h264.mp4").exists()


@pytest.mark.ffmpeg
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg is not installed")
def test_ffmpeg_reencode_integration(tmp_path: Path) -> None:
    path = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (8, 8))
    writer.write(np.full((8, 8, 3), 100, dtype=np.uint8))
    writer.release()
    reencode_for_browser(path)
    assert path.is_file()
    assert path.stat().st_size > 0

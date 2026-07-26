"""OpenCV video processing with explicit BGR/RGB boundaries."""

from collections.abc import Callable
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from glitchcraft.contracts.effects import Recipe
from glitchcraft.effects.engine import apply_effect_stack
from glitchcraft.errors import MediaReadError, MediaWriteError, ProcessingCanceled
from glitchcraft.jobs.telemetry import FrameProgressSnapshot
from glitchcraft.media.color import bgr_to_rgb, rgb_to_bgr
from glitchcraft.media.image_io import save_image_rgb

ProgressHook = Callable[[FrameProgressSnapshot], None]
CancellationCheck = Callable[[], bool]


def create_video_preview(input_path: Path, preview_path: Path, recipe: Recipe) -> None:
    create_video_preview_at(input_path, preview_path, recipe, timestamp_seconds=0)


def create_video_preview_at(
    input_path: Path,
    preview_path: Path,
    recipe: Recipe,
    *,
    timestamp_seconds: float,
) -> int:
    capture = cv2.VideoCapture(str(input_path))
    try:
        if not capture.isOpened():
            raise MediaReadError("The video could not be opened.")
        if timestamp_seconds and hasattr(capture, "set"):
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp_seconds * 1000)
        readable, frame_bgr = capture.read()
        if not readable or frame_bgr is None:
            raise MediaReadError("A preview frame could not be decoded.")
        frame_index = 0
        if timestamp_seconds:
            try:
                frame_index = max(0, int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
            except (KeyError, TypeError, ValueError):
                frame_index = max(0, int(timestamp_seconds * capture.get(cv2.CAP_PROP_FPS)))
        processed = apply_effect_stack(
            bgr_to_rgb(cast(NDArray[np.uint8], frame_bgr)),
            recipe,
            frame_index=frame_index,
        )
        save_image_rgb(processed, preview_path)
        return frame_index
    finally:
        capture.release()


def process_video(
    input_path: Path,
    output_path: Path,
    recipe: Recipe,
    progress_hook: ProgressHook | None = None,
    cancellation_check: CancellationCheck | None = None,
) -> None:
    if cancellation_check is not None and cancellation_check():
        raise ProcessingCanceled("Video processing was canceled.")
    capture = cv2.VideoCapture(str(input_path))
    writer: cv2.VideoWriter | None = None
    try:
        if not capture.isOpened():
            raise MediaReadError("The video could not be opened.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        if fps <= 0 or width <= 0 or height <= 0:
            raise MediaReadError("The video metadata is invalid.")
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),  # type: ignore[attr-defined]
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise MediaWriteError("The output video could not be created.")
        frame_index = 0
        while True:
            if cancellation_check is not None and cancellation_check():
                raise ProcessingCanceled("Video processing was canceled.")
            readable, frame_bgr = capture.read()
            if not readable:
                break
            processed = apply_effect_stack(
                bgr_to_rgb(cast(NDArray[np.uint8], frame_bgr)),
                recipe,
                frame_index=frame_index,
            )
            writer.write(rgb_to_bgr(processed))
            frame_index += 1
            if progress_hook is not None:
                progress_hook(
                    FrameProgressSnapshot(
                        frames_processed=frame_index,
                        total_frames=total or None,
                        current_frame_index=frame_index - 1,
                        source_frame_rate=fps,
                        processed_duration_seconds=frame_index / fps,
                    )
                )
        if frame_index == 0:
            raise MediaReadError("The video contained no readable frames.")
    finally:
        capture.release()
        if writer is not None:
            writer.release()

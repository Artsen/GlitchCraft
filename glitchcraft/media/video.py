"""OpenCV video processing with explicit BGR/RGB boundaries."""

from collections.abc import Callable
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from glitchcraft.contracts.effects import Recipe
from glitchcraft.effects.engine import apply_effect_stack
from glitchcraft.errors import MediaReadError, MediaWriteError
from glitchcraft.media.color import bgr_to_rgb, rgb_to_bgr
from glitchcraft.media.image_io import save_image_rgb

ProgressHook = Callable[[int, int], None]


def create_video_preview(input_path: Path, preview_path: Path, recipe: Recipe) -> None:
    capture = cv2.VideoCapture(str(input_path))
    try:
        if not capture.isOpened():
            raise MediaReadError("The video could not be opened.")
        readable, frame_bgr = capture.read()
        if not readable or frame_bgr is None:
            raise MediaReadError("A preview frame could not be decoded.")
        processed = apply_effect_stack(
            bgr_to_rgb(cast(NDArray[np.uint8], frame_bgr)), recipe, frame_index=0
        )
        save_image_rgb(processed, preview_path)
    finally:
        capture.release()


def process_video(
    input_path: Path,
    output_path: Path,
    recipe: Recipe,
    progress_hook: ProgressHook | None = None,
) -> None:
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
                progress_hook(frame_index, total)
        if frame_index == 0:
            raise MediaReadError("The video contained no readable frames.")
    finally:
        capture.release()
        if writer is not None:
            writer.release()

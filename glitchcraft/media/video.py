"""OpenCV video processing with explicit BGR/RGB boundaries."""

from collections.abc import Callable
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from glitchcraft.contracts.effects import Recipe, RecipeDocument, RecipeV2
from glitchcraft.effects.engine import apply_effect_stack
from glitchcraft.effects.temporal import CompiledRecipe, MediaTimelineContext, compile_recipe
from glitchcraft.errors import MediaReadError, MediaWriteError, ProcessingCanceled
from glitchcraft.jobs.telemetry import FrameProgressSnapshot
from glitchcraft.media.color import bgr_to_rgb, rgb_to_bgr
from glitchcraft.media.image_io import save_image_rgb

ProgressHook = Callable[[FrameProgressSnapshot], None]
CancellationCheck = Callable[[], bool]
ActivationHook = Callable[[int, tuple[tuple[str, float], ...]], None]


def create_video_preview(input_path: Path, preview_path: Path, recipe: Recipe) -> None:
    create_video_preview_at(input_path, preview_path, recipe, timestamp_seconds=0)


def create_video_preview_at(
    input_path: Path,
    preview_path: Path,
    recipe: RecipeDocument,
    *,
    timestamp_seconds: float,
    timeline_context: MediaTimelineContext | None = None,
    activation_hook: ActivationHook | None = None,
) -> int:
    capture = cv2.VideoCapture(str(input_path))
    try:
        if not capture.isOpened():
            raise MediaReadError("The video could not be opened.")
        compiled: CompiledRecipe | None = None
        target_frame: int | None = None
        if isinstance(recipe, RecipeV2):
            timeline = timeline_context or MediaTimelineContext.from_source(
                frame_rate=capture.get(cv2.CAP_PROP_FPS),
                duration_seconds=(
                    capture.get(cv2.CAP_PROP_FRAME_COUNT) / capture.get(cv2.CAP_PROP_FPS)
                ),
                total_frames=max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT))),
            )
            compiled = compile_recipe(recipe, timeline)
            target_frame = min(timeline.total_frames - 1, timeline.start_frame(timestamp_seconds))
            capture.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        elif timestamp_seconds and hasattr(capture, "set"):
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp_seconds * 1000)
        readable, frame_bgr = capture.read()
        if not readable or frame_bgr is None:
            raise MediaReadError("A preview frame could not be decoded.")
        frame_index = target_frame or 0
        if target_frame is not None:
            try:
                frame_index = max(0, int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
            except (KeyError, TypeError, ValueError):
                frame_index = target_frame
        elif timestamp_seconds:
            try:
                frame_index = max(0, int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
            except (KeyError, TypeError, ValueError):
                frame_index = max(0, int(timestamp_seconds * capture.get(cv2.CAP_PROP_FPS)))
        processed = apply_effect_stack(
            bgr_to_rgb(cast(NDArray[np.uint8], frame_bgr)),
            recipe,
            frame_index=frame_index,
            compiled_recipe=compiled,
        )
        if activation_hook is not None and compiled is not None:
            activation_hook(
                frame_index,
                tuple(
                    (plan.effect.id, activation.effective_intensity)
                    for plan in compiled.effects
                    if (activation := plan.activation_at(frame_index)).active
                ),
            )
        save_image_rgb(processed, preview_path)
        return frame_index
    finally:
        capture.release()


def process_video(
    input_path: Path,
    output_path: Path,
    recipe: RecipeDocument,
    progress_hook: ProgressHook | None = None,
    cancellation_check: CancellationCheck | None = None,
    timeline_context: MediaTimelineContext | None = None,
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
        compiled: CompiledRecipe | None = None
        if isinstance(recipe, RecipeV2):
            timeline = timeline_context or MediaTimelineContext.from_source(
                frame_rate=fps,
                duration_seconds=(total / fps) if total else 1 / fps,
                total_frames=total or None,
            )
            compiled = compile_recipe(recipe, timeline)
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
                compiled_recipe=compiled,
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

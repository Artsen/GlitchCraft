"""OpenCV video processing with explicit BGR/RGB boundaries."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from glitchcraft.contracts.effects import Recipe, RecipeDocument, RecipeV2
from glitchcraft.effects.engine import apply_effect_stack
from glitchcraft.effects.temporal import CompiledRecipe, MediaTimelineContext, compile_recipe
from glitchcraft.errors import (
    MediaReadError,
    MediaWriteError,
    MotionPreviewSeekError,
    ProcessingCanceled,
)
from glitchcraft.jobs.telemetry import FrameProgressSnapshot
from glitchcraft.media.color import bgr_to_rgb, rgb_to_bgr
from glitchcraft.media.image_io import save_image_rgb

ProgressHook = Callable[[FrameProgressSnapshot], None]
CancellationCheck = Callable[[], bool]
ActivationHook = Callable[[int, tuple[tuple[str, float], ...]], None]


@dataclass(frozen=True)
class ClipFrameProgress:
    """Bounded motion-preview progress using absolute source frame indexes."""

    frames_processed: int
    total_frames: int
    current_source_frame: int
    source_frame_rate: float


ClipProgressHook = Callable[[ClipFrameProgress], None]
ProcessedFrameHook = Callable[[int, NDArray[np.uint8]], None]


def bounded_preview_dimensions(
    width: int,
    height: int,
    *,
    maximum_width: int,
    maximum_height: int,
) -> tuple[int, int]:
    """Fit inside the configured box, never upscale, and return even dimensions."""

    if min(width, height, maximum_width, maximum_height) <= 0:
        raise ValueError("motion preview dimensions must be positive")
    scale = min(1.0, maximum_width / width, maximum_height / height)
    output_width = int(math.floor(width * scale / 2) * 2)
    output_height = int(math.floor(height * scale / 2) * 2)
    if output_width < 2 or output_height < 2:
        raise ValueError("motion preview dimensions are too small for H.264")
    return output_width, output_height


def seek_video_capture_exact(
    capture: Any,
    target_frame: int,
    *,
    cancellation_check: CancellationCheck | None = None,
    maximum_attempts: int = 3,
) -> int:
    """Align the decoder's next read to an exact frame using bounded retries."""

    if target_frame < 0:
        raise ValueError("target frame cannot be negative")
    retry_offsets = (0, 12, 60)
    for attempt in range(maximum_attempts):
        if cancellation_check is not None and cancellation_check():
            raise ProcessingCanceled("Motion preview seeking was canceled.")
        seek_target = max(0, target_frame - retry_offsets[min(attempt, 2)])
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, seek_target):
            continue
        try:
            position_value = float(capture.get(cv2.CAP_PROP_POS_FRAMES))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(position_value):
            continue
        next_frame = round(position_value)
        if next_frame > target_frame:
            continue
        while next_frame < target_frame:
            if cancellation_check is not None and cancellation_check():
                raise ProcessingCanceled("Motion preview seeking was canceled.")
            readable, _discarded = capture.read()
            if not readable:
                break
            next_frame += 1
        if next_frame == target_frame:
            return next_frame
    raise MotionPreviewSeekError(
        f"The decoder could not align exactly to source frame {target_frame}."
    )


def process_video_clip(
    input_path: Path,
    output_path: Path,
    recipe: RecipeDocument,
    *,
    timeline_context: MediaTimelineContext,
    start_frame: int,
    end_frame: int,
    maximum_width: int,
    maximum_height: int,
    progress_hook: ClipProgressHook | None = None,
    processed_frame_hook: ProcessedFrameHook | None = None,
    cancellation_check: CancellationCheck | None = None,
) -> tuple[int, int]:
    """Process a bounded source-frame interval without creating a clip-local timeline."""

    if start_frame < 0 or end_frame > timeline_context.total_frames or end_frame <= start_frame:
        raise ValueError("motion preview frame window is invalid")
    if end_frame - start_frame < 2:
        raise ValueError("motion preview requires at least two frames")
    if cancellation_check is not None and cancellation_check():
        raise ProcessingCanceled("Motion preview processing was canceled.")
    capture = cv2.VideoCapture(str(input_path))
    writer: cv2.VideoWriter | None = None
    try:
        if not capture.isOpened():
            raise MediaReadError("The video could not be opened.")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        output_dimensions = bounded_preview_dimensions(
            width,
            height,
            maximum_width=maximum_width,
            maximum_height=maximum_height,
        )
        source_fps = float(timeline_context.frame_rate)
        compiled = (
            compile_recipe(recipe, timeline_context) if isinstance(recipe, RecipeV2) else None
        )
        seek_video_capture_exact(
            capture,
            start_frame,
            cancellation_check=cancellation_check,
        )
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),  # type: ignore[attr-defined]
            source_fps,
            output_dimensions,
        )
        if not writer.isOpened():
            raise MediaWriteError("The motion preview intermediate could not be created.")
        total = end_frame - start_frame
        for source_frame in range(start_frame, end_frame):
            if cancellation_check is not None and cancellation_check():
                raise ProcessingCanceled("Motion preview processing was canceled.")
            readable, frame_bgr = capture.read()
            if not readable or frame_bgr is None:
                raise MediaReadError(
                    f"The source ended before motion preview frame {source_frame}."
                )
            processed: NDArray[np.uint8] = apply_effect_stack(
                bgr_to_rgb(cast(NDArray[np.uint8], frame_bgr)),
                recipe,
                frame_index=source_frame,
                compiled_recipe=compiled,
            )
            if processed_frame_hook is not None:
                processed_frame_hook(source_frame, processed.copy())
            if (processed.shape[1], processed.shape[0]) != output_dimensions:
                processed = cast(
                    NDArray[np.uint8],
                    cv2.resize(
                        processed,
                        output_dimensions,
                        interpolation=cv2.INTER_AREA,
                    ),
                )
            writer.write(rgb_to_bgr(processed))
            if progress_hook is not None:
                progress_hook(
                    ClipFrameProgress(
                        frames_processed=source_frame - start_frame + 1,
                        total_frames=total,
                        current_source_frame=source_frame,
                        source_frame_rate=source_fps,
                    )
                )
        return output_dimensions
    finally:
        capture.release()
        if writer is not None:
            writer.release()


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

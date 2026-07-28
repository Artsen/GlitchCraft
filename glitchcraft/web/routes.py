"""Legacy-compatible HTTP routes backed by typed contracts."""

from __future__ import annotations

import logging
import secrets
import uuid
from pathlib import Path
from threading import Thread
from typing import Any, cast

from flask import (
    Blueprint,
    Response,
    current_app,
    jsonify,
    render_template,
    request,
    send_file,
    send_from_directory,
    url_for,
)
from pydantic import ValidationError
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from glitchcraft.contracts.effects import MAX_SEED, Recipe, RecipeDocument, RecipeV2
from glitchcraft.contracts.image_workflow import ImageRecipeRequest, ImageSourceOptions
from glitchcraft.contracts.legacy import FullVideoRequest, LegacyParameters, UploadMode
from glitchcraft.contracts.motion_preview import (
    MOTION_PREVIEW_CLIP_CONTRACT_VERSION,
    MotionPreviewClipRequest,
    normalize_motion_preview_window,
)
from glitchcraft.contracts.progressive import (
    BASIC_CONTROL_CONTRACT_VERSION,
    BASIC_EFFECT_PROFILE_VERSION,
    BasicEffectControlContract,
    BasicInferenceRequest,
)
from glitchcraft.effects.engine import apply_effect_stack
from glitchcraft.effects.progressive import infer_basic_control, resolve_basic_control
from glitchcraft.effects.registry import EFFECT_REGISTRY, SPORADIC_CONTROL_DEFAULTS
from glitchcraft.effects.temporal import MediaTimelineContext, compile_recipe
from glitchcraft.errors import ExternalToolError, GlitchCraftError, QueueCapacityError
from glitchcraft.jobs.contracts import EffectScheduleRequest, VideoJobRequest, VideoPreviewRequest
from glitchcraft.jobs.manager import VideoJobManager
from glitchcraft.jobs.motion_preview import MotionPreviewClipManager, MotionPreviewState
from glitchcraft.jobs.telemetry import FrameProgressSnapshot, VideoJobPhase
from glitchcraft.media.ffmpeg import reencode_for_browser
from glitchcraft.media.image_io import (
    SUPPORTED_IMAGE_FORMATS,
    encode_png,
    inspect_image,
    load_image_rgb,
    save_image_rgb,
)
from glitchcraft.media.probe import probe_video
from glitchcraft.media.video import create_video_preview, create_video_preview_at, process_video
from glitchcraft.service_contract import (
    CAPABILITY_SLUGS,
    SUPPORTED_VIDEO_EXTENSIONS,
    capability_details,
    effect_metadata,
    ffmpeg_available,
    ffprobe_available,
    image_formats,
)
from glitchcraft.storage.contracts import (
    CleanupRequest,
    ImageOutputRecord,
    ImageSourceRecord,
    VideoJobRecord,
    VideoJobState,
    VideoOutputRecord,
    VideoSourceRecord,
)
from glitchcraft.storage.errors import (
    AssetConflictError,
    AssetNotFoundError,
    ManifestWriteError,
    StorageUnavailableError,
)
from glitchcraft.storage.repository import MediaAssetRepository
from glitchcraft.tasks import TaskStore
from glitchcraft.version import (
    APP_DESCRIPTOR,
    APP_ID,
    APP_NAME,
    APP_VERSION,
    RECIPE_SCHEMA_VERSION,
    STORAGE_SCHEMA_VERSION,
    VIDEO_JOB_SCHEMA_VERSION,
)
from glitchcraft.web.streaming import stream_path

logger = logging.getLogger(__name__)
bp = Blueprint("glitchcraft", __name__)

IMAGE_EXTENSIONS = frozenset(
    extension for _, extensions in SUPPORTED_IMAGE_FORMATS.values() for extension in extensions
)
VIDEO_EXTENSIONS = frozenset({"mp4", "avi", "mov", "mkv"})

PARAMETER_FIELDS = set(LegacyParameters.model_fields)
BROWSER_FORM_FIELDS = {"mode"}
BOOLEAN_FIELDS = {
    "monochromatic",
    "glitch",
    "distortion",
    "color_bleed",
    "scan_lines",
    "static",
    "flicker",
}


def _folder(name: str) -> Path:
    return Path(cast(str, current_app.config[name]))


def _safe_filename(value: str) -> str:
    cleaned = secure_filename(value)
    if not cleaned or cleaned != value or Path(value).name != value:
        raise ValueError("Invalid managed filename.")
    return cleaned


def _validation_error(exc: ValidationError | ValueError) -> tuple[Response, int]:
    logger.info("Request validation failed: %s", exc)
    return jsonify(status="error", message="Invalid request parameters."), 400


def _parse_form() -> tuple[str, LegacyParameters]:
    mode = UploadMode.model_validate({"mode": request.form.get("mode")}).mode
    unknown = set(request.form) - PARAMETER_FIELDS - BROWSER_FORM_FIELDS
    if unknown:
        raise ValueError(f"Unknown fields: {sorted(unknown)}")
    values: dict[str, Any] = {
        key: request.form[key]
        for key in request.form
        if key in PARAMETER_FIELDS and key not in BOOLEAN_FIELDS
    }
    values.update({field: field in request.form for field in BOOLEAN_FIELDS})
    return mode, LegacyParameters.model_validate(values)


def _extension(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def _save_upload(file: FileStorage, mode: str) -> tuple[str, str]:
    original = secure_filename(file.filename or "")
    allowed = IMAGE_EXTENSIONS if mode == "image" else VIDEO_EXTENSIONS
    if not original or _extension(original) not in allowed:
        raise ValueError(f"Invalid {mode} file type.")
    token = uuid.uuid4().hex
    input_filename = f"{token}_{original}"
    file.save(_folder("UPLOAD_FOLDER") / input_filename)
    return input_filename, f"noisy_{token}_{original}"


def _run_image(input_path: Path, output_path: Path, recipe: Recipe) -> None:
    frame = load_image_rgb(input_path)
    save_image_rgb(apply_effect_stack(frame, recipe), output_path)


def _task_store() -> TaskStore:
    return cast(TaskStore, current_app.extensions["task_store"])


def _repository() -> MediaAssetRepository:
    return cast(MediaAssetRepository, current_app.extensions["media_repository"])


def _video_manager() -> VideoJobManager:
    return cast(VideoJobManager, current_app.extensions["video_job_manager"])


def _motion_preview_manager() -> MotionPreviewClipManager:
    return cast(
        MotionPreviewClipManager,
        current_app.extensions["motion_preview_manager"],
    )


def _json_not_found(asset: str) -> tuple[Response, int]:
    return jsonify(status="error", message=f"Unknown image {asset}."), 404


def _no_store(response: Response) -> Response:
    response.headers["Cache-Control"] = "no-store, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response


def _parse_image_request() -> ImageRecipeRequest:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("A valid JSON object is required.")
    return ImageRecipeRequest.model_validate(data)


def _process_source(path: Path, recipe: Recipe) -> bytes:
    frame = load_image_rgb(path)
    return encode_png(apply_effect_stack(frame, recipe, frame_index=0))


def _storage_error(exc: Exception) -> tuple[Response, int]:
    if isinstance(exc, AssetNotFoundError):
        return _json_not_found("asset")
    if isinstance(exc, AssetConflictError):
        return jsonify(status="error", message=str(exc)), 409
    logger.error("Managed storage request failed: %s", type(exc).__name__)
    return jsonify(status="error", message="Persistent media storage is unavailable."), 503


def _reject_query_parameters(allowed: set[str] | None = None) -> None:
    unknown = set(request.args) - (allowed or set())
    if unknown:
        raise ValueError("Unknown query parameters.")


def _source_json(source: ImageSourceRecord) -> dict[str, Any]:
    return {
        "sourceId": source.id,
        "originalName": source.original_name,
        "width": source.width,
        "height": source.height,
        "format": source.format,
        "mimeType": source.mime_type,
        "seed": source.seed,
        "createdAt": source.created_at.isoformat().replace("+00:00", "Z"),
        "originalUrl": url_for("glitchcraft.serve_image_source", source_id=source.id),
        "outputCount": _repository().output_count(source.id),
    }


def _output_json(output: ImageOutputRecord) -> dict[str, Any]:
    return {
        "outputId": output.id,
        "sourceId": output.source_id,
        "sourceAvailable": _repository().source_available(output.source_id),
        "fileName": output.file_name,
        "width": output.width,
        "height": output.height,
        "mimeType": output.mime_type,
        "seed": output.seed,
        "createdAt": output.created_at.isoformat().replace("+00:00", "Z"),
        "previewUrl": url_for("glitchcraft.serve_image_output", output_id=output.id),
        "downloadUrl": url_for("glitchcraft.download_image_output", output_id=output.id),
        "recipe": output.recipe.model_dump(mode="json", by_alias=True),
    }


def _video_source_json(source: VideoSourceRecord) -> dict[str, Any]:
    jobs = [job for job in _repository().list_video_jobs() if job.source_id == source.id]
    outputs = [
        output for output in _repository().list_video_outputs() if output.source_id == source.id
    ]
    return {
        "sourceId": source.id,
        "originalName": source.original_name,
        "container": source.container,
        "mimeType": source.mime_type,
        "width": source.width,
        "height": source.height,
        "durationSeconds": source.duration_seconds,
        "frameRate": source.frame_rate,
        "frameCount": source.frame_count,
        "videoCodec": source.video_codec,
        "pixelFormat": source.pixel_format,
        "hasAudio": source.has_audio,
        "audioCodec": source.audio_codec,
        "fileSize": source.file_size,
        "seed": source.seed,
        "createdAt": source.created_at.isoformat().replace("+00:00", "Z"),
        "originalUrl": url_for("glitchcraft.serve_video_source", source_id=source.id),
        "downloadUrl": url_for("glitchcraft.download_video_source", source_id=source.id),
        "previewUrl": url_for("glitchcraft.preview_video_source", source_id=source.id),
        "motionPreviewUrl": url_for(
            "glitchcraft.create_motion_preview_clip",
            source_id=source.id,
        ),
        "jobsUrl": url_for("glitchcraft.create_video_job", source_id=source.id),
        "outputCount": len(outputs),
        "jobCount": len(jobs),
    }


def _video_output_json(output: VideoOutputRecord) -> dict[str, Any]:
    return {
        "outputId": output.id,
        "sourceId": output.source_id,
        "jobId": output.job_id,
        "fileName": output.file_name,
        "mimeType": output.mime_type,
        "width": output.width,
        "height": output.height,
        "durationSeconds": output.duration_seconds,
        "frameRate": output.frame_rate,
        "videoCodec": output.video_codec,
        "pixelFormat": output.pixel_format,
        "audioMode": output.audio_mode,
        "hasAudio": output.has_audio,
        "audioCodec": output.audio_codec,
        "fileSize": output.file_size,
        "createdAt": output.created_at.isoformat().replace("+00:00", "Z"),
        "streamUrl": url_for("glitchcraft.serve_video_output", output_id=output.id),
        "downloadUrl": url_for("glitchcraft.download_video_output", output_id=output.id),
        "recipe": output.recipe.model_dump(mode="json", by_alias=True),
        "recipeVersion": output.recipe.schema_version,
    }


def _video_job_json(job: VideoJobRecord, *, full_telemetry: bool = True) -> dict[str, Any]:
    telemetry = _video_manager().telemetry(job.id)
    value: dict[str, Any] = {
        "jobId": job.id,
        "sourceId": job.source_id,
        "state": job.state,
        "progress": telemetry.progress,
        "phase": telemetry.phase,
        "stage": job.stage,
        "attempt": job.attempt,
        "audioMode": job.audio_mode,
        "seed": job.recipe.seed,
        "recipe": job.recipe.model_dump(mode="json", by_alias=True),
        "recipeVersion": job.recipe.schema_version,
        "recoveredAfterRestart": job.recovered_after_restart,
        "cancellationRequested": job.cancellation_requested,
        "createdAt": job.created_at.isoformat().replace("+00:00", "Z"),
        "updatedAt": telemetry.updated_at.isoformat().replace("+00:00", "Z"),
        "startedAt": (
            job.started_at.isoformat().replace("+00:00", "Z") if job.started_at else None
        ),
        "completedAt": (
            job.completed_at.isoformat().replace("+00:00", "Z") if job.completed_at else None
        ),
        "statusUrl": url_for("glitchcraft.get_video_job", job_id=job.id),
        "cancelUrl": url_for("glitchcraft.cancel_video_job", job_id=job.id),
        "queuePosition": telemetry.queue_position,
        "framesProcessed": telemetry.frames_processed,
        "totalFrames": telemetry.total_frames,
    }
    if full_telemetry:
        value["telemetry"] = telemetry.model_dump(mode="json", by_alias=True)
        value["milestones"] = [
            milestone.model_dump(mode="json", by_alias=True) for milestone in job.milestones
        ]
        value["timingSummary"] = (
            job.timing_summary.model_dump(mode="json", by_alias=True)
            if job.timing_summary
            else None
        )
    if job.output_id:
        value["outputId"] = job.output_id
        try:
            _repository().get_video_output(job.output_id)
            value["outputAvailable"] = True
            value["outputUrl"] = url_for("glitchcraft.serve_video_output", output_id=job.output_id)
        except AssetNotFoundError:
            value["outputAvailable"] = False
    if job.error_code:
        value["error"] = {"code": job.error_code, "message": job.error_message}
    return value


def _video_worker(
    store: TaskStore,
    task_id: str,
    input_path: Path,
    output_path: Path,
    recipe: RecipeDocument,
) -> None:
    try:

        def update_progress(snapshot: FrameProgressSnapshot) -> None:
            total = snapshot.total_frames or snapshot.frames_processed
            percent = min(99, int((snapshot.frames_processed / total) * 100))
            store.update(task_id, progress=percent)

        process_video(input_path, output_path, recipe, update_progress)
        reencode_for_browser(output_path)
        store.update(
            task_id,
            status="completed",
            result=output_path.name,
            progress=100,
        )
    except Exception:
        logger.exception("Video processing task %s failed", task_id)
        output_path.unlink(missing_ok=True)
        store.update(
            task_id,
            status="failed",
            result=None,
            message="Video processing failed.",
        )


@bp.get("/")
def index() -> str:
    return render_template("index.html")


@bp.get("/app-manifest.json")
def app_manifest() -> Response:
    return current_app.send_static_file("app-manifest.json")


@bp.get("/metadata")
def metadata() -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters()
    except ValueError as exc:
        return _validation_error(exc)
    repository = _repository()
    address = request.url_root.rstrip("/")
    return jsonify(
        id=APP_ID,
        name=APP_NAME,
        descriptor=APP_DESCRIPTOR,
        version=APP_VERSION,
        manifestSchemaVersion=1,
        recipeSchemaVersion=RECIPE_SCHEMA_VERSION,
        supportedRecipeSchemaVersions=[1, 2],
        storageSchemaVersion=STORAGE_SCHEMA_VERSION,
        videoJobSchemaVersion=VIDEO_JOB_SCHEMA_VERSION,
        runtime={
            "webAddress": address,
            "apiAddress": address,
            "localOnly": True,
        },
        capabilities=list(CAPABILITY_SLUGS),
        supportedImageFormats=image_formats(),
        supportedVideoExtensions=list(SUPPORTED_VIDEO_EXTENSIONS),
        effectTypes=[effect_type.value for effect_type in EFFECT_REGISTRY],
        temporalEffects={
            "timingModes": ["continuous", "range", "sporadic", "events"],
            "envelopeCurves": ["linear", "easeIn", "easeOut", "easeInOut", "sharp"],
            "variationModes": ["perFrame", "perEvent", "smooth"],
            "scheduleInspection": "/api/video-sources/{sourceId}/effect-schedule",
            "effectMetadata": url_for("glitchcraft.effects"),
        },
        progressiveEffectControls={
            "contractVersion": BASIC_CONTROL_CONTRACT_VERSION,
            "profileVersion": BASIC_EFFECT_PROFILE_VERSION,
            "resolver": url_for("glitchcraft.resolve_basic_effect"),
            "inference": url_for("glitchcraft.infer_basic_effect"),
            "supportedEffects": [effect_type.value for effect_type in EFFECT_REGISTRY],
            "advancedCustomizationAvailable": True,
            "intensityRange": {"minimum": 0, "maximum": 100},
        },
        motionPreviewClips={
            "contractVersion": MOTION_PREVIEW_CLIP_CONTRACT_VERSION,
            "minimumDurationSeconds": 0.5,
            "create": "/api/video-sources/{sourceId}/preview-clips",
            "status": "/api/motion-preview-clips/{previewClipId}",
            "cancel": "/api/motion-preview-clips/{previewClipId}/cancel",
            "delete": "/api/motion-preview-clips/{previewClipId}",
            "media": "/api/motion-preview-clips/{previewClipId}/media",
            "endpoints": {
                "create": "/api/video-sources/{sourceId}/preview-clips",
                "status": "/api/motion-preview-clips/{previewClipId}",
                "cancel": "/api/motion-preview-clips/{previewClipId}/cancel",
                "delete": "/api/motion-preview-clips/{previewClipId}",
                "media": "/api/motion-preview-clips/{previewClipId}/media",
            },
            "maximumDurationSeconds": current_app.config["MOTION_PREVIEW_MAX_DURATION_SECONDS"],
            "defaultBeforeSeconds": 1,
            "defaultAfterSeconds": 2,
            "maximumOutputWidth": current_app.config["MOTION_PREVIEW_MAX_OUTPUT_WIDTH"],
            "maximumOutputHeight": current_app.config["MOTION_PREVIEW_MAX_OUTPUT_HEIGHT"],
            "maximumOutputFps": current_app.config["MOTION_PREVIEW_MAX_OUTPUT_FPS"],
            "audio": "omitted",
            "outputProfile": {
                "maximumWidth": current_app.config["MOTION_PREVIEW_MAX_OUTPUT_WIDTH"],
                "maximumHeight": current_app.config["MOTION_PREVIEW_MAX_OUTPUT_HEIGHT"],
                "maximumFramesPerSecond": current_app.config["MOTION_PREVIEW_MAX_OUTPUT_FPS"],
                "videoCodec": "h264",
                "pixelFormat": "yuv420p",
                "audio": False,
            },
            **_motion_preview_manager().status(),
        },
        library={
            "imageSources": len(repository.list_sources()) if repository.available else 0,
            "imageOutputs": len(repository.list_outputs()) if repository.available else 0,
            "videoSources": (len(repository.list_video_sources()) if repository.available else 0),
            "videoJobs": len(repository.list_video_jobs()) if repository.available else 0,
            "videoOutputs": (len(repository.list_video_outputs()) if repository.available else 0),
        },
        videoJobs={
            **_video_manager().status(),
            "states": [state.value for state in VideoJobState],
            "telemetryContractVersion": VIDEO_JOB_SCHEMA_VERSION,
            "telemetryPhases": [phase.value for phase in VideoJobPhase],
            "pollingModel": "client-polling",
            "runtimeUpdateFrequencyHz": 4,
            "finalizationTelemetry": "ffmpeg-program-progress",
        },
        standardVideoOutput={
            "container": "mp4",
            "mimeType": "video/mp4",
            "videoCodec": "h264",
            "pixelFormat": "yuv420p",
            "audioCodec": "aac",
        },
        audioModes=["preserve", "remove"],
        links={
            "manifest": url_for("glitchcraft.app_manifest"),
            "health": url_for("glitchcraft.health"),
            "readiness": url_for("glitchcraft.readiness"),
            "capabilities": url_for("glitchcraft.capabilities"),
            "effects": url_for("glitchcraft.effects"),
            "storage": url_for("glitchcraft.storage_status"),
        },
    )


@bp.get("/health")
def health() -> Response:
    return jsonify(status="ok", service=APP_ID, version=APP_VERSION)


@bp.get("/ready")
def readiness() -> tuple[Response, int]:
    repository = _repository()
    if not repository.available:
        return (
            jsonify(
                state="not_ready",
                service=APP_ID,
                version=APP_VERSION,
                checks={
                    "manifest": {"state": "unavailable"},
                    "storage": {"state": "unavailable"},
                    "imageProcessing": {"state": "ok"},
                    "videoProcessing": {
                        "state": (
                            "available"
                            if ffmpeg_available() and ffprobe_available()
                            else "unavailable"
                        )
                    },
                },
            ),
            503,
        )

    writable = repository.is_writable()
    ffmpeg_ready = ffmpeg_available()
    ffprobe_ready = ffprobe_available()
    manager_status = _video_manager().status()
    preview_status = _motion_preview_manager().status()
    manager_ready = manager_status["workers"] > 0 or bool(current_app.config.get("TESTING"))
    preview_manager_ready = bool(preview_status["running"]) or bool(
        current_app.config.get("TESTING")
    )
    queue_available = manager_status["queued"] < manager_status["capacity"]
    report = repository.last_report
    degraded_storage = report.state in {"changed", "recovered", "migrated"} or (
        report.orphan_sources + report.orphan_outputs > 0
    )
    if not writable:
        state = "not_ready"
        status = 503
    elif (
        degraded_storage
        or not ffmpeg_ready
        or not ffprobe_ready
        or not manager_ready
        or not queue_available
    ):
        state = "degraded"
        status = 200
    else:
        state = "ready"
        status = 200
    checks: dict[str, Any] = {
        "manifest": {
            "state": "degraded" if report.recovered_from_backup else "ok",
        },
        "storage": {
            "state": "ok" if writable else "unavailable",
        },
        "temporaryStorage": {
            "state": "ok" if writable else "unavailable",
        },
        "effectRegistry": {
            "state": "ok" if EFFECT_REGISTRY else "unavailable",
        },
        "imageProcessing": {"state": "ok"},
        "videoProcessing": {
            "state": "available" if ffmpeg_ready and ffprobe_ready else "unavailable",
            "message": (
                None if ffmpeg_ready and ffprobe_ready else "FFmpeg and FFprobe are required."
            ),
        },
        "ffprobe": {
            "state": "available" if ffprobe_available() else "unavailable",
            "required": True,
        },
        "videoJobs": {
            **manager_status,
            "state": "available" if manager_ready else "unavailable",
            "queueAvailable": queue_available,
        },
        "motionPreviewClips": {
            **preview_status,
            "state": (
                "available"
                if preview_manager_ready and ffmpeg_ready and ffprobe_ready and writable
                else "unavailable"
            ),
            "queueAvailable": int(preview_status["queued"]) < int(preview_status["capacity"]),
            "ffmpegAvailable": ffmpeg_ready,
            "ffprobeAvailable": ffprobe_ready,
            "storageAvailable": writable,
        },
        "reconciliation": {
            "state": report.state,
            "orphanFiles": report.orphan_sources + report.orphan_outputs,
        },
    }
    return jsonify(state=state, service=APP_ID, version=APP_VERSION, checks=checks), status


@bp.get("/api/capabilities")
def capabilities() -> Response:
    repository = _repository()
    manager_status = _video_manager().status()
    preview_status = _motion_preview_manager().status()
    return jsonify(
        schemaVersion=1,
        service=APP_ID,
        capabilities=capability_details(
            storage_available=repository.available,
            video_manager_running=(
                manager_status["workers"] > 0 or bool(current_app.config.get("TESTING"))
            ),
            motion_preview_manager_running=(
                bool(preview_status["running"]) or bool(current_app.config.get("TESTING"))
            ),
        ),
        ffmpeg={"available": ffmpeg_available()},
        ffprobe={"available": ffprobe_available(), "required": False},
        imageFormats=image_formats(),
        outputFormats=[{"format": "PNG", "mimeType": "image/png"}],
        videoExtensions=list(SUPPORTED_VIDEO_EXTENSIONS),
        effects=effect_metadata(),
    )


@bp.get("/api/effects")
def effects() -> Response:
    return jsonify(
        schemaVersion=1,
        recipeSchemaVersion=RECIPE_SCHEMA_VERSION,
        supportedRecipeSchemaVersions=[1, 2],
        basicControlContractVersion=BASIC_CONTROL_CONTRACT_VERSION,
        basicEffectProfileVersion=BASIC_EFFECT_PROFILE_VERSION,
        basicResolver=url_for("glitchcraft.resolve_basic_effect"),
        basicInference=url_for("glitchcraft.infer_basic_effect"),
        sporadicControlDefaults=SPORADIC_CONTROL_DEFAULTS.model_dump(by_alias=True, mode="json"),
        effects=effect_metadata(),
    )


@bp.post("/api/effects/resolve-basic")
def resolve_basic_effect() -> Response | tuple[Response, int]:
    try:
        resolution = resolve_basic_control(
            BasicEffectControlContract.model_validate(request.get_json(silent=True))
        )
        response = jsonify(
            contractVersion=resolution.contract_version,
            profileVersion=resolution.profile_version,
            effectType=resolution.effect_type,
            resolved=resolution.resolved.model_dump(by_alias=True, mode="json"),
            summary=resolution.summary,
            warnings=list(resolution.warnings),
        )
        response.headers["Cache-Control"] = "private, max-age=300"
        return response
    except LookupError as exc:
        return jsonify(status="error", message=str(exc)), 404
    except (ValidationError, ValueError) as exc:
        return _validation_error(exc)


@bp.post("/api/effects/infer-basic")
def infer_basic_effect() -> Response | tuple[Response, int]:
    try:
        payload = BasicInferenceRequest.model_validate(request.get_json(silent=True))
        inference = infer_basic_control(payload.effect_type, payload.effect)
        response = jsonify(
            contractVersion=inference.contract_version,
            profileVersion=inference.profile_version,
            effectType=inference.effect_type,
            status=inference.status,
            intensity=inference.intensity,
            nearestIntensity=inference.nearest_intensity,
            minimumDurationFrames=inference.minimum_duration_frames,
            maximumDurationFrames=inference.maximum_duration_frames,
            summary=inference.summary,
        )
        response.headers["Cache-Control"] = "private, max-age=300"
        return response
    except LookupError as exc:
        return jsonify(status="error", message=str(exc)), 404
    except (ValidationError, ValueError) as exc:
        return _validation_error(exc)


@bp.get("/api/storage")
def storage_status() -> Response | tuple[Response, int]:
    try:
        return jsonify(_repository().status())
    except (StorageUnavailableError, OSError) as exc:
        return _storage_error(exc)


@bp.post("/api/storage/cleanup")
def cleanup_storage() -> Response | tuple[Response, int]:
    data = request.get_json(silent=True)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        return _validation_error(ValueError("A valid JSON object is required."))
    try:
        options = CleanupRequest.model_validate(data)
        configured_minimum = float(current_app.config["ORPHAN_CLEANUP_MINIMUM_AGE_HOURS"])
        if options.remove_orphans and options.orphan_minimum_age_hours < configured_minimum:
            raise ValueError("The orphan minimum age is below the configured safety floor.")
        result = _repository().cleanup(options)
        return jsonify(result.model_dump(mode="json", by_alias=True))
    except (ValidationError, ValueError) as exc:
        return _validation_error(exc)
    except StorageUnavailableError as exc:
        return _storage_error(exc)


@bp.post("/api/image-sources")
def create_image_source() -> tuple[Response, int]:
    file = request.files.get("image") or request.files.get("input_file")
    if file is None or not file.filename:
        return jsonify(status="error", message="Select an image to upload."), 400
    unknown_fields = set(request.form) - {"seed"}
    if unknown_fields:
        return _validation_error(ValueError("Unknown upload fields."))
    original_name = secure_filename(file.filename)
    extension = _extension(original_name)
    if not original_name or extension not in IMAGE_EXTENSIONS:
        return jsonify(status="error", message="Unsupported image extension."), 400
    staged_path: Path | None = None
    try:
        options = ImageSourceOptions.model_validate(
            {"seed": request.form["seed"]} if "seed" in request.form else {}
        )
        staged_path = _repository().new_temporary_path(f".{extension}")
        file.save(staged_path)
        metadata = inspect_image(
            staged_path,
            extension,
            int(current_app.config["MAX_IMAGE_PIXELS"]),
        )
        seed = options.seed if options.seed is not None else secrets.randbelow(MAX_SEED + 1)
        source = _repository().create_source(
            staged_path=staged_path,
            extension=extension,
            original_name=original_name,
            width=metadata.width,
            height=metadata.height,
            image_format=metadata.image_format,
            mime_type=metadata.mime_type,
            seed=seed,
        )
    except (ValidationError, ValueError) as exc:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)
        return _validation_error(exc)
    except GlitchCraftError as exc:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)
        logger.info("Image source rejected: %s", exc)
        return jsonify(status="error", message=str(exc)), 400
    except (StorageUnavailableError, ManifestWriteError, AssetConflictError) as exc:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)
        return _storage_error(exc)
    except Exception:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)
        logger.exception("Unexpected image source upload failure")
        return jsonify(status="error", message="Image upload failed."), 500
    response = _source_json(source)
    response.pop("outputCount")
    response.pop("createdAt")
    response.pop("mimeType")
    return jsonify(response), 201


@bp.get("/api/image-sources")
def list_image_sources() -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters()
        return jsonify(sources=[_source_json(source) for source in _repository().list_sources()])
    except ValueError as exc:
        return _validation_error(exc)
    except StorageUnavailableError as exc:
        return _storage_error(exc)


@bp.get("/api/image-sources/<source_id>")
def get_image_source_metadata(source_id: str) -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters()
        return jsonify(_source_json(_repository().get_source(source_id)))
    except ValueError as exc:
        return _validation_error(exc)
    except (AssetNotFoundError, StorageUnavailableError) as exc:
        return _storage_error(exc)


@bp.get("/api/image-sources/<source_id>/original")
def serve_image_source(source_id: str) -> Response | tuple[Response, int]:
    try:
        with _repository().lease_source(source_id) as (source, path):
            response = send_file(
                path,
                mimetype=source.mime_type,
                as_attachment=False,
                conditional=False,
            )
            response.headers["Content-Disposition"] = "inline"
            return _no_store(response)
    except (AssetNotFoundError, StorageUnavailableError) as exc:
        return _storage_error(exc)


@bp.post("/api/image-sources/<source_id>/preview")
def preview_image_source(source_id: str) -> Response | tuple[Response, int]:
    try:
        image_request = _parse_image_request()
        with _repository().lease_source(source_id) as (_, path):
            png = _process_source(path, image_request.recipe)
        return _no_store(Response(png, mimetype="image/png"))
    except (AssetNotFoundError, StorageUnavailableError) as exc:
        return _storage_error(exc)
    except (ValidationError, ValueError) as exc:
        return _validation_error(exc)
    except GlitchCraftError:
        logger.exception("Image preview failed for source %s", source_id)
        return jsonify(status="error", message="Image preview failed."), 500
    except Exception:
        logger.exception("Unexpected image preview failure for source %s", source_id)
        return jsonify(status="error", message="Image preview failed."), 500


@bp.post("/api/image-sources/<source_id>/export")
def export_image_source(source_id: str) -> tuple[Response, int]:
    staged_path: Path | None = None
    try:
        image_request = _parse_image_request()
        with _repository().lease_source(source_id) as (source, source_path):
            frame = load_image_rgb(source_path)
            processed = apply_effect_stack(frame, image_request.recipe, frame_index=0)
            staged_path = _repository().new_temporary_path(".png")
            save_image_rgb(processed, staged_path)
            inspect_image(staged_path, "png", int(current_app.config["MAX_IMAGE_PIXELS"]))
            base_name = secure_filename(Path(source.original_name).stem) or "image"
            display_name = f"{base_name}-glitchcraft.png"
            output = _repository().create_output(
                staged_path=staged_path,
                source_id=source.id,
                file_name=display_name,
                recipe=image_request.recipe,
                width=source.width,
                height=source.height,
            )
    except (
        AssetNotFoundError,
        AssetConflictError,
        StorageUnavailableError,
        ManifestWriteError,
    ) as exc:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)
        return _storage_error(exc)
    except (ValidationError, ValueError) as exc:
        return _validation_error(exc)
    except GlitchCraftError:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)
        logger.exception("Image export failed for source %s", source_id)
        return jsonify(status="error", message="Image export failed."), 500
    except Exception:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)
        logger.exception("Unexpected image export failure for source %s", source_id)
        return jsonify(status="error", message="Image export failed."), 500
    return (
        jsonify(
            outputId=output.id,
            fileName=output.file_name,
            previewUrl=url_for("glitchcraft.serve_image_output", output_id=output.id),
            downloadUrl=url_for("glitchcraft.download_image_output", output_id=output.id),
        ),
        201,
    )


def _serve_output(output: ImageOutputRecord, path: Path, *, as_attachment: bool) -> Response:
    response = send_file(
        path,
        mimetype=output.mime_type,
        as_attachment=as_attachment,
        download_name=output.file_name if as_attachment else None,
        conditional=False,
    )
    if not as_attachment:
        response.headers["Content-Disposition"] = "inline"
    return _no_store(response)


@bp.get("/api/image-outputs/<output_id>")
def serve_image_output(output_id: str) -> Response | tuple[Response, int]:
    try:
        with _repository().lease_output(output_id) as (output, path):
            return _serve_output(output, path, as_attachment=False)
    except (AssetNotFoundError, StorageUnavailableError) as exc:
        return _storage_error(exc)


@bp.get("/api/image-outputs/<output_id>/download")
def download_image_output(output_id: str) -> Response | tuple[Response, int]:
    try:
        with _repository().lease_output(output_id) as (output, path):
            return _serve_output(output, path, as_attachment=True)
    except (AssetNotFoundError, StorageUnavailableError) as exc:
        return _storage_error(exc)


@bp.get("/api/image-outputs")
def list_image_outputs() -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters()
        return jsonify(outputs=[_output_json(output) for output in _repository().list_outputs()])
    except ValueError as exc:
        return _validation_error(exc)
    except StorageUnavailableError as exc:
        return _storage_error(exc)


@bp.get("/api/image-outputs/<output_id>/metadata")
def get_image_output_metadata(output_id: str) -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters()
        return jsonify(_output_json(_repository().get_output(output_id)))
    except ValueError as exc:
        return _validation_error(exc)
    except (AssetNotFoundError, StorageUnavailableError) as exc:
        return _storage_error(exc)


@bp.delete("/api/image-outputs/<output_id>")
def delete_image_output(output_id: str) -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters()
        _repository().delete_output(output_id)
        return jsonify(status="deleted", outputId=output_id)
    except ValueError as exc:
        return _validation_error(exc)
    except (
        AssetNotFoundError,
        AssetConflictError,
        StorageUnavailableError,
        ManifestWriteError,
    ) as exc:
        return _storage_error(exc)


@bp.delete("/api/image-sources/<source_id>")
def delete_image_source(source_id: str) -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters({"cascade"})
        raw_cascade = request.args.get("cascade", "false")
        if raw_cascade not in {"true", "false"}:
            raise ValueError("cascade must be true or false")
        deleted_outputs = _repository().delete_source(source_id, cascade=raw_cascade == "true")
        return jsonify(
            status="deleted",
            sourceId=source_id,
            deletedOutputs=deleted_outputs,
        )
    except ValueError as exc:
        return _validation_error(exc)
    except (
        AssetNotFoundError,
        AssetConflictError,
        StorageUnavailableError,
        ManifestWriteError,
    ) as exc:
        return _storage_error(exc)


@bp.post("/api/video-sources")
def create_video_source() -> tuple[Response, int]:
    upload = request.files.get("video")
    if upload is None or not upload.filename:
        return jsonify(status="error", message="A video file is required."), 400
    original_name = secure_filename(upload.filename)
    extension = _extension(original_name)
    mime_types = {
        "mp4": "video/mp4",
        "mov": "video/quicktime",
        "mkv": "video/x-matroska",
        "avi": "video/x-msvideo",
    }
    if not original_name or extension not in mime_types:
        return jsonify(status="error", message="Unsupported video file type."), 400
    staged_path: Path | None = None
    try:
        staged_path = _repository().new_temporary_path(f".{extension}")
        upload.save(staged_path)
        if staged_path.stat().st_size <= 0:
            raise ValueError("The uploaded video is empty.")
        metadata = probe_video(staged_path)
        compatible_containers = {"mp4", "mov"} if extension in {"mp4", "mov"} else {extension}
        if metadata.container not in compatible_containers:
            raise ValueError("The declared extension does not match the probed container.")
        if metadata.duration_seconds > float(current_app.config["MAX_VIDEO_DURATION_SECONDS"]):
            raise ValueError("The video duration exceeds the configured limit.")
        if metadata.width * metadata.height > int(current_app.config["MAX_VIDEO_PIXELS"]):
            raise ValueError("The video dimensions exceed the configured limit.")
        raw_seed = request.form.get("seed")
        seed = secrets.randbelow(MAX_SEED + 1) if raw_seed is None else int(raw_seed)
        if seed < 0 or seed > MAX_SEED:
            raise ValueError("The root seed is outside the supported range.")
        source = _repository().create_video_source(
            staged_path=staged_path,
            extension=extension,
            original_name=original_name,
            container=extension,
            mime_type=mime_types[extension],
            width=metadata.width,
            height=metadata.height,
            duration_seconds=metadata.duration_seconds,
            frame_rate=metadata.frame_rate,
            frame_count=metadata.frame_count,
            video_codec=metadata.video_codec,
            has_audio=metadata.has_audio,
            audio_codec=metadata.audio_codec,
            file_size=staged_path.stat().st_size,
            seed=seed,
            pixel_format=metadata.pixel_format,
        )
        staged_path = None
        return jsonify(_video_source_json(source)), 201
    except (ValidationError, ValueError) as exc:
        return _validation_error(exc)
    except ExternalToolError:
        logger.exception("Video admission tool is unavailable")
        return jsonify(status="error", message="Video admission is unavailable."), 503
    except GlitchCraftError:
        logger.exception("Video source inspection failed")
        return jsonify(status="error", message="The video could not be inspected."), 422
    except (StorageUnavailableError, ManifestWriteError) as exc:
        return _storage_error(exc)
    finally:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)


@bp.get("/api/video-sources")
def list_video_sources() -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters()
        return jsonify(
            sources=[_video_source_json(item) for item in _repository().list_video_sources()]
        )
    except (ValueError, StorageUnavailableError) as exc:
        if isinstance(exc, StorageUnavailableError):
            return _storage_error(exc)
        return _validation_error(exc)


@bp.get("/api/video-sources/<source_id>")
def get_video_source(source_id: str) -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters()
        return jsonify(_video_source_json(_repository().get_video_source(source_id)))
    except ValueError as exc:
        return _validation_error(exc)
    except (AssetNotFoundError, StorageUnavailableError) as exc:
        return _storage_error(exc)


@bp.route("/api/video-sources/<source_id>/original", methods=["GET", "HEAD"])
def serve_video_source(source_id: str) -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters()
    except ValueError as exc:
        return _validation_error(exc)
    lease = _repository().lease_video_source(source_id)
    try:
        source, path = lease.__enter__()
        response = stream_path(path, mime_type=source.mime_type, download_name=source.original_name)
        response.call_on_close(lambda: lease.__exit__(None, None, None))
        return response
    except (AssetNotFoundError, StorageUnavailableError) as exc:
        lease.__exit__(type(exc), exc, exc.__traceback__)
        return _storage_error(exc)


@bp.route("/api/video-sources/<source_id>/download", methods=["GET", "HEAD"])
def download_video_source(source_id: str) -> Response | tuple[Response, int]:
    response = serve_video_source(source_id)
    if isinstance(response, tuple):
        return response
    source = _repository().get_video_source(source_id)
    response.headers["Content-Disposition"] = f'attachment; filename="{source.original_name}"'
    return response


def _source_timeline(source: VideoSourceRecord) -> MediaTimelineContext:
    return MediaTimelineContext.from_source(
        frame_rate=source.frame_rate,
        duration_seconds=source.duration_seconds,
        total_frames=source.frame_count,
    )


@bp.post("/api/video-sources/<source_id>/preview")
def preview_video_source(source_id: str) -> Response | tuple[Response, int]:
    preview_path: Path | None = None
    try:
        payload = VideoPreviewRequest.model_validate(request.get_json(silent=True))
        source = _repository().get_video_source(source_id)
        if payload.timestamp_seconds >= source.duration_seconds:
            raise ValueError("The preview timestamp must be inside the video.")
        timeline = _source_timeline(source)
        active_effects: tuple[tuple[str, float], ...] = ()

        def capture_activation(
            _frame_index: int, activations: tuple[tuple[str, float], ...]
        ) -> None:
            nonlocal active_effects
            active_effects = activations

        preview_path = _repository().new_temporary_path(".png")
        with _repository().lease_video_source(source_id) as (_, path):
            frame_index = create_video_preview_at(
                path,
                preview_path,
                payload.recipe,
                timestamp_seconds=payload.timestamp_seconds,
                timeline_context=timeline,
                activation_hook=capture_activation,
            )
        response = Response(preview_path.read_bytes(), mimetype="image/png")
        response.headers["X-GlitchCraft-Frame-Index"] = str(frame_index)
        response.headers["X-GlitchCraft-Timestamp-Seconds"] = str(
            timeline.frame_seconds(frame_index)
        )
        response.headers["X-GlitchCraft-Active-Effect-Count"] = str(len(active_effects))
        response.headers["X-GlitchCraft-Active-Effect-Ids"] = ",".join(
            effect_id for effect_id, _ in active_effects
        )
        response.headers["X-GlitchCraft-Effective-Intensities"] = ",".join(
            f"{effect_id}:{intensity:.6f}" for effect_id, intensity in active_effects
        )
        return _no_store(response)
    except (ValidationError, ValueError) as exc:
        return _validation_error(exc)
    except (AssetNotFoundError, StorageUnavailableError) as exc:
        return _storage_error(exc)
    except GlitchCraftError:
        return jsonify(status="error", message="The preview frame could not be created."), 422
    finally:
        if preview_path is not None:
            preview_path.unlink(missing_ok=True)


@bp.post("/api/video-sources/<source_id>/preview-clips")
def create_motion_preview_clip(source_id: str) -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters()
        if not ffmpeg_available() or not ffprobe_available():
            raise ExternalToolError("Motion preview tools are unavailable.")
        payload = MotionPreviewClipRequest.model_validate(request.get_json(silent=True))
        manager = _motion_preview_manager()
        if payload.before_seconds + payload.after_seconds > manager.maximum_duration_seconds:
            raise ValueError(
                f"motion preview duration cannot exceed "
                f"{manager.maximum_duration_seconds:g} seconds"
            )
        source = _repository().get_video_source(source_id)
        window = normalize_motion_preview_window(payload, _source_timeline(source))
        submission = manager.submit(source, payload, window)
        response = jsonify(submission.snapshot.model_dump(mode="json", by_alias=True))
        return _no_store(response), 200 if submission.ready_cache_hit else 202
    except (ValidationError, ValueError) as exc:
        return _validation_error(exc)
    except QueueCapacityError as exc:
        return jsonify(status="error", message=str(exc)), 429
    except ExternalToolError as exc:
        return jsonify(status="error", message=str(exc)), 503
    except RuntimeError as exc:
        return jsonify(status="error", message=str(exc)), 503
    except (AssetNotFoundError, StorageUnavailableError) as exc:
        return _storage_error(exc)


@bp.get("/api/motion-preview-clips/<preview_clip_id>")
def get_motion_preview_clip(preview_clip_id: str) -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters()
        snapshot = _motion_preview_manager().get(preview_clip_id)
        return _no_store(jsonify(snapshot.model_dump(mode="json", by_alias=True)))
    except ValueError as exc:
        return _validation_error(exc)
    except LookupError as exc:
        return jsonify(status="error", message=str(exc)), 404


@bp.post("/api/motion-preview-clips/<preview_clip_id>/cancel")
def cancel_motion_preview_clip(preview_clip_id: str) -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters()
        snapshot = _motion_preview_manager().cancel(preview_clip_id)
        return _no_store(jsonify(snapshot.model_dump(mode="json", by_alias=True))), 202
    except LookupError as exc:
        return jsonify(status="error", message=str(exc)), 404
    except ValueError as exc:
        return jsonify(status="error", message=str(exc)), 409


@bp.delete("/api/motion-preview-clips/<preview_clip_id>")
def delete_motion_preview_clip(preview_clip_id: str) -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters()
        _motion_preview_manager().delete(preview_clip_id)
        return jsonify(status="deleted", previewClipId=preview_clip_id)
    except ValueError as exc:
        return _validation_error(exc)
    except LookupError as exc:
        return jsonify(status="error", message=str(exc)), 404


@bp.route(
    "/api/motion-preview-clips/<preview_clip_id>/media",
    methods=["GET", "HEAD"],
)
def serve_motion_preview_clip(preview_clip_id: str) -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters()
        snapshot = _motion_preview_manager().get(preview_clip_id)
    except ValueError as exc:
        return _validation_error(exc)
    except LookupError as exc:
        return jsonify(status="error", message=str(exc)), 404
    if snapshot.state != MotionPreviewState.READY:
        return jsonify(status="error", message="Motion preview media is not ready."), 409
    lease = _motion_preview_manager().lease_media(preview_clip_id)
    try:
        path = lease.__enter__()
        response = stream_path(
            path,
            mime_type="video/mp4",
            download_name=f"motion-preview-{preview_clip_id}.mp4",
        )
        response.headers["Cache-Control"] = "private, no-store, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.call_on_close(lambda: lease.__exit__(None, None, None))
        return response
    except LookupError as exc:
        lease.__exit__(type(exc), exc, exc.__traceback__)
        return jsonify(status="error", message=str(exc)), 404


@bp.post("/api/video-sources/<source_id>/effect-schedule")
def inspect_effect_schedule(source_id: str) -> Response | tuple[Response, int]:
    try:
        payload = EffectScheduleRequest.model_validate(request.get_json(silent=True))
        source = _repository().get_video_source(source_id)
        timeline = _source_timeline(source)
        compiled = compile_recipe(payload.recipe, timeline)
        effects_payload = []
        for plan in compiled.effects:
            visible = plan.events[:200]
            effects_payload.append(
                {
                    "effectId": plan.effect.id,
                    "type": plan.effect.type,
                    "mode": plan.effect.timing.mode,
                    "events": [
                        {
                            "eventIndex": event.event_index,
                            "startFrame": event.start_frame,
                            "endFrame": event.end_frame,
                            "startSeconds": timeline.frame_seconds(event.start_frame),
                            "endSeconds": timeline.frame_seconds(event.end_frame),
                            "durationFrames": event.duration_frames,
                            "identity": event.identity,
                        }
                        for event in visible
                    ],
                    "eventCount": len(plan.events),
                    "truncated": len(plan.events) > len(visible),
                }
            )
        return jsonify(
            sourceId=source.id,
            recipeVersion=2,
            frameRate=timeline.frame_rate_text,
            totalFrames=timeline.total_frames,
            durationSeconds=timeline.duration_seconds,
            effects=effects_payload,
        )
    except (ValidationError, ValueError) as exc:
        return _validation_error(exc)
    except (AssetNotFoundError, StorageUnavailableError) as exc:
        return _storage_error(exc)


@bp.post("/api/video-sources/<source_id>/jobs")
def create_video_job(source_id: str) -> tuple[Response, int]:
    try:
        if not ffmpeg_available() or not ffprobe_available():
            raise ExternalToolError("Video processing tools are unavailable.")
        payload = VideoJobRequest.model_validate(request.get_json(silent=True))
        source = _repository().get_video_source(source_id)
        recipe = payload.recipe
        if isinstance(payload.recipe, RecipeV2):
            recipe = compile_recipe(payload.recipe, _source_timeline(source)).recipe
        job = _repository().create_video_job(
            source_id=source_id,
            recipe=recipe,
            audio_mode=payload.audio_mode.value,
        )
        try:
            _video_manager().enqueue(job.id)
        except QueueCapacityError:
            _repository().update_video_job(
                job.id,
                state=VideoJobState.FAILED,
                phase=VideoJobPhase.FAILED,
                stage="failed",
                error_code="queue_full",
                error_message="The video processing queue is full.",
            )
            raise
        return jsonify(_video_job_json(job)), 202
    except (ValidationError, ValueError) as exc:
        return _validation_error(exc)
    except QueueCapacityError as exc:
        return jsonify(status="error", message=str(exc)), 429
    except ExternalToolError as exc:
        return jsonify(status="error", message=str(exc)), 503
    except (AssetNotFoundError, StorageUnavailableError, ManifestWriteError) as exc:
        return _storage_error(exc)


@bp.get("/api/video-jobs/<job_id>")
def get_video_job(job_id: str) -> Response | tuple[Response, int]:
    try:
        return jsonify(_video_job_json(_repository().get_video_job(job_id)))
    except (AssetNotFoundError, StorageUnavailableError) as exc:
        return _storage_error(exc)


@bp.get("/api/video-jobs")
def list_video_jobs() -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters({"state"})
        raw_state = request.args.get("state")
        state = VideoJobState(raw_state) if raw_state is not None else None
        jobs = _repository().list_video_jobs()
        if state is not None:
            jobs = [job for job in jobs if job.state == state]
        return jsonify(jobs=[_video_job_json(job, full_telemetry=False) for job in jobs])
    except ValueError as exc:
        return _validation_error(exc)
    except StorageUnavailableError as exc:
        return _storage_error(exc)


@bp.post("/api/video-jobs/<job_id>/cancel")
def cancel_video_job(job_id: str) -> Response | tuple[Response, int]:
    try:
        current = _repository().get_video_job(job_id)
        if current.state.terminal:
            return jsonify(status="error", message="The video job is already terminal."), 409
        _video_manager().cancel(job_id)
        return jsonify(_video_job_json(_repository().get_video_job(job_id))), 202
    except (AssetNotFoundError, StorageUnavailableError, ManifestWriteError) as exc:
        return _storage_error(exc)


@bp.delete("/api/video-jobs/<job_id>")
def delete_video_job(job_id: str) -> Response | tuple[Response, int]:
    try:
        _repository().delete_video_job(job_id)
        return jsonify(status="deleted", jobId=job_id)
    except (
        AssetNotFoundError,
        AssetConflictError,
        StorageUnavailableError,
        ManifestWriteError,
    ) as exc:
        return _storage_error(exc)


@bp.get("/api/video-outputs/<output_id>/metadata")
def get_video_output_metadata(output_id: str) -> Response | tuple[Response, int]:
    try:
        return jsonify(_video_output_json(_repository().get_video_output(output_id)))
    except (AssetNotFoundError, StorageUnavailableError) as exc:
        return _storage_error(exc)


@bp.get("/api/video-outputs")
def list_video_outputs() -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters()
        return jsonify(
            outputs=[_video_output_json(item) for item in _repository().list_video_outputs()]
        )
    except ValueError as exc:
        return _validation_error(exc)
    except StorageUnavailableError as exc:
        return _storage_error(exc)


@bp.delete("/api/video-outputs/<output_id>")
def delete_video_output(output_id: str) -> Response | tuple[Response, int]:
    try:
        _repository().delete_video_output(output_id)
        return jsonify(status="deleted", outputId=output_id)
    except (
        AssetNotFoundError,
        AssetConflictError,
        StorageUnavailableError,
        ManifestWriteError,
    ) as exc:
        return _storage_error(exc)


@bp.delete("/api/video-sources/<source_id>")
def delete_video_source(source_id: str) -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters({"cascade"})
        cascade = request.args.get("cascade", "false")
        if cascade not in {"true", "false"}:
            raise ValueError("cascade must be true or false")
        outputs, jobs = _repository().delete_video_source(source_id, cascade=cascade == "true")
        _motion_preview_manager().invalidate_source(source_id)
        return jsonify(
            status="deleted",
            sourceId=source_id,
            deletedOutputs=outputs,
            deletedJobs=jobs,
        )
    except ValueError as exc:
        return _validation_error(exc)
    except (
        AssetNotFoundError,
        AssetConflictError,
        StorageUnavailableError,
        ManifestWriteError,
    ) as exc:
        return _storage_error(exc)


@bp.route("/api/video-outputs/<output_id>", methods=["GET", "HEAD"])
def serve_video_output(output_id: str) -> Response | tuple[Response, int]:
    try:
        _reject_query_parameters()
    except ValueError as exc:
        return _validation_error(exc)
    lease = _repository().lease_video_output(output_id)
    try:
        output, path = lease.__enter__()
        response = stream_path(path, mime_type=output.mime_type, download_name=output.file_name)
        response.call_on_close(lambda: lease.__exit__(None, None, None))
        return response
    except (AssetNotFoundError, StorageUnavailableError) as exc:
        lease.__exit__(type(exc), exc, exc.__traceback__)
        return _storage_error(exc)


@bp.route("/api/video-outputs/<output_id>/download", methods=["GET", "HEAD"])
def download_video_output(output_id: str) -> Response | tuple[Response, int]:
    response = serve_video_output(output_id)
    if isinstance(response, tuple):
        return response
    output = _repository().get_video_output(output_id)
    response.headers["Content-Disposition"] = f'attachment; filename="{output.file_name}"'
    return response


# Deprecated compatibility surface. The active browser workflow uses opaque-ID APIs.
@bp.post("/upload_preview")
def upload_preview() -> tuple[Response, int]:
    file = request.files.get("input_file")
    if file is None:
        return jsonify(status="error", message="No file part."), 400
    if not file.filename:
        return jsonify(status="error", message="No selected file."), 400
    try:
        mode, parameters = _parse_form()
        input_filename, output_filename = _save_upload(file, mode)
        recipe = parameters.to_recipe()
        input_path = _folder("UPLOAD_FOLDER") / input_filename
        output_path = _folder("OUTPUT_FOLDER") / output_filename
        if mode == "image":
            _run_image(input_path, output_path, recipe)
            return (
                jsonify(
                    status="success",
                    preview_url=url_for("glitchcraft.download_file", filename=output_filename),
                    inline_preview_url=url_for(
                        "glitchcraft.serve_legacy_image", filename=output_filename
                    ),
                    download_url=url_for("glitchcraft.download_file", filename=output_filename),
                    seed=recipe.seed,
                ),
                200,
            )

        preview_filename = f"preview_{Path(output_filename).stem}.jpg"
        preview_path = _folder("PREVIEW_FOLDER") / preview_filename
        create_video_preview(input_path, preview_path, recipe)
        response = {
            "status": "success",
            "preview_image": url_for("static", filename=f"previews/{preview_filename}"),
            "input_file": input_filename,
            "output_file": output_filename,
            **parameters.response_fields(recipe.seed),
        }
        return jsonify(response), 200
    except (ValidationError, ValueError) as exc:
        return _validation_error(exc)
    except GlitchCraftError:
        logger.exception("Preview processing failed")
        return jsonify(status="error", message="Media processing failed."), 500


@bp.post("/process_video_async")
def process_video_async_route() -> tuple[Response, int]:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(status="error", message="A valid JSON object is required."), 400
    try:
        parameters = FullVideoRequest.model_validate(data)
        input_filename = _safe_filename(parameters.input_file)
        output_filename = _safe_filename(parameters.output_file)
        input_path = _folder("UPLOAD_FOLDER") / input_filename
        if not input_path.is_file() or _extension(input_filename) not in VIDEO_EXTENSIONS:
            raise ValueError("Input video does not exist.")
        if _extension(output_filename) not in VIDEO_EXTENSIONS:
            raise ValueError("Invalid output filename.")
        recipe = parameters.to_recipe()
    except (ValidationError, ValueError) as exc:
        return _validation_error(exc)

    task_id = uuid.uuid4().hex
    store = _task_store()
    store.create(task_id)
    thread = Thread(
        target=_video_worker,
        args=(
            store,
            task_id,
            input_path,
            _folder("OUTPUT_FOLDER") / output_filename,
            recipe,
        ),
        name=f"glitchcraft-{task_id[:8]}",
        daemon=True,
    )
    thread.start()
    return jsonify(task_id=task_id), 202


@bp.get("/progress/<task_id>")
def get_progress(task_id: str) -> tuple[Response, int] | Response:
    record = _task_store().get(task_id)
    if record is None:
        return jsonify(status="unknown"), 404
    return jsonify(record)


@bp.get("/download/<filename>")
def download_file(filename: str) -> Response:
    return send_from_directory(_folder("OUTPUT_FOLDER"), filename, as_attachment=True)


@bp.get("/image/<filename>")
def serve_legacy_image(filename: str) -> Response:
    return send_from_directory(_folder("OUTPUT_FOLDER"), filename, as_attachment=False)


@bp.get("/video/<filename>")
def serve_video(filename: str) -> Response | tuple[str, int]:
    file_path = _folder("OUTPUT_FOLDER") / filename
    if not file_path.is_file():
        return "File not found", 404
    range_header = request.headers.get("Range")
    if not range_header:
        return send_from_directory(
            _folder("OUTPUT_FOLDER"),
            filename,
            mimetype="video/mp4",
            as_attachment=False,
        )
    try:
        units, requested = range_header.split("=", 1)
        if units != "bytes":
            raise ValueError
        start_text, end_text = requested.split("-", 1)
        size = file_path.stat().st_size
        start = int(start_text) if start_text else 0
        end = int(end_text) if end_text else size - 1
        if start < 0 or start >= size or end < start:
            raise ValueError
        end = min(end, size - 1)
    except (ValueError, TypeError):
        return "Invalid range", 416
    with file_path.open("rb") as stream:
        stream.seek(start)
        data = stream.read(end - start + 1)
    response = Response(data, 206, mimetype="video/mp4")
    response.headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    response.headers["Accept-Ranges"] = "bytes"
    response.headers["Content-Length"] = str(len(data))
    return response

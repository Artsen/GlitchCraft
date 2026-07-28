"""Flask application factory."""

import os
from pathlib import Path
from typing import Any

from flask import Flask

from glitchcraft.jobs.manager import VideoJobManager
from glitchcraft.jobs.motion_preview import MotionPreviewClipManager
from glitchcraft.storage.repository import MediaAssetRepository
from glitchcraft.tasks import TaskStore
from glitchcraft.version import APP_VERSION, MANIFEST_SCHEMA_VERSION
from glitchcraft.web.routes import bp


def create_app(config: dict[str, Any] | None = None) -> Flask:
    project_root = Path(__file__).resolve().parent.parent
    data_root = Path(os.environ.get("GLITCHCRAFT_DATA_ROOT", project_root / "data"))
    app = Flask(
        __name__,
        template_folder=str(project_root / "templates"),
        static_folder=str(project_root / "static"),
    )
    app.config.from_mapping(
        APPLICATION_VERSION=APP_VERSION,
        DATA_ROOT=str(data_root),
        MANIFEST_PATH=os.environ.get("GLITCHCRAFT_MANIFEST_PATH", str(data_root / "manifest.json")),
        MANIFEST_SCHEMA_VERSION=MANIFEST_SCHEMA_VERSION,
        TEMPORARY_FOLDER=os.environ.get(
            "GLITCHCRAFT_TEMPORARY_FOLDER", str(data_root / "temporary")
        ),
        UPLOAD_FOLDER=os.environ.get("GLITCHCRAFT_UPLOAD_FOLDER", str(project_root / "uploads")),
        OUTPUT_FOLDER=os.environ.get("GLITCHCRAFT_OUTPUT_FOLDER", str(project_root / "outputs")),
        PREVIEW_FOLDER=os.environ.get(
            "GLITCHCRAFT_PREVIEW_FOLDER", str(project_root / "static" / "previews")
        ),
        MAX_CONTENT_LENGTH=1024 * 1024 * 1024,
        MAX_IMAGE_PIXELS=40_000_000,
        TEMPORARY_MAXIMUM_AGE=24 * 60 * 60,
        ORPHAN_CLEANUP_MINIMUM_AGE_HOURS=24,
        MAX_VIDEO_DURATION_SECONDS=60 * 60,
        MAX_VIDEO_PIXELS=3840 * 2160,
        VIDEO_JOB_QUEUE_CAPACITY=4,
        VIDEO_JOB_CONCURRENCY=1,
        VIDEO_JOB_MAX_ATTEMPTS=2,
        VIDEO_JOB_AUTOSTART=True,
        MOTION_PREVIEW_FOLDER=os.environ.get(
            "GLITCHCRAFT_MOTION_PREVIEW_FOLDER",
            str(data_root / "temporary" / "motion-preview-clips"),
        ),
        MOTION_PREVIEW_QUEUE_CAPACITY=3,
        MOTION_PREVIEW_CONCURRENCY=1,
        MOTION_PREVIEW_TTL_SECONDS=900,
        MOTION_PREVIEW_MAX_READY_CLIPS=8,
        MOTION_PREVIEW_MAX_CACHE_BYTES=536_870_912,
        MOTION_PREVIEW_MAX_DURATION_SECONDS=5,
        MOTION_PREVIEW_MAX_OUTPUT_WIDTH=960,
        MOTION_PREVIEW_MAX_OUTPUT_HEIGHT=720,
        MOTION_PREVIEW_MAX_OUTPUT_FPS=30,
        MOTION_PREVIEW_AUTOSTART=True,
    )
    if config:
        app.config.update(config)
    data_root = Path(app.config["DATA_ROOT"])
    if config and "DATA_ROOT" in config and "MANIFEST_PATH" not in config:
        app.config["MANIFEST_PATH"] = str(data_root / "manifest.json")
    if config and "DATA_ROOT" in config and "TEMPORARY_FOLDER" not in config:
        app.config["TEMPORARY_FOLDER"] = str(data_root / "temporary")
    if config and "DATA_ROOT" in config and "MOTION_PREVIEW_FOLDER" not in config:
        app.config["MOTION_PREVIEW_FOLDER"] = str(data_root / "temporary" / "motion-preview-clips")
    for key in (
        "UPLOAD_FOLDER",
        "OUTPUT_FOLDER",
        "PREVIEW_FOLDER",
        "TEMPORARY_FOLDER",
        "MOTION_PREVIEW_FOLDER",
    ):
        Path(app.config[key]).mkdir(parents=True, exist_ok=True)
    app.extensions["task_store"] = TaskStore()
    repository = MediaAssetRepository(
        data_root=data_root,
        manifest_path=Path(app.config["MANIFEST_PATH"]),
        temporary_folder=Path(app.config["TEMPORARY_FOLDER"]),
        temporary_maximum_age=float(app.config["TEMPORARY_MAXIMUM_AGE"]),
        video_job_maximum_attempts=int(app.config["VIDEO_JOB_MAX_ATTEMPTS"]),
    )
    app.extensions["media_repository"] = repository
    app.extensions["image_repository"] = repository
    manager = VideoJobManager(
        repository,
        capacity=int(app.config["VIDEO_JOB_QUEUE_CAPACITY"]),
        concurrency=int(app.config["VIDEO_JOB_CONCURRENCY"]),
    )
    app.extensions["video_job_manager"] = manager
    if app.config["VIDEO_JOB_AUTOSTART"] and not app.config.get("TESTING"):
        manager.start()
    preview_manager = MotionPreviewClipManager(
        repository,
        runtime_folder=Path(app.config["MOTION_PREVIEW_FOLDER"]),
        capacity=int(app.config["MOTION_PREVIEW_QUEUE_CAPACITY"]),
        concurrency=int(app.config["MOTION_PREVIEW_CONCURRENCY"]),
        ttl_seconds=float(app.config["MOTION_PREVIEW_TTL_SECONDS"]),
        maximum_ready_clips=int(app.config["MOTION_PREVIEW_MAX_READY_CLIPS"]),
        maximum_cache_bytes=int(app.config["MOTION_PREVIEW_MAX_CACHE_BYTES"]),
        maximum_duration_seconds=float(app.config["MOTION_PREVIEW_MAX_DURATION_SECONDS"]),
        maximum_output_width=int(app.config["MOTION_PREVIEW_MAX_OUTPUT_WIDTH"]),
        maximum_output_height=int(app.config["MOTION_PREVIEW_MAX_OUTPUT_HEIGHT"]),
        maximum_output_fps=int(app.config["MOTION_PREVIEW_MAX_OUTPUT_FPS"]),
    )
    app.extensions["motion_preview_manager"] = preview_manager
    if app.config["MOTION_PREVIEW_AUTOSTART"] and not app.config.get("TESTING"):
        preview_manager.start()
    app.register_blueprint(bp)
    return app

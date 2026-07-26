"""Legacy-compatible HTTP routes backed by typed contracts."""

from __future__ import annotations

import logging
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
    send_from_directory,
    url_for,
)
from pydantic import ValidationError
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from glitchcraft.contracts.effects import Recipe
from glitchcraft.contracts.legacy import FullVideoRequest, LegacyParameters, UploadMode
from glitchcraft.effects.engine import apply_effect_stack
from glitchcraft.errors import GlitchCraftError
from glitchcraft.media.ffmpeg import reencode_for_browser
from glitchcraft.media.image_io import load_image_rgb, save_image_rgb
from glitchcraft.media.video import create_video_preview, process_video
from glitchcraft.tasks import TaskStore

logger = logging.getLogger(__name__)
bp = Blueprint("glitchcraft", __name__)

IMAGE_EXTENSIONS = frozenset({"png", "jpg", "jpeg", "bmp", "tiff"})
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


def _video_worker(
    store: TaskStore,
    task_id: str,
    input_path: Path,
    output_path: Path,
    recipe: Recipe,
) -> None:
    try:

        def update_progress(done: int, total: int) -> None:
            percent = min(99, int((done / max(total, done)) * 100))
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

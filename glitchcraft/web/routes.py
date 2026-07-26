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

from glitchcraft.contracts.effects import MAX_SEED, Recipe
from glitchcraft.contracts.image_workflow import ImageRecipeRequest, ImageSourceOptions
from glitchcraft.contracts.legacy import FullVideoRequest, LegacyParameters, UploadMode
from glitchcraft.effects.engine import apply_effect_stack
from glitchcraft.errors import GlitchCraftError
from glitchcraft.image_assets import (
    ImageOutputRecord,
    ImageOutputStore,
    ImageSourceRecord,
    ImageSourceStore,
)
from glitchcraft.media.ffmpeg import reencode_for_browser
from glitchcraft.media.image_io import (
    SUPPORTED_IMAGE_FORMATS,
    encode_png,
    inspect_image,
    load_image_rgb,
    save_image_rgb,
)
from glitchcraft.media.video import create_video_preview, process_video
from glitchcraft.tasks import TaskStore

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


def _source_store() -> ImageSourceStore:
    return cast(ImageSourceStore, current_app.extensions["image_source_store"])


def _output_store() -> ImageOutputStore:
    return cast(ImageOutputStore, current_app.extensions["image_output_store"])


def _json_not_found(asset: str) -> tuple[Response, int]:
    return jsonify(status="error", message=f"Unknown or expired image {asset}."), 404


def _no_store(response: Response) -> Response:
    response.headers["Cache-Control"] = "no-store, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response


def _parse_image_request() -> ImageRecipeRequest:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("A valid JSON object is required.")
    return ImageRecipeRequest.model_validate(data)


def _process_source(record: ImageSourceRecord, recipe: Recipe) -> bytes:
    frame = load_image_rgb(record.path)
    return encode_png(apply_effect_stack(frame, recipe, frame_index=0))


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
    managed_path = _folder("UPLOAD_FOLDER") / f"image-source-{uuid.uuid4().hex}.{extension}"
    try:
        options = ImageSourceOptions.model_validate(
            {"seed": request.form["seed"]} if "seed" in request.form else {}
        )
        file.save(managed_path)
        metadata = inspect_image(
            managed_path,
            extension,
            int(current_app.config["MAX_IMAGE_PIXELS"]),
        )
        seed = options.seed if options.seed is not None else secrets.randbelow(MAX_SEED + 1)
        source = _source_store().create(
            path=managed_path,
            original_name=original_name,
            display_name=original_name,
            width=metadata.width,
            height=metadata.height,
            image_format=metadata.image_format,
            mime_type=metadata.mime_type,
            seed=seed,
        )
    except (ValidationError, ValueError) as exc:
        managed_path.unlink(missing_ok=True)
        return _validation_error(exc)
    except GlitchCraftError as exc:
        managed_path.unlink(missing_ok=True)
        logger.info("Image source rejected: %s", exc)
        return jsonify(status="error", message=str(exc)), 400
    except Exception:
        managed_path.unlink(missing_ok=True)
        logger.exception("Unexpected image source upload failure")
        return jsonify(status="error", message="Image upload failed."), 500
    return (
        jsonify(
            sourceId=source.id,
            originalName=source.original_name,
            width=source.width,
            height=source.height,
            format=source.image_format,
            originalUrl=url_for("glitchcraft.serve_image_source", source_id=source.id),
            seed=source.seed,
        ),
        201,
    )


@bp.get("/api/image-sources/<source_id>/original")
def serve_image_source(source_id: str) -> Response | tuple[Response, int]:
    try:
        with _source_store().lease(source_id) as source:
            response = send_file(
                source.path,
                mimetype=source.mime_type,
                as_attachment=False,
                conditional=False,
            )
            response.headers["Content-Disposition"] = "inline"
            return _no_store(response)
    except KeyError:
        return _json_not_found("source")


@bp.post("/api/image-sources/<source_id>/preview")
def preview_image_source(source_id: str) -> Response | tuple[Response, int]:
    try:
        image_request = _parse_image_request()
        with _source_store().lease(source_id) as source:
            png = _process_source(source, image_request.recipe)
        return _no_store(Response(png, mimetype="image/png"))
    except KeyError:
        return _json_not_found("source")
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
    output_path: Path | None = None
    try:
        image_request = _parse_image_request()
        with _source_store().lease(source_id) as source:
            frame = load_image_rgb(source.path)
            processed = apply_effect_stack(frame, image_request.recipe, frame_index=0)
            output_path = _folder("OUTPUT_FOLDER") / f"image-output-{uuid.uuid4().hex}.png"
            save_image_rgb(processed, output_path)
            base_name = secure_filename(Path(source.display_name).stem) or "image"
            display_name = f"{base_name}-glitchcraft.png"
            output = _output_store().create(
                path=output_path,
                source_id=source.id,
                display_name=display_name,
                recipe_json=image_request.recipe.model_dump_json(by_alias=True),
                seed=image_request.recipe.seed,
                width=source.width,
                height=source.height,
            )
    except KeyError:
        return _json_not_found("source")
    except (ValidationError, ValueError) as exc:
        return _validation_error(exc)
    except GlitchCraftError:
        if output_path is not None:
            output_path.unlink(missing_ok=True)
        logger.exception("Image export failed for source %s", source_id)
        return jsonify(status="error", message="Image export failed."), 500
    except Exception:
        if output_path is not None:
            output_path.unlink(missing_ok=True)
        logger.exception("Unexpected image export failure for source %s", source_id)
        return jsonify(status="error", message="Image export failed."), 500
    return (
        jsonify(
            outputId=output.id,
            fileName=output.display_name,
            previewUrl=url_for("glitchcraft.serve_image_output", output_id=output.id),
            downloadUrl=url_for("glitchcraft.download_image_output", output_id=output.id),
        ),
        201,
    )


def _serve_output(output: ImageOutputRecord, *, as_attachment: bool) -> Response:
    response = send_file(
        output.path,
        mimetype=output.mime_type,
        as_attachment=as_attachment,
        download_name=output.display_name if as_attachment else None,
        conditional=False,
    )
    if not as_attachment:
        response.headers["Content-Disposition"] = "inline"
    return _no_store(response)


@bp.get("/api/image-outputs/<output_id>")
def serve_image_output(output_id: str) -> Response | tuple[Response, int]:
    try:
        with _output_store().lease(output_id) as output:
            return _serve_output(output, as_attachment=False)
    except KeyError:
        return _json_not_found("output")


@bp.get("/api/image-outputs/<output_id>/download")
def download_image_output(output_id: str) -> Response | tuple[Response, int]:
    try:
        with _output_store().lease(output_id) as output:
            return _serve_output(output, as_attachment=True)
    except KeyError:
        return _json_not_found("output")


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

from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from glitchcraft.jobs.telemetry import FrameProgressSnapshot
from glitchcraft.tasks import TaskStore


def png_file() -> BytesIO:
    stream = BytesIO()
    Image.new("RGB", (6, 5), (20, 90, 200)).save(stream, "PNG")
    stream.seek(0)
    return stream


def valid_video_json() -> dict:
    return {
        "input_file": "source.mp4",
        "output_file": "result.mp4",
        "seed": 123,
    }


def test_index_loads_without_scheduler(client) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert b"GlitchCraft" in response.data


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({}, b"No file part"),
        ({"input_file": (BytesIO(), "")}, b"No selected file"),
    ],
)
def test_upload_requires_file(client, data: dict, message: bytes) -> None:
    response = client.post("/upload_preview", data=data)
    assert response.status_code == 400
    assert message in response.data


@pytest.mark.parametrize(
    "data",
    [
        {"mode": "other", "input_file": (png_file(), "test.png")},
        {
            "mode": "image",
            "amount": "not-a-number",
            "input_file": (png_file(), "test.png"),
        },
        {
            "mode": "image",
            "surprise": "yes",
            "input_file": (png_file(), "test.png"),
        },
        {"mode": "image", "input_file": (png_file(), "test.exe")},
    ],
)
def test_upload_validation_returns_controlled_400(client, data: dict) -> None:
    response = client.post("/upload_preview", data=data, content_type="multipart/form-data")
    assert response.status_code == 400
    assert response.json["status"] == "error"


def test_successful_image_flow_generates_seed_and_output(client, app) -> None:
    response = client.post(
        "/upload_preview",
        data={
            "mode": "image",
            "amount": "0",
            "input_file": (png_file(), "test.png"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert response.json["status"] == "success"
    assert isinstance(response.json["seed"], int)
    assert response.json["inline_preview_url"].startswith("/image/")
    assert response.json["download_url"] == response.json["preview_url"]
    download = client.get(response.json["preview_url"])
    assert download.status_code == 200
    assert client.get(response.json["inline_preview_url"]).status_code == 200
    assert list(Path(app.config["OUTPUT_FOLDER"]).glob("*.png"))


def test_supplied_seed_is_used_exactly(client) -> None:
    response = client.post(
        "/upload_preview",
        data={
            "mode": "image",
            "seed": "987654",
            "input_file": (png_file(), "test.png"),
        },
        content_type="multipart/form-data",
    )
    assert response.json["seed"] == 987654


def test_video_preview_propagates_seed(client, monkeypatch) -> None:
    def preview(_input, path, _recipe):
        path.write_bytes(b"preview")

    monkeypatch.setattr("glitchcraft.web.routes.create_video_preview", preview)
    response = client.post(
        "/upload_preview",
        data={
            "mode": "video",
            "seed": "555",
            "input_file": (BytesIO(b"video"), "test.mp4"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert response.json["seed"] == 555
    assert response.json["input_file"].endswith("_test.mp4")


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {"input_file": "x.mp4", "output_file": "y.mp4", "unknown": True},
        {"input_file": "../x.mp4", "output_file": "y.mp4"},
        {"input_file": "missing.mp4", "output_file": "y.mp4"},
    ],
)
def test_full_processing_rejects_bad_json(client, payload) -> None:
    response = client.post("/process_video_async", json=payload)
    assert response.status_code == 400
    assert response.json["status"] == "error"


def test_full_processing_rejects_invalid_output_extension(client, app) -> None:
    Path(app.config["UPLOAD_FOLDER"], "source.mp4").write_bytes(b"video")
    payload = valid_video_json() | {"output_file": "result.txt"}
    response = client.post("/process_video_async", json=payload)
    assert response.status_code == 400
    assert response.json["status"] == "error"


def test_storage_cleanup_defaults_and_staged_image_validation(client, monkeypatch) -> None:
    assert client.post("/api/storage/cleanup").status_code == 200
    monkeypatch.setattr(
        "glitchcraft.web.routes.inspect_image",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("invalid image")),
    )
    response = client.post(
        "/api/image-sources",
        data={"image": (png_file(), "test.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400


class ImmediateThread:
    def __init__(self, target, args, **_kwargs):
        self.target = target
        self.args = args

    def start(self):
        self.target(*self.args)


def test_worker_failure_reports_failed_without_fake_result(client, app, monkeypatch) -> None:
    Path(app.config["UPLOAD_FOLDER"], "source.mp4").write_bytes(b"video")
    monkeypatch.setattr("glitchcraft.web.routes.Thread", ImmediateThread)

    def fail(*_args, **_kwargs):
        raise RuntimeError("private failure")

    monkeypatch.setattr("glitchcraft.web.routes.process_video", fail)
    response = client.post("/process_video_async", json=valid_video_json())
    assert response.status_code == 202
    progress = client.get(f"/progress/{response.json['task_id']}")
    assert progress.json["status"] == "failed"
    assert progress.json["result"] is None
    assert progress.json["message"] == "Video processing failed."


def test_worker_success_reports_completed(client, app, monkeypatch) -> None:
    Path(app.config["UPLOAD_FOLDER"], "source.mp4").write_bytes(b"video")
    monkeypatch.setattr("glitchcraft.web.routes.Thread", ImmediateThread)

    def process(_input, output, _recipe, hook):
        output.write_bytes(b"processed")
        hook(
            FrameProgressSnapshot(
                frames_processed=1,
                total_frames=1,
                current_frame_index=0,
                source_frame_rate=30,
                processed_duration_seconds=1 / 30,
            )
        )

    monkeypatch.setattr("glitchcraft.web.routes.process_video", process)
    monkeypatch.setattr("glitchcraft.web.routes.reencode_for_browser", lambda _path: None)
    response = client.post("/process_video_async", json=valid_video_json())
    progress = client.get(f"/progress/{response.json['task_id']}")
    assert progress.json == {
        "status": "completed",
        "result": "result.mp4",
        "progress": 100,
    }


def test_missing_task_and_video(client) -> None:
    assert client.get("/progress/missing").status_code == 404
    assert client.get("/video/missing.mp4").status_code == 404


def test_video_full_and_range_responses(client, app) -> None:
    Path(app.config["OUTPUT_FOLDER"], "result.mp4").write_bytes(b"0123456789")
    assert client.get("/video/result.mp4").status_code == 200
    partial = client.get("/video/result.mp4", headers={"Range": "bytes=2-5"})
    assert partial.status_code == 206
    assert partial.data == b"2345"
    assert partial.headers["Content-Range"] == "bytes 2-5/10"
    assert client.get("/video/result.mp4", headers={"Range": "items=1-2"}).status_code == 416
    assert client.get("/video/result.mp4", headers={"Range": "bytes=20-30"}).status_code == 416


def test_task_store_returns_copies() -> None:
    store = TaskStore()
    store.create("one")
    record = store.get("one")
    assert record is not None
    record["status"] = "failed"
    assert store.get("one")["status"] == "processing"

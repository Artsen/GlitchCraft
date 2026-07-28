from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from glitchcraft.storage.repository import MediaAssetRepository


def add_video(app, *, duration: float = 10, frames: int = 300):
    repository: MediaAssetRepository = app.extensions["media_repository"]
    staged = repository.new_temporary_path(".mp4")
    staged.write_bytes(b"source-video")
    return repository.create_video_source(
        staged_path=staged,
        extension="mp4",
        original_name="timeline.mp4",
        container="mp4",
        mime_type="video/mp4",
        width=16,
        height=12,
        duration_seconds=duration,
        frame_rate="30/1",
        frame_count=frames,
        video_codec="h264",
        has_audio=False,
        audio_codec=None,
        file_size=12,
        seed=123,
        pixel_format="yuv420p",
    )


def temporal_recipe(*, timing: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "schemaVersion": 2,
        "seed": 123,
        "effects": [
            {
                "id": "glitch",
                "type": "horizontal_glitch",
                "enabled": True,
                "intensity": 0.8,
                "parameters": {"count": 6, "shift": 80},
                "timing": timing
                or {
                    "mode": "events",
                    "events": [{"startSeconds": 1, "durationFrames": 12}],
                },
                "envelope": {"attackFrames": 1, "releaseFrames": 5, "curve": "easeOut"},
                "variation": {
                    "layout": {"mode": "perEvent"},
                    "offset": {"mode": "smooth", "periodFrames": 6},
                },
            }
        ],
    }


def test_effect_metadata_and_runtime_contract_are_exposed(client) -> None:
    response = client.get("/api/effects")
    assert response.status_code == 200
    payload = response.json
    assert payload["recipeSchemaVersion"] == 2
    assert payload["supportedRecipeSchemaVersions"] == [1, 2]
    horizontal = next(
        effect for effect in payload["effects"] if effect["type"] == "horizontal_glitch"
    )
    assert horizontal["naturalVideoDefaults"]["timing"]["mode"] == "sporadic"
    assert horizontal["variationChannels"]["layout"]["default"]["mode"] == "perEvent"
    assert "smooth" in horizontal["variationChannels"]["offset"]["supportedModes"]

    metadata = client.get("/metadata").json
    assert metadata["supportedRecipeSchemaVersions"] == [1, 2]
    assert metadata["temporalEffects"]["timingModes"] == [
        "continuous",
        "range",
        "sporadic",
        "events",
    ]
    capabilities = {
        item["slug"]: item for item in client.get("/api/capabilities").json["capabilities"]
    }
    assert capabilities["temporal-effect-modulation"]["exists"]
    assert capabilities["deterministic-effect-schedules"]["exists"]


def test_schedule_endpoint_is_bounded_and_rejects_legacy(client, app) -> None:
    source = add_video(app)
    response = client.post(
        f"/api/video-sources/{source.id}/effect-schedule",
        json={"recipe": temporal_recipe()},
    )
    assert response.status_code == 200
    payload = response.json
    assert payload["frameRate"] == "30/1"
    assert payload["totalFrames"] == 300
    effect = payload["effects"][0]
    assert effect["eventCount"] == 1
    assert effect["events"][0] == {
        "eventIndex": 0,
        "startFrame": 30,
        "endFrame": 42,
        "startSeconds": 1.0,
        "endSeconds": 1.4,
        "durationFrames": 12,
        "identity": effect["events"][0]["identity"],
    }
    assert not effect["truncated"]
    assert (
        client.post(
            f"/api/video-sources/{source.id}/effect-schedule",
            json={"recipe": {"schemaVersion": 1, "seed": 1, "effects": []}},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/video-sources/missing/effect-schedule", json={"recipe": temporal_recipe()}
        ).status_code
        == 404
    )


def test_preview_reports_actual_frame_and_active_effects(
    client, app, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = add_video(app)

    def preview(
        _source_path: Path,
        preview_path: Path,
        _recipe: object,
        *,
        timestamp_seconds: float,
        timeline_context: object,
        activation_hook: Any,
    ) -> int:
        assert timestamp_seconds == 1.1
        assert timeline_context is not None
        preview_path.write_bytes(b"png")
        activation_hook(33, (("glitch", 0.75),))
        return 33

    monkeypatch.setattr("glitchcraft.web.routes.create_video_preview_at", preview)
    response = client.post(
        f"/api/video-sources/{source.id}/preview",
        json={"recipe": temporal_recipe(), "timestampSeconds": 1.1},
    )
    assert response.status_code == 200
    assert response.headers["X-GlitchCraft-Frame-Index"] == "33"
    assert response.headers["X-GlitchCraft-Timestamp-Seconds"] == "1.1"
    assert response.headers["X-GlitchCraft-Active-Effect-Count"] == "1"
    assert response.headers["X-GlitchCraft-Active-Effect-Ids"] == "glitch"
    assert response.headers["X-GlitchCraft-Effective-Intensities"] == "glitch:0.750000"


def test_job_validation_compiles_before_persistence(
    client, app, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = add_video(app)
    monkeypatch.setattr("glitchcraft.web.routes.ffmpeg_available", lambda: True)
    monkeypatch.setattr("glitchcraft.web.routes.ffprobe_available", lambda: True)
    invalid = temporal_recipe(timing={"mode": "range", "startSeconds": 20, "endSeconds": 21})
    response = client.post(
        f"/api/video-sources/{source.id}/jobs",
        json={"recipe": invalid, "audioMode": "remove"},
    )
    assert response.status_code == 400
    repository: MediaAssetRepository = app.extensions["media_repository"]
    assert repository.list_video_jobs() == []

    manager = app.extensions["video_job_manager"]
    monkeypatch.setattr(manager, "enqueue", lambda _job_id: None)
    response = client.post(
        f"/api/video-sources/{source.id}/jobs",
        json={"recipe": temporal_recipe(), "audioMode": "remove"},
    )
    assert response.status_code == 202
    assert response.json["recipeVersion"] == 2
    stored = repository.get_video_job(response.json["jobId"])
    assert stored.recipe.schema_version == 2
    assert stored.recipe.effects[0].timing.mode == "events"

    defaults_response = client.post(
        f"/api/video-sources/{source.id}/jobs",
        json={
            "recipe": {
                "schemaVersion": 2,
                "seed": 123,
                "effects": [
                    {
                        "id": "natural",
                        "type": "horizontal_glitch",
                        "parameters": {"count": 6, "shift": 80},
                    }
                ],
            },
            "audioMode": "remove",
        },
    )
    assert defaults_response.status_code == 202
    canonical = repository.get_video_job(defaults_response.json["jobId"]).recipe
    assert canonical.effects[0].timing.mode == "sporadic"
    assert canonical.effects[0].variation["layout"].mode == "perEvent"

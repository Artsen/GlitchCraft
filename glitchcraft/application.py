"""Flask application factory."""

from pathlib import Path
from typing import Any

from flask import Flask

from glitchcraft.tasks import TaskStore
from glitchcraft.web.routes import bp


def create_app(config: dict[str, Any] | None = None) -> Flask:
    project_root = Path(__file__).resolve().parent.parent
    app = Flask(
        __name__,
        template_folder=str(project_root / "templates"),
        static_folder=str(project_root / "static"),
    )
    app.config.from_mapping(
        UPLOAD_FOLDER=str(project_root / "uploads"),
        OUTPUT_FOLDER=str(project_root / "outputs"),
        PREVIEW_FOLDER=str(project_root / "static" / "previews"),
        MAX_CONTENT_LENGTH=1024 * 1024 * 1024,
    )
    if config:
        app.config.update(config)
    for key in ("UPLOAD_FOLDER", "OUTPUT_FOLDER", "PREVIEW_FOLDER"):
        Path(app.config[key]).mkdir(parents=True, exist_ok=True)
    app.extensions["task_store"] = TaskStore()
    app.register_blueprint(bp)
    return app

"""Local GlitchCraft development launcher."""

import atexit
from pathlib import Path

from glitchcraft import create_app
from glitchcraft.cleanup import CleanupScheduler
from glitchcraft.image_assets import ImageOutputStore, ImageSourceStore

app = create_app()
source_store: ImageSourceStore = app.extensions["image_source_store"]
output_store: ImageOutputStore = app.extensions["image_output_store"]


def cleanup_image_records() -> None:
    source_store.cleanup_expired()
    output_store.cleanup_expired()


def protected_image_paths() -> set[Path]:
    return source_store.known_paths() | output_store.known_paths()


cleanup = CleanupScheduler(
    (Path(app.config[key]) for key in ("UPLOAD_FOLDER", "OUTPUT_FOLDER", "PREVIEW_FOLDER")),
    protected_paths=protected_image_paths,
    before_cleanup=cleanup_image_records,
)

if __name__ == "__main__":
    cleanup.start()
    atexit.register(cleanup.stop)
    app.run(debug=False)

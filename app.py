"""Local GlitchCraft development launcher."""

import atexit
from pathlib import Path

from glitchcraft import create_app
from glitchcraft.cleanup import CleanupScheduler

app = create_app()


cleanup = CleanupScheduler(
    (Path(app.config[key]) for key in ("UPLOAD_FOLDER", "OUTPUT_FOLDER", "PREVIEW_FOLDER")),
)

if __name__ == "__main__":
    cleanup.start()
    atexit.register(cleanup.stop)
    atexit.register(app.extensions["video_job_manager"].shutdown)
    atexit.register(app.extensions["motion_preview_manager"].shutdown)
    app.run(debug=False)

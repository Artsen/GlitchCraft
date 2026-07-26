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
    app.run(debug=False)

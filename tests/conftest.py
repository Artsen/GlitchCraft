from pathlib import Path

import numpy as np
import pytest

from glitchcraft.application import create_app


@pytest.fixture
def frame() -> np.ndarray:
    values = np.arange(8 * 9 * 3, dtype=np.uint8)
    return values.reshape(8, 9, 3)


@pytest.fixture
def app(tmp_path: Path):
    application = create_app(
        {
            "TESTING": True,
            "UPLOAD_FOLDER": str(tmp_path / "uploads"),
            "OUTPUT_FOLDER": str(tmp_path / "outputs"),
            "PREVIEW_FOLDER": str(tmp_path / "previews"),
            "DATA_ROOT": str(tmp_path / "data"),
            "MANIFEST_PATH": str(tmp_path / "data" / "manifest.json"),
            "TEMPORARY_FOLDER": str(tmp_path / "data" / "temporary"),
        }
    )
    return application


@pytest.fixture
def client(app):
    return app.test_client()

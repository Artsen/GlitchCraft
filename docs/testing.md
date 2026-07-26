# Testing and validation

Create a Python 3.11 or newer environment and install the exact development
dependency set:

```powershell
python -m pip install -r requirements-dev.txt
python check.py
```

`check.py` runs Ruff formatting, Ruff lint, strict Mypy, Pytest with statement and
branch coverage, and lightweight repository consistency checks. Coverage must be
at least 95% for the `glitchcraft` package.

Focused suites can be run with:

```powershell
python -m pytest tests/test_effects.py tests/test_randomness.py
python -m pytest tests/test_contracts.py
python -m pytest tests/test_routes.py
python -m pytest tests/test_media.py
python -m pytest tests/test_image_assets.py tests/test_image_workflow.py
python -m pytest tests/test_storage_manifest.py tests/test_service_contract.py
python -m pytest tests/test_video_workflow.py
```

Tests use synthetic NumPy frames and temporary directories. The narrowly marked
FFmpeg integration test is skipped with an explicit reason when FFmpeg is not
available. Pure engine tests never require FFmpeg, Node, Docker, or a browser.

## Browser workflow

Install the locked Node dependencies and Chromium once, then run the separate
Playwright workflow:

```powershell
npm ci
npx playwright install chromium
npm run test:browser
```

The browser suite starts the Flask application and generates its image fixture
in memory. It checks inline original/result rendering, no preview navigation,
debounced newest-result behavior, explicit export/download, reset, keyboard
operation, responsive containment at 320/768/1024/desktop widths, and axe results
with no serious or critical violations. GitHub Actions keeps this browser job
separate from the fast Python quality job.

Storage and video tests cover strict path and manifest validation, v1-to-v2
migration, atomic replacement,
backup recovery, dual-manifest failure, concurrent thread mutations, restart-safe
IDs, reconciliation, deletion rollback, cleanup, and public response redaction.
Every application fixture overrides the data root, manifest, temporary folder,
and legacy media locations with test-owned temporary directories.
The video suite also covers FFprobe translation, finalizer cancellation,
persistent job transitions/recovery, queue bounds, timestamp previews, and full,
closed, open-ended, suffix, HEAD, and unsatisfiable byte-range responses.

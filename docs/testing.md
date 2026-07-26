# Testing and validation

Create a Python 3.11 or newer environment and install the exact development
dependency set:

```powershell
python -m pip install -r requirements-dev.txt
python check.py
```

`check.py` runs Ruff formatting, Ruff lint, strict Mypy, Pytest with statement and
branch coverage, and lightweight repository consistency checks. Coverage must be
at least 85% for the `glitchcraft` package.

Focused suites can be run with:

```powershell
python -m pytest tests/test_effects.py tests/test_randomness.py
python -m pytest tests/test_contracts.py
python -m pytest tests/test_routes.py
python -m pytest tests/test_media.py
```

Tests use synthetic NumPy frames and temporary directories. The narrowly marked
FFmpeg integration test is skipped with an explicit reason when FFmpeg is not
available. Pure engine tests never require FFmpeg, Node, Docker, or a browser.

"""Run the complete local quality baseline with one command."""

import json
import subprocess
import sys
from pathlib import Path

from glitchcraft.service_contract import CAPABILITY_SLUGS
from glitchcraft.version import APP_ID, APP_VERSION


def run(label: str, command: list[str]) -> None:
    print(f"\n==> {label}", flush=True)
    result = subprocess.run(command, check=False)
    if result.returncode:
        raise SystemExit(result.returncode)


def repository_consistency() -> None:
    required = [
        Path("pyproject.toml"),
        Path("glitchcraft/contracts/effects.py"),
        Path("glitchcraft/effects/registry.py"),
        Path("docs/effect-engine.md"),
        Path("docs/image-workflow.md"),
        Path("docs/storage.md"),
        Path("docs/recovery.md"),
        Path("docs/service-contract.md"),
        Path("docs/motion-preview-clips.md"),
        Path("glitchcraft/contracts/motion_preview.py"),
        Path("glitchcraft/jobs/motion_preview.py"),
        Path("glitchcraft/storage/contracts.py"),
        Path("glitchcraft/storage/repository.py"),
        Path("glitchcraft/version.py"),
        Path("static/app.js"),
        Path("static/app-manifest.json"),
        Path("static/glitchcraft-mark.svg"),
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit(f"Missing required repository files: {', '.join(missing)}")
    manifest = json.loads(Path("static/app-manifest.json").read_text(encoding="utf-8"))
    if manifest.get("id") != APP_ID or manifest.get("version") != APP_VERSION:
        raise SystemExit("Static application identity does not match the Python runtime.")
    if tuple(manifest.get("capabilities", ())) != CAPABILITY_SLUGS:
        raise SystemExit("Static capability slugs do not match the runtime contract.")


def main() -> None:
    python = sys.executable
    run("Ruff format", [python, "-m", "ruff", "format", "--check", "."])
    run("Ruff lint", [python, "-m", "ruff", "check", "."])
    run("Mypy", [python, "-m", "mypy", "glitchcraft"])
    run("Pytest and coverage", [python, "-m", "pytest"])
    print("\n==> Repository consistency", flush=True)
    repository_consistency()
    print("\nAll checks passed.", flush=True)


if __name__ == "__main__":
    main()

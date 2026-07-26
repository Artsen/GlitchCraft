"""Run the complete local quality baseline with one command."""

import subprocess
import sys
from pathlib import Path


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
        Path("static/app.js"),
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit(f"Missing required repository files: {', '.join(missing)}")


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

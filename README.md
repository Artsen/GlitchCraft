# GlitchCraft

GlitchCraft is a local Flask prototype for reproducible glitch, noise, pixel,
scan, distortion, and signal treatments for images and video.

![App preview](./glitchcraft-ss01.png)

The current interface is the original Flask/jQuery workflow. The backend now uses
a typed, deterministic RGB effect engine so the same recipe and seed produce the
same frame output across runs and processes.

## Requirements

- Python 3.11 or newer
- FFmpeg on `PATH` for browser-compatible video re-encoding

FFmpeg is not required for effect-engine unit tests.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

## Run

```powershell
python app.py
```

Open <http://127.0.0.1:5000>. The default port and existing routes are preserved.
Uploaded and generated files are temporary and ignored by Git.

## Validate

```powershell
python check.py
git diff --check
```

The validation command runs formatting, lint, strict type checking, tests,
statement and branch coverage, and repository consistency checks.

## Architecture

- [Architecture](docs/architecture.md)
- [Effect engine](docs/effect-engine.md)
- [Testing](docs/testing.md)
- [Product direction](docs/product-direction.md)

The internal recipe contract supports a schema version, root seed, ordered effect
instances, stable IDs, enabled states, and strict effect-specific parameters.
User-facing recipe import/export and seed controls are intentionally deferred.

Task state remains in memory with no cancellation, bounded queue, or restart
recovery. Storage remains temporary and path-oriented, audio handling is
unchanged, and true geometric distortion/datamoshing are not implemented.

## License

GlitchCraft is available under the terms in [LICENSE.md](LICENSE.md).

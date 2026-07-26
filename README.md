# GlitchCraft

GlitchCraft is a local Flask prototype for reproducible glitch, noise, pixel,
scan, distortion, and signal treatments for images and video.

![App preview](./glitchcraft-ss01.png)

The current interface is a transitional Flask/jQuery workspace. Images upload
once, keep their original visible, update a deterministic processed preview as
controls change, and create a downloadable PNG only when explicitly exported.
Video remains on the legacy preview and background-processing path.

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

### Image workflow

- Upload PNG, JPEG, BMP, or TIFF content up to 40 million pixels.
- Compare the original and processed image inline.
- Adjust controls to request a debounced preview without re-uploading.
- Reuse the same recipe and seed for preview and full-resolution export.
- Choose **Export PNG**, then explicitly download the managed result.

Automatic previews return temporary PNG bytes and do not create output files.
Sources and exported outputs use opaque, in-memory identity and expire from
temporary storage. Their IDs do not survive an application restart.

## Validate

```powershell
python check.py
git diff --check
npm run test:browser
```

The validation command runs formatting, lint, strict type checking, tests,
statement and branch coverage, and repository consistency checks.

## Architecture

- [Architecture](docs/architecture.md)
- [Effect engine](docs/effect-engine.md)
- [Image workflow and API](docs/image-workflow.md)
- [Testing](docs/testing.md)
- [Product direction](docs/product-direction.md)

The internal recipe contract supports a schema version, root seed, ordered effect
instances, stable IDs, enabled states, and strict effect-specific parameters.
User-facing recipe import/export and seed controls are intentionally deferred.

Task, image-source, and output identity remain in memory with no cancellation,
bounded queue, library, or restart recovery. Storage remains temporary, video
and audio behavior are unchanged, and true geometric distortion/datamoshing are
not implemented. jQuery remains the one CDN dependency for the legacy video
path; Bootstrap and Google Fonts are no longer used.

## License

GlitchCraft is available under the terms in [LICENSE.md](LICENSE.md).

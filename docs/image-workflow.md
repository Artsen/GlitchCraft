# Source-aware image workflow

The transitional Flask/jQuery interface now treats image work as a local,
interactive workspace:

1. Upload a supported static image once.
2. Keep the original visible.
3. Build one version 1 recipe from the controls.
4. Request debounced inline previews as controls change.
5. Compare original and processed frames.
6. Export a PNG only after an explicit user action.

Automatic previews return lossless PNG bytes directly. They do not create output
files. Export runs the same full-resolution source, recipe, seed, frame index, and
`apply_effect_stack` engine, then creates one temporary managed PNG.

Preview currently processes the full-resolution image. A future workspace may
introduce a bounded preview representation without changing export semantics.

## Identity and lifecycle

`ImageSourceStore` and `ImageOutputStore` issue unpredictable opaque identifiers.
Browser requests contain those IDs rather than server paths or managed
filenames. The stores are thread-safe and remain in memory. Records protect their
files from generic cleanup while active and expire after 24 hours by default.
Missing files and expired IDs become controlled 404 responses.

Sources and outputs are not persistent across application restart. This is
temporary local storage, not a project library.

Uploads are extension-checked before writing, decoded with Pillow, restricted to
PNG, JPEG, BMP, or TIFF, limited to 40 million pixels, and guarded against
decompression-bomb conditions. Animated or mismatched content is rejected.

## API

- `POST /api/image-sources` — multipart source upload; returns metadata, seed,
  opaque source ID, and inline original URL.
- `GET /api/image-sources/<id>/original` — inline original with `no-store`.
- `POST /api/image-sources/<id>/preview` — strict `{ "recipe": ... }` JSON;
  returns inline PNG bytes without creating an output.
- `POST /api/image-sources/<id>/export` — the same strict recipe; returns an
  opaque output ID, display filename, inline URL, and download URL.
- `GET /api/image-outputs/<id>` — inline exported PNG.
- `GET /api/image-outputs/<id>/download` — the same PNG as an attachment.

The legacy routes remain, and video preview/processing continues through the
legacy path.

## Transitional frontend

The image-side script owns explicit source, seed, recipe, request, preview,
export, and error state. A 175 ms debounce limits slider requests. An
`AbortController` cancels prior requests, a monotonically increasing revision
rejects late results, and replaced object URLs are revoked.

jQuery remains CDN-hosted for the legacy video path. Bootstrap and Google Fonts
have been removed; the image workspace uses a system font stack and repository
CSS. The planned family-aligned React workspace and final jQuery removal remain
future work.

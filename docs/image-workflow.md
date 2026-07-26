# Source-aware image workflow

The transitional Flask/JavaScript interface treats image work as a local,
interactive workspace:

1. Upload a supported static image once.
2. Keep the original visible.
3. Build one version 1 recipe from the controls.
4. Request debounced inline previews as controls change.
5. Compare original and processed frames.
6. Export a PNG only after an explicit user action.

Automatic previews return lossless PNG bytes directly and never create output
records or permanent files. Export runs the same full-resolution source, recipe,
seed, frame index, and `apply_effect_stack` engine, then creates one persistent
managed PNG and exact Recipe v1 snapshot. Preview currently processes the
full-resolution image.

## Identity and lifecycle

`ImageAssetRepository` issues unpredictable opaque identifiers. Browser requests
contain those IDs rather than server paths or managed filenames. A
schema-version-2 manifest persists records and output recipe snapshots. Sources
and outputs survive restart with the same data root and remain until explicit
deletion. Age cleanup never removes manifest-referenced image files.

Uploads are extension-checked before installation, decoded with Pillow,
restricted to PNG, JPEG, BMP, or TIFF, limited to 40 million pixels, and guarded
against decompression-bomb conditions. Animated or mismatched content is
rejected.

## API

- `POST /api/image-sources` — multipart source upload.
- `GET /api/image-sources` and `GET /api/image-sources/<id>` — source library
  listing and metadata.
- `GET /api/image-sources/<id>/original` — inline original with `no-store`.
- `POST /api/image-sources/<id>/preview` — strict recipe request and inline PNG.
- `POST /api/image-sources/<id>/export` — explicit persistent PNG export.
- `GET /api/image-outputs` and `GET /api/image-outputs/<id>/metadata` — output
  listing, links, source availability, and recipe snapshots.
- `GET /api/image-outputs/<id>` — inline exported PNG.
- `GET /api/image-outputs/<id>/download` — the same PNG as an attachment.
- `DELETE /api/image-outputs/<id>` — explicit output deletion.
- `DELETE /api/image-sources/<id>?cascade=true` — source deletion with optional
  dependent-output deletion.

The legacy routes remain, and video preview/processing continues through the
temporary legacy path. There is no visible library interface in this PR.

## Transitional frontend

The image-side script retains explicit source, seed, recipe, request, preview,
export, and error state. A 175 ms debounce limits slider requests. An
`AbortController` cancels prior requests, a monotonically increasing revision
rejects late results, and replaced object URLs are revoked.

The legacy video endpoints remain for compatibility, but the current interface
uses dependency-free browser APIs. A family-aligned React workspace and visible
library remain future work.

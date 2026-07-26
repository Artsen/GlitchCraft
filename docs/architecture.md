# Architecture

GlitchCraft is currently a local Flask prototype with a deterministic processing
core. `app.py` is only a development launcher. `glitchcraft.application.create_app`
constructs the application without starting servers, cleanup threads, schedulers,
or background work during import.

The package boundaries are:

- `contracts`: strict recipe and legacy-request validation.
- `effects`: metadata, isolated randomness, operations, and ordered execution.
- `media`: Pillow/OpenCV color boundaries, file I/O, and FFmpeg invocation.
- `web`: compatibility routes and request-to-recipe translation.
- `tasks`: the temporary thread-safe in-memory task store.
- `image_assets`: opaque, thread-safe identity and leases for temporary image
  sources and explicit outputs.
- `cleanup`: launcher-owned expiration of temporary local files.

All processing is local. The application currently trusts the local operator and
does not provide authentication, content isolation, persistent source identity,
or a hardened multi-user deployment model.

Task and image identity state are process-local. A restart loses status, source
IDs, and output IDs. There is no bounded queue, cancellation, recovery,
persistent library, or database. These limitations are intentional in the
current transitional application.

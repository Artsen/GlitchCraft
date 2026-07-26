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
- `cleanup`: launcher-owned expiration of temporary local files.

All processing is local. The application currently trusts the local operator and
does not provide authentication, content isolation, persistent source identity,
or a hardened multi-user deployment model.

Task state is process-local. A restart loses status, and there is no bounded queue,
cancellation, recovery, or persistence. These limitations are intentional in this
foundation PR.

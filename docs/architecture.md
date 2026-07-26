# Architecture

GlitchCraft is a local Flask application with a deterministic processing core.
`app.py` is only a development launcher. `glitchcraft.application.create_app`
constructs the application without starting servers, cleanup threads,
schedulers, or background work during import.

The package boundaries are:

- `contracts`: strict recipe and legacy-request validation.
- `effects`: metadata, isolated randomness, operations, and ordered execution.
- `media`: Pillow/OpenCV color boundaries, file I/O, and FFmpeg invocation.
- `web`: compatibility routes and request-to-recipe translation.
- `tasks`: the temporary thread-safe in-memory video task store.
- `storage`: strict manifest contracts, atomic persistence, path ownership,
  leases, reconciliation, deletion, metrics, and cleanup for image assets.
- `service_contract`: static capability slugs and runtime availability metadata.
- `cleanup`: launcher-owned expiration of temporary legacy media files.

All processing is local. The application trusts the local operator and does not
provide authentication, content isolation, or a hardened multi-user deployment
model. Metadata is redacted and broad CORS is not enabled.

Image sources and explicit outputs live in a versioned managed library and retain
opaque identity across restarts. Manifest mutations are serialized by a process
reentrant lock; multiple writer processes sharing a data root are not supported.

Video task and asset identity remains process-local. A restart loses video job
status, and there is no bounded queue, cancellation, or persistent video library.
The current Flask process serves the interface and API together on port 5000. A
future 5175/4200 frontend/API split is a plan, not current behavior.

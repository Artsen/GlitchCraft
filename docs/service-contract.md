# Craft service contract

GlitchCraft exposes a local discovery and operations contract compatible with a
future Craft application dashboard:

- `GET /app-manifest.json` — static identity, version, truthful port-5000
  defaults, endpoint links, and stable capability slugs.
- `GET /metadata` — request-derived runtime addresses, schema versions, format
  and effect metadata, links, and library counts.
- `GET /health` — lightweight process/route liveness only.
- `GET /ready` — `ready`, `degraded`, or `not_ready` operational checks.
- `GET /api/capabilities` — implemented versus currently available image/video
  capabilities and optional FFmpeg/FFprobe status.
- `GET /api/storage` — redacted persistent-storage counts, bytes, writability,
  free space when available, and reconciliation state.

Health does not write storage, mutate the manifest, or invoke FFmpeg. Readiness
is `not_ready` for core manifest or image-storage failure. Missing FFmpeg or FFprobe,
backup recovery, or reported orphans produce `degraded` while image work remains
available. An empty healthy library is `ready`.

The canonical application version is `glitchcraft.version.APP_VERSION`; tests
prevent drift with the static manifest. The provisional SVG mark is discovery
support, not final brand identity.

## Trust model

The service has no authentication and is intended for loopback use only. It
should not be exposed directly to the public internet. User media, manifest
records, and recipes remain local. Metadata is redacted. No analytics, cloud
processing, external media service, or broad CORS policy is added.

The current Flask application serves both web and API traffic at
`http://127.0.0.1:5000`. Ports 5175 and 4200 describe a possible future
frontend/API split and are not advertised as running services. There is no
dashboard remote control or application launch contract in this version.

Persistent storage covers image/video sources, explicit outputs, and video job
state. Readiness reports queue capacity, worker concurrency, manifest migration
or reconciliation state, and both required video tools. Saved recipe management,
WVO handoff, authentication, and a visible library interface are deferred.

Application version 0.3.1 advertises video-job contract v2 and the
`video-render-telemetry` capability. `/metadata` publishes supported phase
codes, the client-polling model, a four-Hz runtime update target, FFmpeg
program-progress support, and redacted queue totals. The capability is available
only when persistent video processing and its manager are available. Discovery
never exposes sample buffers, thread names, executable paths, or raw process
output.

The current recipe schema is 2 and supported recipe schemas are `[1, 2]`.
Manifest and storage schemas remain 2. `GET /api/effects` returns registry-owned
temporal defaults, envelope support, intensity scaling, and named variation
channels. `POST /api/video-sources/{sourceId}/effect-schedule` accepts Recipe v2
and returns a bounded redacted schedule. Preview responses expose only safe
actual-frame and active-effect headers.

Temporal capability slugs are `temporal-effect-modulation`,
`deterministic-effect-schedules`, `effect-envelopes`, and
`coherent-effect-variation`. Metadata lists continuous, range, sporadic, and
events timing; all five envelope curves; and per-frame, per-event, and smooth
variation. It does not claim feedback, optical flow, datamoshing, keyframes, or
timeline editing.
# Progressive-control endpoints

- `POST /api/effects/resolve-basic` resolves strict Basic contract v1 without media or writes.
- `POST /api/effects/infer-basic` reports exact, approximate, or custom ownership.
- `GET /api/effects` includes registry-owned Basic profile version 1 metadata.
- `/metadata` reports the versions, endpoints, supported effects, range 0–100, and Advanced
  customization availability.

Stable capability slugs are `progressive-effect-controls`, `basic-effect-intensity`,
`effect-burst-range`, and `effect-pattern-regeneration`.

# Motion-preview discovery

Application version 0.4.0 adds motion-preview contract v1 and capability slugs
`motion-preview-clips`, `cancellable-motion-previews`, and
`ephemeral-preview-cache`. `/metadata` reports strict duration, output
profile, cache, queue, and endpoint bounds. `/ready` reports the preview manager
independently; a full preview queue does not make image work globally degraded.
Tool absence makes the capability unavailable without changing its implemented
status.

Motion-preview status and media are runtime-only and use `no-store`. Discovery
does not expose cache keys, local paths, process output, or worker identities.
See [motion-preview-clips.md](motion-preview-clips.md) for the endpoint and
lifecycle contract.

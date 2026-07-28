# Architecture

GlitchCraft is a local Flask application with a deterministic processing core.
`app.py` is only a development launcher. `glitchcraft.application.create_app`
constructs the application without starting servers, cleanup threads,
schedulers, or background work during import.

The package boundaries are:

- `contracts`: strict recipe and legacy-request validation.
- `effects`: metadata, isolated randomness, operations, and ordered execution.
- `media`: Pillow/OpenCV boundaries plus strict FFprobe and cancellable FFmpeg adapters.
- `jobs`: bounded worker coordination backed by persistent video job records.
- `web`: compatibility routes and request-to-recipe translation.
- `tasks`: deprecated in-memory compatibility state for legacy video routes.
- `storage`: strict manifest contracts, atomic persistence, path ownership,
  leases, reconciliation, deletion, metrics, and cleanup for media and video jobs.
- `service_contract`: static capability slugs and runtime availability metadata.
- `cleanup`: launcher-owned expiration of temporary legacy media files.

All processing is local. The application trusts the local operator and does not
provide authentication, content isolation, or a hardened multi-user deployment
model. Metadata is redacted and broad CORS is not enabled.

Image sources and explicit outputs live in a versioned managed library and retain
opaque identity across restarts. Manifest mutations are serialized by a process
reentrant lock; multiple writer processes sharing a data root are not supported.

Video source, output, and job identity persists. The factory constructs a bounded
worker manager; import itself does not start work, and test configurations can
disable autostart. Processing and muxing poll persisted cancellation state.
The current Flask process serves the interface and API together on port 5000. A
future 5175/4200 frontend/API split is a plan, not current behavior.

Runtime render telemetry belongs to the worker manager, not the repository. A
bounded store holds caller-independent snapshots under a short lock, retains
only recent speed samples, derives elapsed time from an injectable monotonic
clock, and publishes UTC timestamps. Frame callbacks may be frequent, but the
runtime view is limited to about four updates per second and manifest progress
remains coarse.

Durable job milestones record only meaningful phase transitions. Terminal
timing summaries survive restart; rolling speed and ETA restart as unknown.
FFmpeg stdout carries structured program progress while a separate reader drains
bounded stderr. The polling UI owns one timer and one request, rejects obsolete
job revisions, and stops on terminal or reset states.

Recipe v2 adds a separate temporal path without changing Recipe v1 execution.
The strict contract is canonicalized with registry-owned video defaults, then a
`MediaTimelineContext` and immutable `CompiledRecipe` are built once. Each
effect plan stores bounded sorted intervals and supports binary-search
activation. Preview, schedule inspection, full processing, and restart
recompilation use this same compiler.

Scheduling owns activation and envelope intensity. A typed execution context
owns named deterministic random channels. Operations own visual transformation
and centralized parameter scaling. This separation keeps routes and the video
loop free of effect-specific timing rules. Smooth variation derives random
anchors on demand and is independent of processing order; no mutable global RNG
or previous-frame buffer exists.
# Progressive control resolution

The progressive layer is upstream of Recipe v2 validation and temporal compilation:
strict Basic contract → registry profile → canonical Recipe v2 effect fragment. Reverse
inference is pure and bounded to 101 candidates. Neither path decodes media or adds render
overhead. UI ownership and disclosure state are deliberately outside persisted contracts.

# Focused workspace state

The focused editor is a Jinja shell enhanced by dependency-free JavaScript. Existing effect
cards stay inside the upload form so Recipe v1/v2 serialization does not change. In video
mode the cards are mounted in the inspector and non-selected cards are both hidden and
inert; in image mode they return to the existing effect grid and temporal controls are
hidden. This transitional DOM move preserves per-effect values without duplicate IDs.

Selection, mobile view, and disclosure state are client-only. Effect enablement is distinct
from selection and feeds the existing Recipe v2 `enabled` field. Metadata loads once on
startup, resolver requests are isolated per effect, and selection causes no API traffic.
Preview and schedule controllers retain their existing revision guards. A failed preview
keeps the previous object URL until a successful replacement is available.

# Runtime motion-preview boundary

Motion-preview clips are a separate runtime-only job domain. The factory owns a
bounded `MotionPreviewClipManager`, but package import starts no worker. Its
queue, active work, terminal snapshots, TTL/LRU cache, media leases, and H.264
files are outside the persistent repository and manifest. Recipe v2 compiles
once against the complete source timeline; verified seeking and absolute
source-frame indexes preserve equivalence with still preview and full
rendering. Shutdown cancels work and deletes every preview artifact.

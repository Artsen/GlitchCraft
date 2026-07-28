# Motion-preview clips

GlitchCraft 0.4.0 adds short, silent motion previews without turning previews
into persistent outputs or full renders. Still preview remains the default. A
user explicitly switches to Motion, chooses a before/after window, and selects
Preview motion or Update motion.

## Contract and exact timeline

`POST /api/video-sources/{sourceId}/preview-clips` accepts strict motion-preview
contract v1:

- `contractVersion` must be `1`;
- `recipe` may be Recipe v1 or Recipe v2;
- `timestampSeconds` is a finite nonnegative anchor;
- `beforeSeconds` defaults to `1` and `afterSeconds` defaults to `2`;
- their combined duration is from `0.5` through `5` seconds; and
- unknown keys, client paths, output settings, and audio settings are rejected.

The source window is derived on the full source timeline. Its inclusive start is
`floor((anchor - before) × source rate)` and its exclusive end is
`ceil((anchor + after) × source rate)`, clipped at source boundaries without
shifting the other edge. At least two source frames must remain.

Recipe v2 is compiled once against the complete source timeline. Frames are
decoded and effects are evaluated with absolute source-frame indexes, before
downscaling. This makes the clip agree with still preview and full processing
for activation, envelopes, seeded schedules, and named variation. Recipe v1
also receives the absolute source-frame index.

Seeking is verified by frame position. A decoder that lands early is advanced
one frame at a time; one that lands late is retried from bounded earlier
positions. GlitchCraft fails with `inexact_seek` if it cannot prove alignment.
OpenCV can normalize variable-frame-rate media, so frame-exact behavior is
defined against the probed rational timeline and decoded frame order, not every
container presentation timestamp.

## Bounded output profile

Preview intermediates use source frame rate and contain only the selected
frames. The final MP4 is H.264, `yuv420p`, fast-start, and has no audio. Output
is never upscaled, preserves aspect ratio, uses even dimensions, fits within
960 × 720, and is capped at 30 fps. Verification rejects empty, oversized,
wrong-codec, wrong-pixel-format, audio-bearing, over-rate, over-dimension, or
materially wrong-duration results.

The API exposes status separately from media:

- `GET /api/motion-preview-clips/{clipId}` returns redacted state and telemetry;
- `POST /api/motion-preview-clips/{clipId}/cancel` requests cancellation;
- `DELETE /api/motion-preview-clips/{clipId}` cancels and forgets it; and
- `GET` or `HEAD /api/motion-preview-clips/{clipId}/media` streams ready MP4,
  including one bounded byte range.

Status and media responses use `Cache-Control: no-store`. Public responses do
not expose filesystem paths, executable details, stderr, thread names, or cache
keys.

## Runtime lifecycle and cache

The lifecycle is:

`queued → preparing → processing → finalizing → verifying → ready`

`failed`, `canceled`, and `expired` are terminal. Cancellation is polled during
seek, every processed frame, and FFmpeg finalization. Creating the same
canonical source/recipe/window/profile request deduplicates active work and
reuses a ready entry.

All clip state and bytes are runtime-only under
`temporary/motion-preview-clips`. They never enter `manifest.json`, never create
an output record, and are requested for deletion on application shutdown.
Unleased files are removed immediately; an active streaming lease removes its
file when the response closes, with the next startup as the final cleanup
boundary after an abrupt exit. Construction removes abandoned files from a
previous process. The cache defaults to 15-minute TTL, eight ready entries, and
512 MiB. Ready entries are LRU-evicted by count or bytes. Streaming leases defer
deletion until the response closes. Deleting a source invalidates its queued,
active, and ready previews.

The manager defaults to one worker and a three-item waiting queue. This is a
separate bounded coordinator from persistent rendering; on a small local
machine, a preview and full render may still compete for CPU and disk. Increasing
preview concurrency is supported as an operator setting but is not an automatic
resource scheduler.

## Interface behavior

Motion creation is explicit—timestamp, window, seed, recipe, or source edits
only mark an existing clip stale. The previous ready clip remains playable
while an update runs or fails. Effect selection, inspector disclosure, and
responsive navigation do not mark it stale or make network requests.

The player is muted, looping, inline, and uses native controls. Queued through
verifying phases show concise progress; Cancel is available only while active.
Ready, stale, failed, canceled, and playback-error states remain visible as text
and do not rely on color. Polling has one request and one timer, uses bounded
backoff, aborts obsolete revisions, and stops for terminal states or reset.

Audio preview, persistent preview history, WebSockets, arbitrary clip export,
hardware encoding, presentation-timestamp remapping, shared CPU admission with
full jobs, and a draggable timeline remain deferred.

Full renders remain authoritative. Motion previews are lower-resolution review
artifacts, do not survive restart, do not preserve audio, and never become
library outputs. Current operations are independent decoded-frame effects.
Future stateful feedback, echo, trails, or optical-flow operations would require
a separately specified preroll/state-warmup contract before a mid-source clip
could claim the same equivalence. Timeline editing and codec datamoshing remain
separate deferred domains.

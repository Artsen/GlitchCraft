# Video job lifecycle

Persistent video jobs move only through:

`queued → preparing → processing → muxing → completed`

Cancellation or a controlled failure may terminate any nonterminal stage.
Terminal jobs are `completed`, `failed`, and `canceled`. The default manager has
one daemon worker, four queued-job slots, and two attempts. Queue saturation
returns HTTP 429. Progress is stage-based and manifest writes are throttled
rather than performed for every frame.

Queued cancellation becomes terminal without processing. Active frame work
checks between frames; muxing polls FFmpeg and terminates, then kills it after a
timeout when necessary. Only terminal job history can be deleted, and deleting
history does not delete its output.

After restart, queued work is requeued. Interrupted work increments its attempt,
sets `recoveredAfterRestart`, removes partial temporary artifacts through the
temporary-job lifecycle, and requeues below the attempt limit. Missing source
media and exhausted attempts produce controlled failures. A completed output
and job are committed in one manifest mutation.

## Render telemetry contract v2

Application 0.2.1 introduced the more precise phase
codes: `waiting`, `preparing_source`, `applying_effects`,
`finalizing_output`, `verifying_output`, `saving_output`, `completed`,
`failed`, and `canceled`.

The individual job endpoint includes a stable `telemetry` object. It reports
queue position, jobs ahead, active/concurrent workers, enabled effect types,
frame counters, recent and average processing speed, elapsed time, estimated
remaining time, normalized FFmpeg progress, output bytes, attempt, and recovery
status. Unknown values are `null`; frame totals, FPS, ETA, and FFmpeg fields are
never fabricated. ETA is approximate and unavailable until enough timing data
exists.

High-frequency values live in a lock-protected runtime store. Elapsed
calculations use a monotonic clock, public timestamps use UTC, recent-speed
samples are bounded, and publication is throttled to at most about four updates
per second. Queue positions are runtime-only and do not rewrite queued records.

The manifest remains schema v2. Jobs created before 0.2.1 load with safe
defaults. Only bounded phase milestones, coarse frame progress, and a terminal
timing summary are durable. FFmpeg finalization uses program-progress output and
separately drains bounded diagnostics. Unknown keys and malformed optional
values are ignored; neither diagnostics nor reader-thread details enter the API.

Jobs accept and persist Recipe v1 or Recipe v2 while the video-job contract
remains v2. Recipe v2 is compiled once after source metadata is available;
inactive effects are skipped without changing frame telemetry or cancellation.
Restarted jobs rebuild the same plan from their persisted recipe and source
timeline. Compiled intervals and random state are not manifest data.

The concise telemetry phrase continues counting enabled instances, not active
effects on one scheduled frame. Event-level changes do not create milestones or
manifest writes. Individual job and output metadata expose `recipeVersion` so
clients can distinguish legacy-continuous work from temporal work.

## Runtime motion-preview lifecycle

Motion previews do not use persistent video-job records. Their independent
bounded lifecycle is `queued → preparing → processing → finalizing → verifying
→ ready`, with `failed`, `canceled`, and `expired` terminal states. The default
coordinator has one worker and three waiting slots. Active requests deduplicate
by a canonical source/recipe/window/profile key; ready requests additionally
become cache hits.

Cancellation is cooperative during exact seek and frame processing and
terminates FFmpeg during finalization. Shutdown cancels all work and deletes all
ready outputs. This independent coordinator guarantees bounded preview work but
does not claim global CPU fairness with a simultaneous persistent render.

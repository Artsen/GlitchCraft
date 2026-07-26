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

# Persistent video workflow

`POST /api/video-sources` accepts MP4, MOV, MKV, or AVI once. FFprobe validates
the first video stream, optional first audio stream, dimensions, duration, frame
rate, codecs, pixel format, and rotation before the source is persisted.
Configured duration and pixel limits are then applied.

`POST /api/video-sources/{sourceId}/preview` accepts a Recipe v1 and
`timestampSeconds`, seeks to that time, and returns temporary PNG bytes. The
frame index participates in deterministic seeded effects.

`POST /api/video-sources/{sourceId}/jobs` creates a persistent queued job with
`audioMode` set to `preserve` or `remove`. A bounded worker processes frames into
an intermediate, then FFmpeg creates H.264/yuv420p/faststart MP4. Preserved audio
uses the source's first audio stream and AAC at 192 kbps. The worker polls
cancellation between frames and while FFmpeg runs. Clients poll
`GET /api/video-jobs/{jobId}` or cancel with
`POST /api/video-jobs/{jobId}/cancel`.

The interface polls detailed telemetry instead of showing only a generic
percentage. Its concise line distinguishes waiting, preparation, applying the
complete enabled effect stack to each frame, finalizing MP4, verification,
transactional saving, and completion. A semantic “Processing details”
disclosure contains source, recipe, ordered enabled effects, queue, timing,
attempt, restart, audio, and output-profile information.

Frame totals may be unavailable for unusual media. FFmpeg builds also vary in
which progress fields they emit, so missing values remain unknown. ETA is an
estimate and remains unavailable early or while work is stalled. Telemetry is
polling-based; GlitchCraft does not use WebSockets or server-sent events.
Screen readers hear phase changes, meaningful progress thresholds, periodic
long-running updates, and terminal results rather than every frame. A previous
valid output stays visible while a new render is pending.

Completed metadata is available at
`GET /api/video-outputs/{outputId}/metadata`. The output resource supports GET,
HEAD, and one byte range: closed (`bytes=0-99`), open-ended (`bytes=100-`), or
suffix (`bytes=-100`). Multiple or unsatisfiable ranges return 416 with the
complete size. Streaming uses bounded 64 KiB reads and holds the repository
lease until the response closes.

The older `/upload_preview`, `/process_video_async`, `/progress/{taskId}`, and
filename-oriented serving routes remain deprecated compatibility endpoints.
The current browser UI uses only the persistent APIs above.

OpenCV processes at the probed rate and may normalize variable-frame-rate input
to constant frame rate. Only the first audio stream is preserved. Subtitles,
chapters, attachments, multiple audio tracks, and hardware encoding are not
preserved or implemented. Detailed delivery optimization remains the
responsibility of Web Video Optimizer.

Video mode now builds Recipe v2 from `/api/effects` registry metadata. The effects rail
separates enablement from selection. The selected inspector remains available for disabled
effects and exposes Basic, Appearance, and Advanced controls. Advanced timing disclosures
expose continuous,
range, and sporadic modes, bounds, frequency, duration, cooldown, attack,
release, curve, maximum intensity, and supported variation choices. Image mode
continues to build Recipe v1.

Schedule and preview requests are debounced independently, abort obsolete
requests, and reject stale revisions. The schedule summary shows bounded event
locations. Preview headers report the actual rationally selected frame and
active effects. Moving the timestamp never changes the root seed or schedule,
and the previous valid still remains visible while its replacement loads.
Manual events are supported by the API contract but do not yet have a full
editor.

The preview is now the visual center of the focused workspace. Empty, loading, ready, and
recoverable error states keep the shell geometry stable. Timestamp and active-effect
feedback remain adjacent to the media, and the previous valid frame is retained while a
new frame loads or fails. Schedule inspection, pattern regeneration, audio choice,
processing, cancellation, progress, and completed output are grouped in the render dock.
# Basic video controls

Enabled video effects show Basic Intensity, burst bounds, and a resolved summary before a
semantic Advanced disclosure. Advanced edits become Custom until explicitly reset.
Regenerating changes the shared root seed, not the source or effect fields. Schedule and
still-preview requests remain abortable and revision guarded; the previous valid preview
and schedule remain visible while replacements arrive. Jump-to-next uses inspected events
and does not change the seed or schedule.

# Still and motion preview

The media card has explicit Still and Motion roles. Still remains the default
and retains the existing debounced single-frame workflow. Motion uses a bounded
before/after window and starts only when the user selects Preview motion or
Update motion. It submits a strict runtime-only clip request, polls redacted
status, and plays the ready silent MP4 directly.

Recipe, timestamp, window, seed, and source changes mark the clip stale without
implicit processing; the previous ready clip remains available. See
[motion-preview-clips.md](motion-preview-clips.md) for frame conversion,
seeking, output, cache, and lifecycle contracts.

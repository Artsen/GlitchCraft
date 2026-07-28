# Deterministic temporal effects

Temporal modulation controls when and how strongly existing decoded-frame
effects run. It does not add new effect types, retain previous frames, perform
optical flow, or manipulate codec structures.

## Timeline and frame conversion

`MediaTimelineContext` contains the rational source frame rate, source duration,
total frames, and media type. A starting time is converted with
`floor(seconds × frame rate)` and is inclusive. An ending time is converted with
`ceil(seconds × frame rate)` and is exclusive. Both are clipped to the source.
The actual preview timestamp is the selected frame index divided by the same
rational rate.

Video preview seeks to that frame index for Recipe v2. Schedule inspection and
full processing use the same compiler, so a direct preview of frame 250 has the
same activation, envelope, and variation as frame 250 in sequential rendering.

## Timing modes

- `continuous` produces one interval over the source, optionally bounded by
  start and end times.
- `range` requires one finite start and later finite end.
- `sporadic` precompiles deterministic, non-overlapping bursts. Frequency,
  duration, and cooldown ranges are bounded. Cooldown begins after the preceding
  event. A partial final event is omitted.
- `events` accepts a nonempty manually placed list. Events are sorted, start is
  inclusive, end is exclusive, and overlaps after frame conversion are rejected.

Each effect is limited to 10,000 compiled events. The inspection response returns
at most 200 events per effect and reports truncation. Invalid or out-of-source
windows are rejected before a persistent job is created.

Sporadic random values use a schedule namespace derived from the root seed and
stable effect-instance ID. Parameter edits, unrelated effects, and effect order
do not perturb another instance's schedule. Activation is not rolled
independently on every frame.

## Compiled plan

`CompiledRecipe` owns immutable `CompiledEffectPlan` values. Each event records
the effect ID, event index, inclusive start, exclusive end, duration, and stable
identity. Start-frame indexes support bounded binary-search activation lookup.
Compilation occurs once per video job or request; schedules are not regenerated
inside the frame loop.

An activation snapshot provides event position, duration, configured intensity,
envelope intensity, effective intensity, and event identity. Inactive effects
are skipped before their operation runs.

## Envelopes and intensity

Supported curves are `linear`, `easeIn`, `easeOut`, `easeInOut`, and `sharp`.
Attack and release lengths are nonnegative and may not exceed the shortest
possible event when combined.

An instant attack begins at full strength. For an attack of N frames, the first
frame evaluates the curve at `1/N` and frame N−1 reaches one. A release of N
frames begins N frames before the exclusive end; the final interval frame
evaluates to zero. Frames outside the event are exactly zero.

`effective intensity = configured intensity × envelope value`

At zero, the operation is skipped and the frame is byte-identical. At one,
configured parameters are fully applied.

## Natural parameter scaling

Scaling is centralized in the effect execution layer:

- noise amount and strength move toward zero;
- pixel size moves toward one, with fractional blending during ramps;
- horizontal band count and displacement move toward zero;
- frame X/Y displacement moves toward zero;
- color-channel offsets move toward zero;
- scan-line darkness moves toward one;
- static density moves toward zero;
- flicker bounds move toward one.

All scaled values are rebuilt through typed, validated parameter models. Array
math uses bounded float intermediates and returns RGB `uint8` without overflow.

## Named variation channels

The registry declares each supported channel, allowed modes, default mode, and
smooth period:

- noise and static: `detail`;
- horizontal glitch: `layout` and `offset`;
- frame shift: `offset`;
- color bleed: `channels`;
- flicker: `level`;
- pixelation and scan lines: no random channel.

`perFrame` derives a value from the absolute frame. `perEvent` derives it from
the event index and holds it. `smooth` derives neighboring deterministic anchors
and interpolates with smoothstep. Smooth values require no mutable random walk,
so random-access preview, sequential rendering, restart, and evaluation order
agree.

Horizontal glitch uses an event-held layout and separately sampled offsets.
With its natural defaults, recognizable bands persist while offsets drift,
envelope-scaled displacement settles, quiet frames follow, and a later event can
select a different layout. Static retains per-frame detail variation.

## APIs and current UI

`GET /api/effects` returns parameter metadata, temporal defaults, intensity
support, and channel contracts. `POST
/api/video-sources/<source-id>/effect-schedule` returns a bounded compiled
schedule. Recipe v2 preview responses include safe headers for the actual frame,
actual timestamp, active effect IDs, and effective intensities.

Video mode builds Recipe v2. Semantic Advanced timing disclosures expose
continuous, range, and sporadic controls, duration/cooldown, envelope, intensity,
and variation. Schedule requests are debounced, abort obsolete work, and ignore
stale responses. The previous valid still preview stays visible while updating.
Image mode stays Recipe v1.

This remains a transitional Flask/JavaScript interface. It has no draggable
timeline or complete manual-event editor. Still preview remains the default;
explicit bounded motion preview adds a short runtime-only review interval.
Future React timeline work can consume the schedule endpoint without changing
the recipe or compiler.

## Domain boundaries

Temporal modulation evaluates independent decoded frames. It does not use
previous-frame feedback, frame echo, motion trails, optical flow, or stateful
blending. Codec datamoshing changes compressed-frame or motion-vector structures
and remains a separate future processing domain.
# Progressive temporal authoring

The Basic control resolver selects existing continuous or sporadic timing, envelope, and
variation contracts without changing compilation. Exact schedules remain authoritative and
unchanged for identical canonical Recipe v2 fields and seeds. Basic burst bounds are exact
frames; the existing isolated RNG namespace selects deterministic event durations.

# Motion-preview equivalence

Motion-preview clips extend one-frame equivalence to a bounded source interval.
The window does not create a local timeline: Recipe v2 compiles once using full
source duration and total frames, and every operation receives the absolute
decoded source-frame index. Effects run at source resolution before the result
is downscaled and capped for delivery. Starting in the middle of a burst
therefore preserves event identity, envelope position, and variation values.
Recipe v1 also retains its absolute seeded frame behavior.

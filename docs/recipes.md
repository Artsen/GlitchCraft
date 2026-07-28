# Effect recipes

GlitchCraft 0.3.1 supports recipe schema versions 1 and 2. Recipe documents are
independently versioned inside manifest-v2 records, so adding Recipe v2 does not
change the manifest, storage, or video-job schemas.

## Recipe v1: exact legacy behavior

Recipe v1 remains the default for still images and is supported indefinitely for
persisted sources, outputs, and jobs. Its enabled effects run on every frame.
Each stochastic effect receives the existing
`glitchcraft:v1:<seed>:<effect-id>:<frame-index>` random namespace. Temporal
fields are rejected.

The v1 engine was not routed through the temporal compiler. Golden frame hashes
lock representative v1 output at multiple frame indexes, which protects image
exports, interrupted video jobs, and deterministic fixtures from reinterpretation.

## Recipe v2: temporal modulation

Recipe v2 retains the root seed, ordered instances, stable unique IDs, enabled
state, effect types, and strict parameter models. Each instance also has:

- `intensity`, from 0 through 1;
- `timing`, using `continuous`, `range`, `sporadic`, or `events`;
- `envelope`, with attack, release, and a curve;
- `variation`, keyed by registry-declared random channel.

Unknown fields, effect IDs, channels, modes, parameters, and mode-specific timing
fields are rejected. The canonical JSON uses camel-case aliases and can be
persisted without runtime state.

```json
{
  "schemaVersion": 2,
  "seed": 184729,
  "effects": [
    {
      "id": "horizontal-glitch",
      "type": "horizontal_glitch",
      "enabled": true,
      "intensity": 1,
      "parameters": {"count": 6, "shift": 80},
      "timing": {
        "mode": "sporadic",
        "startSeconds": 0,
        "endSeconds": null,
        "frequencyPerMinute": 8,
        "minimumDurationFrames": 6,
        "maximumDurationFrames": 18,
        "minimumCooldownFrames": 24,
        "maximumCooldownFrames": 90
      },
      "envelope": {
        "attackFrames": 1,
        "releaseFrames": 5,
        "curve": "easeOut"
      },
      "variation": {
        "layout": {"mode": "perEvent"},
        "offset": {"mode": "smooth", "periodFrames": 6}
      }
    }
  ]
}
```

Natural video defaults belong to the Python effect registry and are returned by
`GET /api/effects`. The transitional frontend consumes that metadata rather than
maintaining another copy. An explicit instance value overrides its default.
Recipe v1 never receives these defaults.

## Still-image rule

Image requests continue accepting Recipe v1 only. This strict rule prevents a
sporadic video schedule from making a still effect unexpectedly disappear.
Image preview and export behavior therefore remain byte-compatible. Recipe v2
is accepted by the video preview, schedule, and job APIs.

## Persistence and restart

Manifest-v2 image records contain Recipe v1. Manifest-v2 video jobs and outputs
may contain Recipe v1 or Recipe v2. Existing files load without migration or
rewriting. Recipe v2 persists only its portable contract; compiled intervals and
random-generator state are never stored. Restart recovery recompiles the same
schedule from the recipe, source timeline, effect ID, and isolated namespaces.
# Progressive Recipe v2 controls

Basic controls are an authoring convenience, not a persisted schema. Basic Intensity is an
overall amount macro; Advanced Visual Strength remains the Recipe v2 `intensity` value and
Advanced Activity remains exact timing frequency/cooldown. Resolution stores only canonical
Recipe v2 fields. Profile version 1 is not needed to replay an output. Burst lengths are
deterministically selected inside the stored frame bounds, and changing the root seed
regenerates every stochastic pattern. See [progressive-controls.md](progressive-controls.md).

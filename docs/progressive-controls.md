# Progressive effect controls

GlitchCraft 0.3.1 adds a progressive control layer for Recipe v2 video effects. It does
not add a recipe format. Basic controls resolve immediately to the same exact `intensity`,
`timing`, `envelope`, and `variation` fields shown by Advanced controls and stored in jobs
and outputs.

## Basic and Advanced ownership

Basic **Intensity** is an overall effect-amount macro from 0 through 100. Depending on the
effect profile it changes visual strength, activity, or both. Advanced **Visual Strength**
is the persisted 0-through-1 severity while active. Advanced activity fields control exact
frequency and cooldown behavior.

Burst effects expose minimum and maximum lengths in integer decoded frames. The scheduler
selects each duration deterministically within that range. The UI also shows seconds using
the uploaded source frame rate. Continuous noise, static, and scan lines keep their natural
continuous behavior; their duration controls become relevant only after choosing burst
timing in Advanced controls.

An effect is **Basic-derived** while its canonical fields match the resolver. Editing an
Advanced value marks it **Custom** and never discards that value when the disclosure closes.
**Reset to Basic controls** explicitly replaces the custom fields. Moving Basic Intensity
after customization is also an explicit replacement.

## Contract and profiles

`BasicEffectControlContract` version 1 accepts an effect type, Basic Intensity, duration
bounds, an optional source range, and an optional regeneration request. The pure
`POST /api/effects/resolve-basic` endpoint uses Basic effect profile version 1 and performs
no media access, schedule compilation, FFmpeg work, or persistence.

Profiles are owned by the Python effect registry and returned by `GET /api/effects`.
Horizontal glitch, frame shift, color bleed, pixelation, and flicker use effect-specific
nonlinear strength/frequency/cooldown mappings. Noise, static, and scan lines primarily
map visual strength and remain continuous. The frontend contains no duplicated profile
numbers.

`POST /api/effects/infer-basic` performs a bounded search over the 101 possible macro
values and reports `exact`, `approximate`, or `custom`. Approximate inference never rewrites
the recipe. Advanced configurations outside a profile remain untouched.

## Reproducibility

Persisted Recipe v2 records contain exact resolved values and the root seed, not the Basic
macro, UI ownership, summaries, schedule output, or profile version. Future profile changes
therefore cannot alter an existing output. **Regenerate all effect patterns** changes the
root seed deliberately, refreshes schedule and still preview requests, and affects every
stochastic effect without re-uploading or rendering a persistent output.

The interface remains transitional Flask and dependency-free JavaScript. The final editable
timeline, manual-event UI, presets, React workspace, stateful feedback, and codec
datamoshing remain deferred.

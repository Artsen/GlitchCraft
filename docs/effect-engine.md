# Deterministic effect engine

The public processing entry point is:

```python
apply_effect_stack(frame_rgb, recipe, frame_index=0)
```

Frames are always RGB `uint8` NumPy arrays shaped `height × width × 3`. Pillow
loads directly into this representation. OpenCV BGR frames are converted to RGB
before the engine and converted back only at the video-writer boundary.

## Recipe contract

A version 1 recipe carries a non-negative 63-bit root seed and an ordered list of
effect instances. Each instance has a stable ID, canonical type, enabled state,
and strictly validated parameters. Order is significant, duplicate effect types
are allowed, disabled instances remain inspectable, and unknown fields or types
are rejected.

Random streams are derived with SHA-256 from the schema domain, root seed,
effect-instance ID, and frame index. Every instance therefore receives an
isolated `numpy.random.Generator`; changes in one operation's random consumption
cannot shift another operation's stream. Preview frame zero and full-processing
frame zero use the same derivation.

## Effect semantics

- Noise alters a percentage of pixels in color or monochromatic mode.
- Pixelation performs bounded downsampling; size 1 is unchanged.
- Horizontal glitch wrap-shifts complete horizontal bands. It is not datamoshing.
- The legacy **distortion** control maps to `frame_shift`. It translates the full
  frame with a black border, preserving the prototype's actual behavior. True
  geometric distortion is deferred.
- Color bleeding shifts red and blue horizontally while green remains fixed.
- Scan lines multiply every gap-th row by the darkness value; 1 is unchanged.
- Static replaces a seeded proportion of channel samples.
- Flicker multiplies the entire frame by a bounded brightness factor.

Operations return new arrays, preserve dimensions and type, handle tiny images,
and define zero/no-op behavior in their contracts.

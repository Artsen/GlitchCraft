# Interface system

GlitchCraft uses a precision-slate interface that keeps media and effect parameters more
prominent than application chrome. The system borrows the shared family grammar of Web
Video Optimizer without copying its logo, product language, React components, routes, or
workflow assumptions.

## Semantic color

- App background: `#080c12`
- Workspace: `#0e151f`
- Sidebar: `#090e15`
- Surface: `#141d29`
- Elevated surface: `#1a2533`
- Recessed surface: `#0c121b`
- Hover surface: `#202c3c`
- Selected surface: `#1c2440`
- Iris interaction: `#6a5bcf`
- Ember transformation: `#f2763f`
- Success: `#35c981`
- Warning: `#e8b44d`
- Danger: `#f06a72`

Iris identifies selection, focus, and primary interaction. Ember identifies transformation
actions such as pattern regeneration and full processing. Green is reserved for genuine
completion or valid local status. Status always includes text and never relies on color.

## Workspace layout

At 1180px and above, video mode uses a 230–280px effects rail, a fluid media preview, and a
320–400px inspector. The render dock spans all three regions. From 800px through 1179px,
the rail remains beside a preview/inspector stack. Below 800px, an accessible Preview,
Effects, Inspector, and Render switch exposes one focused region at a time.

The effects list uses separate checkbox and selection controls. Selection has an iris rail
and `aria-current`; enablement remains independently operable. One effect inspector is
visible at a time. Non-selected inspectors remain mounted to preserve state but are hidden
and inert so they cannot receive focus.

## Control hierarchy

Each effect inspector is ordered:

1. Basic intensity, numeric value, burst bounds, duration context, resolved summary, and
   reset state.
2. Existing Appearance parameters.
3. Semantic Advanced disclosure with exact timing, envelope, and variation fields.

The authored `.effect-intensity-slider` has a visible progress track and thumb, a practical
minimum width of 180px, a 32px hit area, WebKit and Mozilla styling, forced-colors support,
and an `aria-valuetext` category. Numeric and range controls clamp and synchronize.

## Interaction and failure rules

The shell must render before metadata. Metadata failure is recoverable in the rail and does
not erase a valid preview. Effects resolve independently with stale-request cancellation
and per-effect retry. Selection never requests metadata, resolves settings, compiles a
schedule, uploads media, refreshes a preview, or starts a render. An enabled unresolved
effect cannot be processed.

Focus rings remain visible, hidden panels are inert, icon-free buttons use explicit action
labels, reduced motion is honored, and forced-colors mode receives simplified selection and
slider treatments. Screenshot and geometry review cover 1440 x 900, 1280 x 720,
1024 x 768, 768 x 1024, 390 x 844, and 360 x 800.

## Still and motion preview roles

The media surface exposes a semantic Still/Motion tablist. Still is selected
initially. Motion adds one bounded, aspect-preserving native video player plus
compact before/after controls, anchor/total context, explicit create/update,
contextual cancel, and progress details.

Motion never auto-renders from sliders or navigation. A changed source,
timestamp, recipe, window, or seed marks the last ready clip stale and keeps it
playable. Selection, disclosure, and mobile navigation are not recipe changes.
Empty, queued, processing, finalizing, verifying, ready, stale, failed,
canceled, and playback-error states retain stable geometry, text labels,
visible focus, reduced-motion behavior, and a phase-throttled polite live
region.

# Storage recovery and reconciliation

Startup creates an empty schema-version-2 manifest when no managed state exists.
A valid primary loads normally. If the primary is missing or invalid and the
backup is valid, GlitchCraft restores the primary without overwriting the
last-known-good backup, records a redacted warning, writes a private recovery
report, and reports degraded readiness for that process.

If both primary and backup are invalid, neither is overwritten. Lightweight
`/health` remains available, `/ready` returns `not_ready`, and persistent asset
mutations return controlled 503 responses. Local logs may contain diagnostics;
public responses never include paths, raw manifest contents, temporary names,
tracebacks, or operating-system errors.

Reconciliation uses deterministic rules:

- a source record whose managed file is missing is removed;
- an output record whose managed file is missing is removed;
- an output file remains usable when its source record/file is missing, and its
  metadata reports `sourceAvailable: false`;
- unreferenced source and output files are reported as orphans and are not
  deleted automatically.

Validated schema-v1 manifests migrate to v2 after a private pre-migration copy is
written. Unknown or invalid versions are never overwritten. Queued jobs remain
queued after restart. Interrupted preparing, processing, or muxing jobs are
requeued with a persisted attempt and recovery marker; cancellation requests are
honored, and jobs beyond the configured recovery-attempt limit fail cleanly.

Startup changes and backup restoration create timestamped JSON reports inside
`recovery/`. That directory is not served publicly. `/api/storage` exposes only
redacted counts, bytes, writability, free space when available, and the last
reconciliation summary.

Atomic manifest replacement reduces partial-write risk but cannot make manifest
and filesystem deletion one disk transaction. Deletion first moves files to a
same-root quarantine, persists one complete manifest mutation, and restores the
files if persistence fails. A crash can still leave quarantined or orphaned
files; reconciliation reports these for explicit cleanup.

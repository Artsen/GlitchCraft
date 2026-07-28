# Persistent media storage

GlitchCraft 0.3.1 uses a configurable managed data root:

```text
data/
  manifest.json
  manifest.json.bak
  sources/images/
  sources/videos/
  outputs/images/
  outputs/videos/
  temporary/
    video-jobs/
  recovery/
```

`DATA_ROOT`, `MANIFEST_PATH`, and `TEMPORARY_FOLDER` are configurable through the
Flask factory. Launchers may use `GLITCHCRAFT_DATA_ROOT`,
`GLITCHCRAFT_MANIFEST_PATH`, and `GLITCHCRAFT_TEMPORARY_FOLDER`. Managed paths in
the manifest are normalized relative POSIX paths; absolute paths,
traversal, unknown fields, unsupported kinds, inconsistent record IDs, invalid
dimensions or MIME types, and invalid Recipe v1 snapshots are rejected.

Schema version 2 contains discriminated image/video sources and outputs plus
persistent video jobs. Output and job records include the exact ordered recipe
and seed. A validated schema-v1 image manifest migrates without data loss; the
original bytes are preserved privately before only schema v2 is serialized.

## Lifecycle

Uploads stage in `temporary/`, decode and validate, then move atomically to a
server-ID-derived source filename before the record is persisted. Explicit
exports follow the same staging/install/persist sequence. A failed manifest
mutation removes the newly installed file. Preview requests return PNG bytes and
never create an output record or permanent file.

Sources and outputs are not deleted automatically by age. Output deletion is
explicit. Source deletion returns a conflict while outputs reference it unless
`cascade=true` applies one logical manifest mutation for the source and dependent
outputs. Leased assets cannot be deleted.

Manifest writes are serialized with a process-level reentrant lock. The full
next manifest is validated, written beside the primary, flushed and fsynced,
backed up, and atomically replaced. In-memory state changes only after the
replacement succeeds. One application writer process is supported; distributed
or multi-process locking is not.

`POST /api/storage/cleanup` defaults to dry-run. Temporary cleanup is age-based.
Orphan cleanup requires explicit opt-in and a configured minimum age. Referenced
or leased assets are never treated as cleanup candidates.

For `/api/storage`, `schemaVersion`, `manifestState`, source/output counts and
byte counts, `temporaryBytes`, `orphanFileCount`, `cleanupAvailable`, and
`writable` are stable schema-version-1 fields. `freeBytes`,
`missingRecordCount`, and the nested reconciliation detail are operational
diagnostics whose values and granularity may vary by platform.

Video completion installs the final MP4 and marks its job completed in one
manifest mutation. Intermediate job files remain temporary and are never served.
Manifest schema remains v2 in application 0.3.1. Telemetry contract v2 adds only
backward-compatible job defaults: a phase, at most 32 durable milestones, a
terminal timing summary, and coarse last-known frame counters. High-frequency
FPS, ETA, encoded-time, queue-position, and stale calculations are runtime-only
and never cause per-frame manifest writes.

Manifest-v2 recipe fields are independently discriminated and may contain
Recipe v1 or Recipe v2. Existing Recipe v1 JSON validates directly and is not
migrated or rewritten. Recipe v2 jobs and outputs retain timing, envelope,
intensity, and variation configuration, but not compiled events or runtime RNG
state. Schedule compilation after restart is deterministic and does not add
per-frame persistence.

# Runtime-only preview storage

Motion-preview clips are not manifest storage. Their identifiers, states, cache
keys, telemetry, and media exist only in the owning process under
`temporary/motion-preview-clips`. Startup clears abandoned files; shutdown
clears current files. TTL and LRU enforce time, count, and byte limits, and
media leases prevent deletion during an active stream. A successful source
deletion invalidates associated preview work. Creation and eviction never write
the manifest, create output records, or alter persistent storage counts.

"""Typed storage failures safe for translation at the HTTP boundary."""


class StorageError(Exception):
    """Base class for managed-storage failures."""


class ManifestReadError(StorageError):
    """The manifest could not be read."""


class ManifestWriteError(StorageError):
    """A validated manifest could not be persisted atomically."""


class ManifestValidationError(StorageError):
    """Manifest data does not satisfy the supported contract."""


class AssetNotFoundError(StorageError):
    """A requested managed asset is unknown or unavailable."""


class AssetConflictError(StorageError):
    """An asset mutation conflicts with references or active use."""


class ManagedPathError(StorageError):
    """A managed relative path is unsafe or outside its expected area."""


class StorageUnavailableError(StorageError):
    """Persistent storage is not available for the requested operation."""

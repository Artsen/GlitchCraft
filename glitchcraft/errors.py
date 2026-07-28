"""Typed internal errors safe for translation at HTTP boundaries."""


class GlitchCraftError(Exception):
    """Base application error."""


class EffectValidationError(GlitchCraftError):
    """An effect request failed validation."""


class EffectProcessingError(GlitchCraftError):
    """An effect instance failed while processing a frame."""

    def __init__(self, effect_id: str, effect_type: str, message: str) -> None:
        self.effect_id = effect_id
        self.effect_type = effect_type
        super().__init__(f"{effect_id} ({effect_type}): {message}")


class MediaReadError(GlitchCraftError):
    """Media could not be decoded."""


class MediaWriteError(GlitchCraftError):
    """Media could not be written."""


class ExternalToolError(GlitchCraftError):
    """An external media tool failed."""


class ProcessingCanceled(GlitchCraftError):
    """A cooperative media operation was canceled."""


class MotionPreviewSeekError(MediaReadError):
    """A decoder could not be aligned to the requested absolute source frame."""


class QueueCapacityError(GlitchCraftError):
    """The bounded background queue cannot accept more work."""

"""Pillow image I/O at the canonical RGB boundary."""

import warnings
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from glitchcraft.errors import MediaReadError, MediaWriteError
from glitchcraft.media.color import RGBFrame, validate_rgb

SUPPORTED_IMAGE_FORMATS = {
    "PNG": ("image/png", frozenset({"png"})),
    "JPEG": ("image/jpeg", frozenset({"jpg", "jpeg"})),
    "BMP": ("image/bmp", frozenset({"bmp"})),
    "TIFF": ("image/tiff", frozenset({"tif", "tiff"})),
}


@dataclass(frozen=True)
class ImageMetadata:
    width: int
    height: int
    image_format: str
    mime_type: str


def inspect_image(path: Path, extension: str, maximum_pixels: int) -> ImageMetadata:
    """Decode and validate a supported static image without exposing Pillow errors."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                image_format = image.format or ""
                if image_format not in SUPPORTED_IMAGE_FORMATS:
                    raise MediaReadError("The image format is not supported.")
                mime_type, extensions = SUPPORTED_IMAGE_FORMATS[image_format]
                if extension.lower() not in extensions:
                    raise MediaReadError("The image extension does not match its content.")
                width, height = image.size
                if width <= 0 or height <= 0 or width * height > maximum_pixels:
                    raise MediaReadError("The image exceeds the maximum pixel count.")
                if getattr(image, "is_animated", False):
                    raise MediaReadError("Animated images are not supported.")
                image.convert("RGB").load()
                return ImageMetadata(width, height, image_format, mime_type)
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise MediaReadError("The image exceeds safe decoding limits.") from exc
    except (OSError, UnidentifiedImageError) as exc:
        raise MediaReadError("The image could not be decoded.") from exc


def load_image_rgb(path: Path) -> RGBFrame:
    try:
        with Image.open(path) as image:
            return validate_rgb(np.asarray(image.convert("RGB"), dtype=np.uint8).copy())
    except (OSError, UnidentifiedImageError) as exc:
        raise MediaReadError("The image could not be decoded.") from exc


def save_image_rgb(frame_rgb: RGBFrame, path: Path) -> None:
    try:
        Image.fromarray(validate_rgb(frame_rgb)).save(path)
    except OSError as exc:
        raise MediaWriteError("The processed image could not be saved.") from exc


def encode_png(frame_rgb: RGBFrame) -> bytes:
    try:
        output = BytesIO()
        Image.fromarray(validate_rgb(frame_rgb)).save(output, format="PNG")
        return output.getvalue()
    except OSError as exc:
        raise MediaWriteError("The preview image could not be encoded.") from exc

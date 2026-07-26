"""Pillow image I/O at the canonical RGB boundary."""

from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from glitchcraft.errors import MediaReadError, MediaWriteError
from glitchcraft.media.color import RGBFrame, validate_rgb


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

"""Canonical color conversion boundaries."""

from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

RGBFrame = NDArray[np.uint8]


def validate_rgb(frame: NDArray[np.generic]) -> RGBFrame:
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frames must be uint8 arrays shaped height x width x 3")
    return cast(RGBFrame, frame)


def bgr_to_rgb(frame_bgr: NDArray[np.uint8]) -> RGBFrame:
    return validate_rgb(cv2.cvtColor(validate_rgb(frame_bgr), cv2.COLOR_BGR2RGB))


def rgb_to_bgr(frame_rgb: RGBFrame) -> NDArray[np.uint8]:
    return validate_rgb(cv2.cvtColor(validate_rgb(frame_rgb), cv2.COLOR_RGB2BGR))

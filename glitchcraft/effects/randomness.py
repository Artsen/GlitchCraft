"""Stable random-number derivation for effect isolation."""

import hashlib

import numpy as np
from numpy.typing import NDArray


def derive_seed(root_seed: int, effect_id: str, frame_index: int) -> int:
    """Derive a process-independent 128-bit seed."""
    if frame_index < 0:
        raise ValueError("frame_index must be non-negative")
    material = f"glitchcraft:v1:{root_seed}:{effect_id}:{frame_index}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:16], "big")


def effect_rng(root_seed: int, effect_id: str, frame_index: int) -> np.random.Generator:
    """Return an isolated generator for one effect instance and frame."""
    seed = derive_seed(root_seed, effect_id, frame_index)
    words: NDArray[np.uint32] = np.frombuffer(seed.to_bytes(16, "big"), dtype=np.uint32)
    return np.random.default_rng(np.random.SeedSequence(words))

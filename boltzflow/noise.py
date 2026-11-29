"""Gray-code and midpoint standard-Gaussian quantile codecs."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtri


def gray_encode(value: int) -> int:
    if value < 0:
        raise ValueError("value must be nonnegative")
    return value ^ (value >> 1)


def gray_decode(gray: int) -> int:
    if gray < 0:
        raise ValueError("gray code must be nonnegative")
    value = gray
    shift = 1
    while gray >> shift:
        value ^= gray >> shift
        shift += 1
    return value


def decode_gray_noise(
    bits: np.ndarray,
    horizon: int,
    modeled_dim: int,
    bits_per_dim: int,
    action_dim: int,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Decode MSB-first Gray groups; unmodeled dimensions use supplied Gaussian draws.

    `bits` has shape (..., horizon * modeled_dim * bits_per_dim). The output's
    unmodeled dimensions are initialized independently from N(0,1).
    """
    bits = np.asarray(bits, dtype=np.uint8)
    if (
        min(horizon, modeled_dim, bits_per_dim, action_dim) < 1
        or modeled_dim > action_dim
    ):
        raise ValueError("invalid dimensions")
    count = horizon * modeled_dim * bits_per_dim
    if bits.shape[-1] != count or np.any(bits > 1):
        raise ValueError(f"bits must end in {count} binary values")
    grouped = bits.reshape(*bits.shape[:-1], horizon, modeled_dim, bits_per_dim)
    weights = 1 << np.arange(bits_per_dim - 1, -1, -1, dtype=np.int64)
    gray_codes = np.sum(grouped * weights, axis=-1, dtype=np.int64)
    integers = np.empty_like(gray_codes)
    for index in np.ndindex(gray_codes.shape):
        integers[index] = gray_decode(int(gray_codes[index]))
    probabilities = (integers + 0.5) / float(1 << bits_per_dim)
    modeled = ndtri(probabilities)
    output = np.zeros((*bits.shape[:-1], horizon, action_dim), dtype=np.float64)
    output[..., :modeled_dim] = modeled
    if modeled_dim < action_dim:
        generator = rng if rng is not None else np.random.default_rng()
        output[..., modeled_dim:] = generator.standard_normal(
            (*bits.shape[:-1], horizon, action_dim - modeled_dim)
        )
    return output

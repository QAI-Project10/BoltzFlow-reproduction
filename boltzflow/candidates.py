"""Candidate pool construction for listwise CBM training."""

from __future__ import annotations

import numpy as np


def generate_candidates(
    low_energy_states: np.ndarray,
    *,
    count: int,
    random_fraction: float,
    hidden_dim: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int, int]:
    """Combine ranked solver states with independent uniform binary candidates.

    The paper does not specify `count` or `random_fraction`; callers must set both from
    a documented experiment configuration. Returns states, solver count, random count.
    """
    low_energy_states = np.asarray(low_energy_states)
    if low_energy_states.ndim != 2 or low_energy_states.shape[1] != hidden_dim:
        raise ValueError("low_energy_states must have shape [reads, hidden_dim]")
    if np.any((low_energy_states != 0) & (low_energy_states != 1)):
        raise ValueError("low_energy_states must contain binary values")
    if count < 1 or hidden_dim < 1 or not 0.0 <= random_fraction <= 1.0:
        raise ValueError(
            "count/hidden_dim must be positive and random_fraction must be in [0,1]"
        )
    random_count = round(count * random_fraction)
    solver_count = count - random_count
    if solver_count > low_energy_states.shape[0]:
        raise ValueError("not enough low-energy states for configured candidate count")
    selected = low_energy_states[:solver_count].astype(np.uint8, copy=False)
    random_states = rng.integers(0, 2, size=(random_count, hidden_dim), dtype=np.uint8)
    states = np.concatenate((selected, random_states), axis=0)
    return states, solver_count, random_count

"""Small dense classical simulated annealing solver for Ising energies."""

from __future__ import annotations

import numpy as np


def simulated_annealing(
    fields: np.ndarray,
    pair: np.ndarray,
    *,
    reads: int = 32,
    sweeps: int = 100,
    initial_temperature: float = 5.0,
    final_temperature: float = 0.05,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return best spin per read and its energy; uses a geometric schedule.

    Temperature defaults are implementation smoke-test settings, not paper values.
    """
    fields = np.asarray(fields, dtype=np.float64)
    pair = np.triu(np.asarray(pair, dtype=np.float64), 1)
    if pair.shape != (fields.size, fields.size) or fields.size == 0:
        raise ValueError("pair matrix must be square and match nonempty fields")
    if reads < 1 or sweeps < 1 or initial_temperature <= 0 or final_temperature <= 0:
        raise ValueError("reads, sweeps, and temperatures must be positive")
    rng = np.random.default_rng(seed)
    spins = rng.choice(np.array([-1.0, 1.0]), size=(reads, fields.size))
    temperatures = np.geomspace(initial_temperature, final_temperature, sweeps)
    effective_pair = pair + pair.T
    local_fields = spins @ effective_pair
    energy = spins @ fields + np.einsum("ri,ij,rj->r", spins, pair, spins)
    best_spins = spins.copy()
    best_energy = energy.copy()
    for temperature in temperatures:
        for site in rng.permutation(fields.size):
            old_spin = spins[:, site].copy()
            local = fields[site] + local_fields[:, site]
            delta = -2.0 * old_spin * local
            accept = (delta <= 0) | (
                rng.random(reads) < np.exp(-np.maximum(delta, 0.0) / temperature)
            )
            energy[accept] += delta[accept]
            spins[accept, site] *= -1.0
            local_fields[accept] += (-2.0 * old_spin[accept, None]) * effective_pair[
                :, site
            ]
            improved = energy < best_energy
            best_energy[improved] = energy[improved]
            best_spins[improved] = spins[improved]
    return best_spins.astype(np.int8), best_energy

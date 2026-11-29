"""CBM energy and exact binary/Ising coefficient transformations."""

from __future__ import annotations

import numpy as np


def cbm_energy(
    z: np.ndarray, h: np.ndarray, bias: np.ndarray, coupling: np.ndarray
) -> np.ndarray:
    """Evaluate E([z; h]) = -x.T b - x.T Q x for one or batched states."""
    z = np.asarray(z, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    coupling = np.asarray(coupling, dtype=np.float64)
    if z.shape[-1] + h.shape[-1] != bias.shape[-1] or coupling.shape != (
        bias.size,
        bias.size,
    ):
        raise ValueError("incompatible z, h, bias, and coupling dimensions")
    leading_shape = np.broadcast_shapes(z.shape[:-1], h.shape[:-1])
    z = np.broadcast_to(z, (*leading_shape, z.shape[-1]))
    h = np.broadcast_to(h, (*leading_shape, h.shape[-1]))
    x = np.concatenate((z, h), axis=-1)
    return -(x @ bias) - np.einsum("...i,ij,...j->...", x, coupling, x)


def binary_quadratic_from_full(
    z: np.ndarray, bias: np.ndarray, coupling: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Reduce the full CBM to E(h)=constant+a.h+sum(i<j)Jij*h_i*h_j.

    Supports nonsymmetric Q and retains diagonal hidden terms using h_i**2=h_i.
    """
    z = np.asarray(z, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    coupling = np.asarray(coupling, dtype=np.float64)
    visible = z.size
    if coupling.shape != (bias.size, bias.size) or visible > bias.size:
        raise ValueError("incompatible condition and CBM parameter dimensions")
    q_vv = coupling[:visible, :visible]
    q_vh = coupling[:visible, visible:]
    q_hv = coupling[visible:, :visible]
    q_hh = coupling[visible:, visible:]
    constant = -float(z @ bias[:visible]) - float(z @ q_vv @ z)
    linear = -bias[visible:] - (z @ q_vh) - (q_hv @ z) - np.diag(q_hh)
    pair = -(q_hh + q_hh.T)
    np.fill_diagonal(pair, 0.0)
    return constant, linear, np.triu(pair, k=1)


def ising_from_qubo(
    linear: np.ndarray, pair: np.ndarray, constant: float = 0.0
) -> tuple[float, np.ndarray, np.ndarray]:
    """Map binary energy to E(s)=offset+field.s+sum(i<j)coupling*s_i*s_j."""
    linear = np.asarray(linear, dtype=np.float64)
    pair = np.asarray(pair, dtype=np.float64)
    if pair.shape != (linear.size, linear.size):
        raise ValueError("pair matrix must be square and match linear coefficients")
    upper = np.triu(pair, 1)
    fields = 0.5 * linear + 0.25 * (upper + upper.T).sum(axis=1)
    ising_coupling = 0.25 * upper
    offset = float(constant + 0.5 * linear.sum() + 0.25 * upper.sum())
    return offset, fields, ising_coupling


def qubo_energy(
    bits: np.ndarray, constant: float, linear: np.ndarray, pair: np.ndarray
) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.float64)
    pair = np.triu(np.asarray(pair, dtype=np.float64), 1)
    return constant + bits @ linear + np.einsum("...i,ij,...j->...", bits, pair, bits)


def ising_energy(
    spins: np.ndarray, offset: float, fields: np.ndarray, pair: np.ndarray
) -> np.ndarray:
    spins = np.asarray(spins, dtype=np.float64)
    pair = np.triu(np.asarray(pair, dtype=np.float64), 1)
    return offset + spins @ fields + np.einsum("...i,ij,...j->...", spins, pair, spins)

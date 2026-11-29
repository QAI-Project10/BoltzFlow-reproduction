"""Candidate-ranking objective from Boltz-Flow Eq. (8)-(9)."""

from __future__ import annotations

import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=-1, keepdims=True)


def listwise_loss(
    errors: np.ndarray,
    energies: np.ndarray,
    target_temperature: float,
    regularization: float = 0.0,
    regularizer_value: float = 0.0,
    epsilon: float = 1e-8,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return scalar loss, target distribution, and predicted energy distribution."""
    errors = np.asarray(errors, dtype=np.float64)
    energies = np.asarray(energies, dtype=np.float64)
    if errors.shape != energies.shape or errors.ndim < 1 or errors.shape[-1] < 2:
        raise ValueError(
            "errors and energies must match and contain at least two candidates"
        )
    if target_temperature <= 0 or epsilon <= 0 or regularization < 0:
        raise ValueError(
            "temperature and epsilon must be positive; regularization nonnegative"
        )
    standardized = (errors - errors.mean(axis=-1, keepdims=True)) / (
        errors.std(axis=-1, keepdims=True) + epsilon
    )
    target = _softmax(-standardized / target_temperature)
    prediction = _softmax(-energies)
    loss = -np.sum(
        target * np.log(np.maximum(prediction, np.finfo(np.float64).tiny)), axis=-1
    )
    return float(np.mean(loss) + regularization * regularizer_value), target, prediction

import itertools

import numpy as np
import pytest

from boltzflow.candidates import generate_candidates
from boltzflow.energy import (
    binary_quadratic_from_full,
    cbm_energy,
    ising_energy,
    ising_from_qubo,
    qubo_energy,
)
from boltzflow.noise import decode_gray_noise, gray_decode, gray_encode
from boltzflow.objective import listwise_loss
from boltzflow.sa import simulated_annealing


def test_full_energy_reduces_to_binary_quadratic_for_nonsymmetric_matrix():
    rng = np.random.default_rng(7)
    visible, hidden = 3, 5
    bias = rng.normal(size=visible + hidden)
    matrix = rng.normal(size=(visible + hidden, visible + hidden))
    z = rng.normal(size=visible)
    constant, linear, pair = binary_quadratic_from_full(z, bias, matrix)
    states = np.array(list(itertools.product([0.0, 1.0], repeat=hidden)))
    full = cbm_energy(np.broadcast_to(z, (len(states), visible)), states, bias, matrix)
    reduced = qubo_energy(states, constant, linear, pair)
    np.testing.assert_allclose(full, reduced, atol=1e-10)


def test_ising_mapping_preserves_energy_order_and_values():
    rng = np.random.default_rng(8)
    for n in range(1, 7):
        linear, pair = rng.normal(size=n), rng.normal(size=(n, n))
        c = -0.27
        offset, fields, ising_pair = ising_from_qubo(linear, pair, c)
        bits = np.array(list(itertools.product([0, 1], repeat=n)))
        spins = 2 * bits - 1
        np.testing.assert_allclose(
            qubo_energy(bits, c, linear, pair),
            ising_energy(spins, offset, fields, ising_pair),
            atol=1e-10,
        )


def test_gray_code_roundtrip_and_midpoint_gaussian_quantiles():
    assert [gray_encode(i) for i in range(8)] == [0, 1, 3, 2, 6, 7, 5, 4]
    assert [gray_decode(gray_encode(i)) for i in range(256)] == list(range(256))
    bits = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
    decoded = decode_gray_noise(
        bits, horizon=1, modeled_dim=1, bits_per_dim=2, action_dim=1
    )
    assert decoded.shape == (4, 1, 1)
    assert np.all(np.isfinite(decoded))
    np.testing.assert_allclose(
        decoded[:, 0, 0], [-1.15034938, -0.31863936, 0.31863936, 1.15034938], atol=1e-7
    )


def test_unmodeled_noise_dimensions_are_seed_reproducible():
    bits = np.zeros((3, 4), dtype=np.uint8)
    first = decode_gray_noise(bits, 1, 1, 4, 3, rng=np.random.default_rng(23))
    second = decode_gray_noise(bits, 1, 1, 4, 3, rng=np.random.default_rng(23))
    np.testing.assert_array_equal(first, second)
    assert np.any(first[..., 1:] != 0)


def test_candidate_pool_uses_explicit_solver_and_random_counts():
    solver = np.array([[0, 0], [0, 1], [1, 0]], dtype=np.uint8)
    pool, solver_count, random_count = generate_candidates(
        solver, count=5, random_fraction=0.4, hidden_dim=2, rng=np.random.default_rng(4)
    )
    assert pool.shape == (5, 2)
    assert (solver_count, random_count) == (3, 2)
    np.testing.assert_array_equal(pool[:3], solver)
    assert np.all((pool == 0) | (pool == 1))


def test_listwise_objective_prefers_lower_action_error():
    loss, target, predicted = listwise_loss(
        np.array([0.1, 1.0, 2.0]), np.array([0.0, 1.0, 2.0]), 0.5
    )
    assert target[0] > target[1] > target[2]
    assert predicted[0] > predicted[1] > predicted[2]
    assert np.isfinite(loss)


def test_sa_small_instance_matches_brute_force_minimum():
    fields = np.array([-0.7, 0.2, 0.45, -0.1])
    pair = np.array(
        [[0.0, 0.3, -0.8, 0.1], [0, 0, 0.15, -0.2], [0, 0, 0, 0.4], [0, 0, 0, 0]]
    )
    all_spins = np.array(list(itertools.product([-1, 1], repeat=4)))
    exact = np.min(
        fields @ all_spins.T + np.einsum("ri,ij,rj->r", all_spins, pair, all_spins)
    )
    states, energies = simulated_annealing(
        fields,
        pair,
        reads=64,
        sweeps=300,
        initial_temperature=4.0,
        final_temperature=0.01,
        seed=3,
    )
    assert states.shape == (64, 4)
    assert np.min(energies) == pytest.approx(exact)

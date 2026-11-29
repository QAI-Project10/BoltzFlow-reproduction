# Implementation Mapping

Status: independent implementation is in progress. Author repository/commit is not identified in the arXiv record or paper main text reviewed on 2026-11-30. No author-code comparison or CIM access is claimed.

| Requirement | Paper reference | Implementation | Verification / open issue |
|---|---|---|---|
| Full CBM energy | Eq. (3) | `boltzflow/energy.py:cbm_energy` | Exact formula; tested by reduction fixture |
| Hidden-layer QUBO | Eq. (5), supplement construction referenced | `binary_quadratic_from_full` | Exhaustive random nonsymmetric matrix test; author convention pending |
| Binary to spin | Eq. (5) | `ising_from_qubo` | Exhaustive energy equality tests |
| Gray-code quantile codec | Eq. (6) | `boltzflow/noise.py` | MSB-first convention explicitly provisional; author fixture missing |
| Candidate listwise loss | Eq. (8)-(9) | `boltzflow/objective.py` | Stable numerical distribution/loss; differentiable training implementation pending |
| Differentiable CBM / candidate loss | Eq. (3), (8)-(9) | `boltzflow/torch_energy.py` | Added dense Eq. (3) module and detached target loss; training loop and learned encoder pending |
| SA solver | Sec. 4.3 | `boltzflow/sa.py` | Exact ground-state comparison for small instances; defaults are smoke-test settings, not paper parameters |
| Frozen OpenPI policy scoring | Sec. 3.3 | Not implemented | Public pi05_libero source and explicit-noise API identified; internal noise is `[B,10,32]` while paper models 7 coordinates (980 bits). Adapter and actual rollout/checkpoint load remain required |
| Candidate pool and CBM training | Sec. 3.3 | Not implemented | Candidate count, mixing ratio, training hyperparameters absent from main text |
| Author implementation comparison | Phase 2 | Not run | Official repository/commit not identified |

## Upstream software snapshots

| Repository | Commit | Checkout |
|---|---|---|
| OpenPI | `215abfb217dbac7d5f1273282331b9b1866c0479` | `vendor/openpi` |
| LeRobot | `712d75a8ae62b1ddb9219992ad10c118241eb13a` | `vendor/lerobot` |
| LIBERO | `8f1084e3132a39270c3a13ebe37270a43ece2a01` | `vendor/LIBERO` |


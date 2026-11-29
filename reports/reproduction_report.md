# Boltz-Flow Reproduction Report

Status: core mathematical/noise paths pass tests; the unmodified π0.5 Gaussian baseline completed all 500 LIBERO Spatial rollouts with raw episode/action traces. This is one suite only; CBM + SA training/inference and the remaining three suites are still outstanding.

## Reference results

The paper reports 94.65% for the OpenPI π0.5 Gaussian baseline and 98.10% for frozen-policy Boltz-Flow trained/inferred with SA in the source-distribution ablation. Its solver ablation reports 98.6% for CIM training plus SA inference and 99.0% for CIM training plus CIM inference. The local Spatial Gaussian result is 487/500 (97.4%); it is a single suite and must not be compared as the full benchmark average. CIM values remain paper references only.

## Local evidence

- Core files: `boltzflow/energy.py`, `boltzflow/noise.py`, `boltzflow/objective.py`, `boltzflow/sa.py`.
- Tests: `PYTHONPATH=$PWD vendor/openpi/.venv/bin/python -m pytest -q` (10 passed, including mathematical/codec/SA and PyTorch gradient/freeze tests).
- Policy smoke: exact OpenPI JAX `pi05_libero` checkpoint ran on the RTX 5070 Ti with explicit `[10,32]` noise and output `[10,7]`; mean inference 181.0 ms and NVML peak 9,775 MiB. The input was synthetic, so this is not a policy-performance result. See `reports/pi05_inference_smoke.json`.
- LIBERO Gaussian full Spatial suite: 50 initial-state rollouts per task, 487/500 success (97.4%). Per-task rates, failed episode IDs, policy latency, exact revisions, command, and files are in `reports/libero_gaussian_spatial_n50_seed101.json`; all per-episode JSONL and state/action traces are in `data/experiments/libero_gaussian_spatial_n50_seed101/`.
- Frozen-policy CBM smoke: three training steps and ten held-out chunks each for validation/test. Test chunk action MSE was Gaussian 0.006830, random candidate 0.001480, CBM+SA 0.000818; full details in `reports/cbm_training_smoke.md`. This is too small to establish method performance.
- Separate integration smoke: 10/10 first-initial-state episodes, retained in `reports/libero_gaussian_smoke.json`.
- Full `physical-intelligence/libero` dataset is being downloaded; a reproducible 50-episode Spatial subset (30 train / 10 validation / 10 test) has been prepared for frozen-policy CBM smoke training.
- Solver: classical simulated annealing implementation only. No CIM is used or claimed.
- Model terminology: Conditional Boltzmann Machine (CBM).

## Blocking evidence

The other 30 LIBERO tasks, random-candidate comparison, and CBM+SA training/evaluation remain. The OpenPI PyTorch wheel lacks sm_120 kernels; JAX works on the 5070 Ti. The HF checkpoint mirror has no explicit model license metadata and is not redistributed.


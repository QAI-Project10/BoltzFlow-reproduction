# Boltz-Flow Reproduction Report

Status: core mathematical/noise paths pass tests and π0.5-Gaussian policy inference has succeeded in a 10-episode LIBERO Spatial integration smoke. This does not meet the paper's full evaluation protocol and is not a reproduction result.

## Reference results

The paper reports 94.65% for the OpenPI π0.5 Gaussian baseline and 98.10% for frozen-policy Boltz-Flow trained/inferred with SA in the source-distribution ablation. Its solver ablation reports 98.6% for CIM training plus SA inference and 99.0% for CIM training plus CIM inference. These are paper values only; local results remain unmeasured.

## Local evidence

- Core files: `boltzflow/energy.py`, `boltzflow/noise.py`, `boltzflow/objective.py`, `boltzflow/sa.py`.
- Tests: `PYTHONPATH=$PWD vendor/openpi/.venv/bin/python -m pytest -q` (10 passed, including mathematical/codec/SA and PyTorch gradient/freeze tests).
- Policy smoke: exact OpenPI JAX `pi05_libero` checkpoint ran on the RTX 5070 Ti with explicit `[10,32]` noise and output `[10,7]`; mean inference 181.0 ms and NVML peak 9,775 MiB. The input was synthetic, so this is not a policy-performance result. See `reports/pi05_inference_smoke.json`.
- LIBERO Gaussian integration smoke: 1 episode on each of 10 Spatial tasks; 10/10 successes, 79.34 seconds total. The official client, exact OpenPI checkpoint, HF LIBERO assets, seed, per-task outcomes and videos are recorded in `reports/libero_gaussian_smoke.json` and `data/experiments/libero_gaussian_smoke/`. One episode per task is insufficient for a benchmark success-rate claim.
- Full experiment configuration, checkpoints and source revisions are recorded; the 32.54 GiB `physical-intelligence/libero` demonstration snapshot is still downloading for frozen-policy CBM training.
- Solver: classical simulated annealing implementation only. No CIM is used or claimed.
- Model terminology: Conditional Boltzmann Machine (CBM).

## Blocking evidence

The full 50 rollouts per task across all 40 LIBERO tasks, action normalization audit, random-candidate comparison, and CBM+SA training/evaluation remain. The OpenPI PyTorch wheel lacks sm_120 kernels; JAX works on this GPU. The HF checkpoint mirror has no explicit model license metadata and is not redistributed.


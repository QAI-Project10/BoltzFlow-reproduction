# Boltz-Flow Reproduction Report

Status: core mathematical and noise-inference paths pass smoke tests; policy training and LIBERO evaluation have not run. This report does not claim reproduction success.

## Reference results

The paper reports 94.65% for the OpenPI π0.5 Gaussian baseline and 98.10% for frozen-policy Boltz-Flow trained/inferred with SA in the source-distribution ablation. Its solver ablation reports 98.6% for CIM training plus SA inference and 99.0% for CIM training plus CIM inference. These are paper values only; local results remain unmeasured.

## Local evidence

- Core files: `boltzflow/energy.py`, `boltzflow/noise.py`, `boltzflow/objective.py`, `boltzflow/sa.py`.
- Tests: `PYTHONPATH=$PWD vendor/openpi/.venv/bin/python -m pytest -q` (10 passed, including mathematical/codec/SA and PyTorch gradient/freeze tests).
- Policy smoke: exact OpenPI JAX `pi05_libero` checkpoint ran on the RTX 5070 Ti with explicit `[10,32]` noise and output `[10,7]`; mean inference 181.0 ms and NVML peak 9,775 MiB. The input was synthetic, so this is not a policy-performance result. See `reports/pi05_inference_smoke.json`.
- Experiment config, policy checkpoint, LIBERO suite/commit and episode records: not available; no episode was run.
- Solver: classical simulated annealing implementation only. No CIM is used or claimed.
- Model terminology: Conditional Boltzmann Machine (CBM).

## Blocking evidence

LIBERO demonstrations and simulator assets must be installed, and action normalization, rollout protocol, and complete per-episode evaluation must be validated. Gaussian, random-selection, and CBM+SA benchmark results are still NOT RUN. The OpenPI PyTorch wheel lacks sm_120 kernels; JAX works on this GPU. The HF checkpoint mirror has no explicit model license metadata and is not redistributed.


# Progress Log

Date: 2026-11-30. Workspace started with documentation only; no prior code, dataset, checkpoint, report, or Git metadata was present.

| Work item | Status | Evidence / next action |
|---|---|---|
| Phase 0 host OS, memory, storage, local GPU/driver/CUDA | PASS | Ubuntu 24.04.5; Python 3.12.3; 30 GiB RAM; 459 GiB available; RTX 5070 Ti 12,227 MiB; driver 580.178.04; driver CUDA 13.0, toolkit nvcc 12.0. No system Torch installed. |
| Phase 0 training GPU host | PARTIAL | Authorized `4090-songrui` reachable under `/home/panhonghao`; host actually has 8 RTX 4090D cards, not 2; three GPUs have existing jobs and up to 13.9 GiB occupied. No job launched. |
| Phase 0 upstream revisions | PASS | OpenPI, LeRobot and LIBERO checked out at SHAs in `docs/implementation_mapping.md`. |
| Phase 0 isolated environments | PASS | OpenPI Python 3.12 env installed from its lock (JAX CUDA 12.6, Torch 2.7.1); LeRobot Python 3.12 env installed with policy/evaluation extras (Torch 2.15.0+cu132). |
| Phase 0 π0.5 checkpoint access/interface | PASS with license caveat | HF token configured; official OpenPI public GCS metadata is readable; `ryanhoangt/pi05_libero` HF mirror at `d67f3402666f323311f357b8f6dd4383415e12af` matched all 16 GCS MD5/CRC32c object checks. Separate model-weight license is absent from that mirror's model card. OpenPI `Policy.infer` accepts explicit noise. |
| Phase 0 π0.5 batch-1 inference | PASS | OpenPI JAX π0.5-LIBERO ran on RTX 5070 Ti with synthetic LIBERO-format input. Batch 1, 10-step flow, explicit noise `[10,32]`; output `[10,7]`; mean end-to-end 181.0 ms; NVML peak 9,775/12,227 MiB. Full metrics/command in `reports/pi05_inference_smoke.json`. PyTorch 2.7.1 sm_120 limitation remains isolated to that backend. |
| Phase 1 paper review and notes | PASS | Main paper v1 reviewed; unresolved implementation details listed in `docs/paper_notes.md`. |
| Phase 1 core formula/codec/SA smoke tests | PASS | OpenPI environment command `PYTHONPATH=$PWD vendor/openpi/.venv/bin/python -m pytest -q`: 10 passed, covering CBM/QUBO/Ising, codec, reproducible noise, candidate mixing, listwise objective, SA brute force, Torch CBM gradients, candidate score, and policy freezing. |
| Phase 1 Gaussian baseline, LIBERO Spatial | PASS | Official OpenPI Gaussian-source evaluation: 487/500 successes (97.4%) across 10 Spatial tasks, 50 per task. Per-episode JSONL and state/action NPZ recorded in `data/experiments/libero_gaussian_spatial_n50_seed101/`; per-task results in `reports/libero_gaussian_spatial_n50_seed101.json`. Other suites remain in progress. |
| Phase 1 frozen-policy CBM training smoke | PASS for pipeline only | 3 optimizer steps on the 4090D with 30/10/10 train/validation/test episodes and held-out Gaussian/random/CBM+SA action-MSE comparison. Full provenance and results in `reports/cbm_training_smoke.md`. This does not meet reproduction acceptance. |
| Phase 1 dataset | PASS | Full `physical-intelligence/libero@a4336d589d589045d1c56423ffdf3b88a0e19b1f` dataset (1,693 episodes/273,465 frames, CC-BY-4.0) is downloaded and cached; fixed 50-episode Spatial train/validation/test subset is prepared. |
| Phase 1 remaining LIBERO evaluation/training | IN PROGRESS | `libero_object` Gaussian evaluation is running at 50 trials/task. Goal and LIBERO-10 suites remain. Full-scale CBM training and closed-loop CBM+SA success-rate evaluation remain. |
| Phase 2 author comparison / CIM | BLOCKED | Author source and confirmed physical CIM access not identified. |
| Phase 3 SO-101 model reconnaissance | PASS for single-arm source/runtime | Reused existing Isaac Lab 3.0.0 + Isaac Sim 6.2.0. Registered `IsaacContrib-Stack-Cube-SO101-v0` reset and stepped it twice. Seed 101 produced identical joint/cube states on repeated reset. Runtime confirms 20 Hz, 6 action dimensions, and a state-only policy observation; no image camera terms. Full evidence: `reports/so101_runtime_smoke.json`. Dual-arm model remains unverified. |


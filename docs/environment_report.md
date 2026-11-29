# Environment Report

Date: 2026-11-30. All values are observations from the current host/session; no system drivers or CUDA packages were changed.

## Local host

| Item | Observed |
|---|---|
| OS/kernel | Ubuntu 24.04.5 LTS; Linux 7.0.0-44-generic x86_64 |
| CPU | 24 logical CPUs |
| RAM/swap | 30 GiB RAM, 20 GiB available at inspection; 8 GiB swap |
| Project filesystem | 984 GiB filesystem, 459 GiB available at inspection |
| Python | System Python 3.12.3; `uv` available |
| NVIDIA GPU | NVIDIA GeForce RTX 5070 Ti, 12,227 MiB total; 913 MiB used at inspection (desktop processes) |
| NVIDIA driver | 580.178.04 |
| Driver CUDA compatibility | CUDA 13.0 per `nvidia-smi` |
| CUDA toolkit | nvcc 12.0.140 |
| System PyTorch | Not installed (`ModuleNotFoundError`) |

The isolated OpenPI environment uses CPython 3.12.15, JAX 0.5.3 with CUDA 12.6 and PyTorch 2.7.1+cu126. JAX inference runs on the RTX 5070 Ti. PyTorch detects the GPU but a CUDA matrix multiplication fails with `no kernel image is available`; this wheel only includes kernels through sm_90 and this GPU is sm_120. The separate LeRobot environment uses CPython 3.12.15, LeRobot 0.7.1 and PyTorch 2.15.0+cu132; CUDA reports the same GPU and a CUDA operation succeeds. These environments are isolated under `vendor/openpi/.venv` and `vendor/lerobot/.venv`.

## Training host

SSH alias `4090-songrui` connected successfully; canonical working directory verified as `/home/panhonghao`. It currently reports eight RTX 4090D devices, each 24,564 MiB, contrary to the two-device inventory in the initial project rules. GPU indices 5, 6, and 7 were occupied by other Python jobs at inspection (approximately 11.9, 13.9, and 13.5 GiB). No process was changed or training job started. Remote Python reports 3.10.12. Disk and environment inventory were not collected because no training workload is currently scheduled.

## Source revisions

| Source | URL | Commit | State |
|---|---|---|---|
| OpenPI | `https://github.com/Physical-Intelligence/openpi` | `215abfb217dbac7d5f1273282331b9b1866c0479` | checked out detached in `vendor/openpi` |
| LeRobot | `https://github.com/huggingface/lerobot` | `712d75a8ae62b1ddb9219992ad10c118241eb13a` | checked out detached in `vendor/lerobot` |
| LIBERO | `https://github.com/Lifelong-Robot-Learning/LIBERO` | `8f1084e3132a39270c3a13ebe37270a43ece2a01` | checked out detached in `vendor/LIBERO` |

OpenPI declares Python ≥3.11, `jax[cuda12]==0.5.3`, `torch==2.7.1`, and a separately pinned older LeRobot dependency in its pyproject. Current LeRobot declares Python ≥3.12, so these revisions use separate environments. Both dependency installs completed. OpenPI's Torch pin lacks sm_120 kernels; its JAX backend is under test. Current `uv`-managed interpreters include CPython 3.10.22, 3.12.15, and 3.13.17.

## π0.5 checkpoint and inference

The official OpenPI checkout documents the benchmark checkpoint as `gs://openpi-assets/checkpoints/pi05_libero`. Anonymous Google Cloud Storage metadata access succeeds; the checkpoint contains 15 objects totaling 12,439,085,481 bytes (11.58 GiB). The configured HF account can access `ryanhoangt/pi05_libero` at commit `d67f3402666f323311f357b8f6dd4383415e12af`; every parameter/assets object name and size matches the official GCS listing. A HF snapshot download is in progress for local MD5 comparison.

The HF mirror has no model card or license metadata. The OpenPI source repository is Apache-2.0, but that does not establish terms for separately mirrored weights. The official LeRobot LIBERO model card identifies Gemma terms for its checkpoint. The exact OpenPI mirror was downloaded locally and checked against all 16 GCS object hashes. Keep downloaded weights local and do not redistribute them unless their terms are confirmed.

OpenPI's `Policy.infer` accepts explicit `noise`, forwarded to the flow. Its `pi05_libero` config uses horizon 10, internal noise `[batch,10,32]`, and trims the returned action to 7 dimensions. A smoke script is prepared to record batch-1 latency and NVML peak memory with explicit `[10,32]` Gaussian noise.

The official LIBERO adapter accepts state `[8]`, two `224x224x3` uint8 images (`observation/image`, `observation/wrist_image`) and a prompt; output is trimmed to 7 action dimensions. However, the pinned `pi05_libero` model defaults to internal action/noise dimension 32 and horizon 10. This is a material difference from the paper's 7-D source encoding and needs explicit noise construction and tests.

Batch-1 JAX inference succeeded with a seeded synthetic LIBERO-format input, 10 flow steps, and explicit internal noise shape `[10,32]`. It returned action shape `[10,7]`; mean end-to-end latency was 181.0 ms and NVML peak used memory was 9,775 MiB of 12,227 MiB. This smoke test verifies load, interface, and runtime only; it is not an episode or success-rate result. Full command and measurements are in `reports/pi05_inference_smoke.json`.

## Reproduction state

The exact π0.5-LIBERO checkpoint and the full `physical-intelligence/libero` LeRobot demonstration snapshot are downloaded under the local Hugging Face cache. Dataset revision `a4336d589d589045d1c56423ffdf3b88a0e19b1f` contains 1,693 episodes, 273,465 frames, 40 tasks and occupies approximately 33 GiB; its card declares CC-BY-4.0. A 50-episode Spatial-only subset with fixed train/validation/test episode indices is in `data/training_subset_spatial/manifest.json`. This workspace originally contained documentation only and lacked Git metadata; a project repository is now initialized at commit `7f4a31a37b46568be2d15fe871fbc8cd28f68532` for the full Gaussian Spatial evaluation. More current run revisions are recorded in each artifact config.


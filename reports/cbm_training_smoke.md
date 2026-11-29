# Frozen-Policy CBM Training Smoke

Classification: algorithm/training-path smoke only. This is not a Boltz-Flow reproduction result and not a LIBERO success-rate evaluation.

## Run provenance

- Project commit used: `7f4a31a37b46568be2d15fe871fbc8cd28f68532`.
- OpenPI source: `215abfb217dbac7d5f1273282331b9b1866c0479`.
- Policy checkpoint: `ryanhoangt/pi05_libero@d67f3402666f323311f357b8f6dd4383415e12af`; all 16 weight/stat objects were checked against official GCS MD5/CRC32c before transfer.
- Dataset: `physical-intelligence/libero@a4336d589d589045d1c56423ffdf3b88a0e19b1f`, CC-BY-4.0, sampled into `data/training_subset_spatial/manifest.json` using seed 101.
- Simulator/data domain: offline LIBERO Spatial demonstrations. No simulator rollouts in this training smoke.
- Compute: GPU 0, NVIDIA RTX 4090D, independent 24 GiB device.
- Solver: classical simulated annealing (SA); no CIM was used.
- Model: Conditional Boltzmann Machine (CBM), not QBM.

## Split and settings

Five demonstrations per each of ten Spatial tasks were sampled without replacement: 30 train episodes, 10 validation episodes, and 10 test episodes. Exactly one middle action chunk per held-out episode is scored.

The frozen policy is `pi05_libero`; its internal horizon is 10 and action/noise dimension is 32. The source models seven coordinates with 14 Gray bits each, so `N_h=10*7*14=980`; the other 25 dimensions receive seeded standard Gaussian draws. The CBM condition is the mask-weighted mean of frozen OpenPI multimodal prefix tokens (dimension 2048), which is an explicit local adapter, not a verified author encoder reproduction.

Smoke settings: 3 optimizer steps, 4 candidates per list, one random candidate (25%), 4 SA reads, 3 sweeps, geometric schedule from 5.0 to 0.05, target temperature 1.0, learning rate 1e-4, L2 coupling coefficient 1e-6. These are local smoke choices and are not attributed to the paper.

## Results

The policy parameters remained unchanged. The CBM ran for three steps in 109.3 seconds and saved a 23 MiB checkpoint.

| Held-out split | Gaussian action MSE | Random candidate action MSE | CBM + SA action MSE |
|---|---:|---:|---:|
| Validation (10 chunks) | 0.007044 | 0.006388 | 0.006733 |
| Test (10 chunks) | 0.006830 | 0.001480 | 0.000818 |

Each split row is a mean over ten demonstration action chunks, not environment success. The test comparison is preliminary and too small to establish a general improvement. Training loss is highly unstable at three steps. The first SA call took 10.1 seconds due to initialization; subsequent recorded solver calls took approximately 0.43 seconds with this dense NumPy solver and tiny smoke settings.

## Artifacts

Remote run directory: `/home/panhonghao/BoltzFlow_Reproduction_and_SO101_Transfer/outputs/cbm_spatial_smoke_seed101_v3`. It contains `config.json`, `train_log.jsonl`, `validation_evaluation.jsonl`, `test_evaluation.jsonl`, `summary.json`, and `cbm_checkpoint.npz`. The run remains on the authorized 4090D workspace; the model weights and dataset stay local to that host.

Exact command:

```bash
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=$PWD vendor/openpi/.venv/bin/python scripts/train_cbm_libero.py \
  --dataset-root data/training_subset_spatial/dataset \
  --split-manifest data/training_subset_spatial/manifest.json \
  --checkpoint checkpoints/pi05_libero \
  --output-dir outputs/cbm_spatial_smoke_seed101_v3 \
  --steps 3 --candidate-count 4 --random-fraction 0.25 \
  --sa-reads 4 --sa-sweeps 3 --seed 101
```

The OpenPI source checkout has a documented local inference/training-runtime patch in `patches/openpi-no-lerobot-runtime.patch`: the CBM smoke does not use OpenPI's old LeRobot data loader, ALOHA simulator, or RLDS extras. The separately pinned LeRobot environment and dataset reader are used for LIBERO setup; candidate demonstrations are read directly from the pinned Parquet files.

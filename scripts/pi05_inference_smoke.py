"""Measure batch-one π0.5-LIBERO inference with an explicit Gaussian source."""

from __future__ import annotations

import argparse
import json
import threading
import time

import numpy as np
import pynvml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")

    from openpi.policies import libero_policy, policy_config
    from openpi.training import config as train_config

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu)
    stop = threading.Event()
    peak_used = [pynvml.nvmlDeviceGetMemoryInfo(handle).used]

    def sample_memory() -> None:
        while not stop.wait(0.05):
            peak_used[0] = max(
                peak_used[0], pynvml.nvmlDeviceGetMemoryInfo(handle).used
            )

    monitor = threading.Thread(target=sample_memory, daemon=True)
    monitor.start()
    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    load_start = time.perf_counter()
    config = train_config.get_config("pi05_libero")
    policy = policy_config.create_trained_policy(config, args.checkpoint)
    load_seconds = time.perf_counter() - load_start
    example = libero_policy.make_libero_example()

    def infer(noise: np.ndarray) -> tuple[dict, float, float]:
        start = time.perf_counter()
        result = policy.infer(example, noise=noise)
        wall_ms = (time.perf_counter() - start) * 1000.0
        return result, result["policy_timing"]["infer_ms"], wall_ms

    first_noise = rng.standard_normal((10, 32), dtype=np.float32)
    first, _, _ = infer(first_noise)
    model_durations = []
    wall_durations = []
    for _ in range(args.runs):
        noise = rng.standard_normal((10, 32), dtype=np.float32)
        _, model_ms, wall_ms = infer(noise)
        model_durations.append(model_ms)
        wall_durations.append(wall_ms)
    stop.set()
    monitor.join()
    peak_used[0] = max(peak_used[0], pynvml.nvmlDeviceGetMemoryInfo(handle).used)
    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    gpu_name = pynvml.nvmlDeviceGetName(handle)
    pynvml.nvmlShutdown()
    print(
        json.dumps(
            {
                "config": "pi05_libero",
                "checkpoint": args.checkpoint,
                "seed": args.seed,
                "batch_size": 1,
                "internal_noise_shape": [10, 32],
                "returned_action_shape": list(first["actions"].shape),
                "flow_integration_steps": 10,
                "checkpoint_load_seconds": load_seconds,
                "policy_model_inference_ms": model_durations,
                "policy_model_inference_ms_mean": float(np.mean(model_durations)),
                "policy_end_to_end_ms": wall_durations,
                "policy_end_to_end_ms_mean": float(np.mean(wall_durations)),
                "gpu_index": args.gpu,
                "gpu_name": gpu_name.decode()
                if isinstance(gpu_name, bytes)
                else gpu_name,
                "gpu_total_mib": info.total // (1024 * 1024),
                "gpu_used_mib_after": info.used // (1024 * 1024),
                "gpu_peak_used_mib": peak_used[0] // (1024 * 1024),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

"""Run a seeded reset and short zero-action smoke rollout in the HF LIBERO environment."""

from __future__ import annotations

import argparse
import builtins
import json
import os
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--resolution", type=int, default=128)
    args = parser.parse_args()
    if args.steps < 1 or args.resolution < 32:
        parser.error("--steps must be positive and --resolution at least 32")

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")
    os.environ.setdefault(
        "LIBERO_CONFIG_PATH", str(Path.home() / ".cache/boltzflow/libero")
    )
    builtins.input = lambda *_args, **_kwargs: "n"

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    np.random.seed(args.seed)
    suite = benchmark.get_benchmark_dict()[args.suite]()
    if not 0 <= args.task_id < suite.n_tasks:
        parser.error(f"task id must be in [0,{suite.n_tasks - 1}]")
    task = suite.get_task(args.task_id)
    task_file = (
        Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    )
    env = OffScreenRenderEnv(
        bddl_file_name=str(task_file),
        camera_heights=args.resolution,
        camera_widths=args.resolution,
    )
    try:
        env.seed(args.seed)
        env.reset()
        initial_states = suite.get_task_init_states(args.task_id)
        observations = env.set_init_state(initial_states[0])
        action = np.asarray([0.0] * 6 + [-1.0], dtype=np.float32)
        done = False
        for _ in range(args.steps):
            observations, _, done, info = env.step(action)
        print(
            json.dumps(
                {
                    "suite": args.suite,
                    "task_id": args.task_id,
                    "task_name": task.name,
                    "language": task.language,
                    "seed": args.seed,
                    "initial_state_count": len(initial_states),
                    "steps": args.steps,
                    "action_shape": list(action.shape),
                    "observation_shapes": {
                        key: list(value.shape)
                        for key, value in observations.items()
                        if hasattr(value, "shape")
                    },
                    "done": bool(done),
                    "info": info,
                },
                sort_keys=True,
                default=str,
            )
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()

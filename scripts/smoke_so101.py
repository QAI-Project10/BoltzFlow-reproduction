"""Run a fixed-seed reset and short non-visual rollout of Isaac Lab's SO-101 stack task."""

from __future__ import annotations

import argparse
import json

from isaaclab.app import add_launcher_args, launch_simulation

TASK_ID = "IsaacContrib-Stack-Cube-SO101-v0"


def shape_tree(value):
    if isinstance(value, dict):
        return {key: shape_tree(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [shape_tree(item) for item in value]
    return list(value.shape) if hasattr(value, "shape") else type(value).__name__


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--num_envs", type=int, default=1)
    add_launcher_args(parser)
    args, overrides = parser.parse_known_args()
    if args.steps < 1 or args.num_envs != 1:
        parser.error("smoke check requires --steps >= 1 and --num_envs 1")

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    import torch
    from isaaclab_tasks.utils import parse_env_cfg

    env_cfg = parse_env_cfg(
        TASK_ID, device=args.device, num_envs=args.num_envs, overrides=overrides
    )
    with launch_simulation(env_cfg, args):
        env = gym.make(TASK_ID, cfg=env_cfg).unwrapped
        try:
            observations, _ = env.reset(seed=args.seed)
            reset_reference = {
                key: observations["policy"][key].clone()
                for key in ("joint_pos", "cube_positions")
            }
            observations, _ = env.reset(seed=args.seed)
            reset_reproducible = all(
                torch.equal(reset_reference[key], observations["policy"][key])
                for key in reset_reference
            )
            action = torch.zeros_like(env.action_manager.action)
            final = None
            for _ in range(args.steps):
                observations, _, terminated, truncated, info = env.step(action)
                final = {
                    "terminated": terminated.tolist(),
                    "truncated": truncated.tolist(),
                }
            print(
                json.dumps(
                    {
                        "task": TASK_ID,
                        "seed": args.seed,
                        "steps": args.steps,
                        "physics_dt_s": env_cfg.sim.dt,
                        "decimation": env_cfg.decimation,
                        "control_hz": 1.0 / (env_cfg.sim.dt * env_cfg.decimation),
                        "action_shape": list(action.shape),
                        "observation_shapes": shape_tree(observations),
                        "same_seed_reset_reproducible": reset_reproducible,
                        "final_done": final,
                        "info_keys": sorted(info),
                    },
                    sort_keys=True,
                )
            )
        finally:
            env.close()


if __name__ == "__main__":
    main()

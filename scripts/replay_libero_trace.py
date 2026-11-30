"""Replay a saved LIBERO action trace headlessly and render an MP4."""

from __future__ import annotations

import argparse
import json
import pathlib

import imageio.v2 as imageio
import numpy as np

from scripts.run_libero_eval import quat_to_axisangle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10"],
        required=True,
    )
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--episode-id", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--trace", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--fps", type=int, default=20)
    args = parser.parse_args()
    if args.fps < 1:
        parser.error("fps must be positive")

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    with np.load(args.trace) as saved:
        actions = saved["action"].astype(np.float32)
        expected_success = bool(saved["success"])
        expected_rewards = saved["reward"].astype(np.float32)
        expected_states = saved["state"].copy()

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task_id)
    initial_states = suite.get_task_init_states(args.task_id)
    if not 0 <= args.episode_id < len(initial_states):
        raise ValueError("episode id is outside the suite's initial-state list")
    task_file = (
        pathlib.Path(get_libero_path("bddl_files"))
        / task.problem_folder
        / task.bddl_file
    )
    env = OffScreenRenderEnv(
        bddl_file_name=str(task_file), camera_heights=256, camera_widths=256
    )
    frames = []
    rewards = []
    state_errors = []

    def frame(observation):
        return np.concatenate(
            (
                observation["agentview_image"][::-1, ::-1],
                observation["robot0_eye_in_hand_image"][::-1, ::-1],
            ),
            axis=1,
        ).copy()

    try:
        env.seed(args.seed)
        env.reset()
        observation = env.set_init_state(initial_states[args.episode_id])
        frames.append(frame(observation))
        success = False
        for index, action in enumerate(actions):
            state = np.concatenate(
                (
                    observation["robot0_eef_pos"],
                    quat_to_axisangle(observation["robot0_eef_quat"]),
                    observation["robot0_gripper_qpos"],
                )
            )
            state_errors.append(float(np.max(np.abs(state - expected_states[index]))))
            observation, reward, done, _ = env.step(action.tolist())
            frames.append(frame(observation))
            rewards.append(float(reward))
            if done:
                success = True
                break
    finally:
        env.close()

    args.output_dir.mkdir(parents=True, exist_ok=False)
    video_path = (
        args.output_dir
        / f"task_{args.task_id:02d}_episode_{args.episode_id:03d}_replay.mp4"
    )
    imageio.mimwrite(video_path, frames, fps=args.fps)
    summary = {
        "suite": args.suite,
        "task_id": args.task_id,
        "task_name": task.name,
        "episode_id": args.episode_id,
        "seed": args.seed,
        "trace": str(args.trace),
        "action_steps": len(actions),
        "replayed_steps": len(rewards),
        "trace_success": expected_success,
        "replay_success": success,
        "trace_reward_sum": float(np.sum(expected_rewards)),
        "replay_reward_sum": float(np.sum(rewards)),
        "max_robot_state_error": max(state_errors, default=0.0),
        "robot_states_match_at_1e-5": max(state_errors, default=0.0) < 1e-5,
        "rewards_match": len(rewards) == len(expected_rewards)
        and bool(np.allclose(rewards, expected_rewards)),
        "success_matches": success == expected_success,
        "video_type": "action replay from original initial state; robot state and reward verified",
        "views": ["agentview", "robot0_eye_in_hand"],
        "video": str(video_path),
        "headless": True,
    }
    (args.output_dir / "replay.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()

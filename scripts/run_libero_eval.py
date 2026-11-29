"""Run a reproducible LIBERO Gaussian-source evaluation through an OpenPI policy server."""

from __future__ import annotations

import argparse
import collections
import json
import logging
import math
import pathlib
import subprocess
import time

import imageio
import numpy as np

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
logger = logging.getLogger(__name__)


def git_revision(path: pathlib.Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def quat_to_axisangle(quat: np.ndarray) -> np.ndarray:
    quat = np.array(quat, copy=True)
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    denominator = np.sqrt(max(0.0, 1.0 - quat[3] * quat[3]))
    if math.isclose(denominator, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / denominator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--suite",
        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10"],
        default="libero_spatial",
    )
    parser.add_argument("--trials-per-task", type=int, default=50)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--checkpoint-repo", default="ryanhoangt/pi05_libero")
    parser.add_argument(
        "--checkpoint-revision", default="d67f3402666f323311f357b8f6dd4383415e12af"
    )
    parser.add_argument("--record-video", action="store_true")
    args = parser.parse_args()
    if args.trials_per_task < 1 or args.replan_steps < 1 or args.resolution < 32:
        parser.error("trials, replan steps, and resolution must be positive")

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    logging.basicConfig(level=logging.INFO)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    trace_dir = args.output_dir / "episodes"
    video_dir = args.output_dir / "videos"
    trace_dir.mkdir()
    if args.record_video:
        video_dir.mkdir()

    project_root = pathlib.Path(__file__).resolve().parents[1]
    metadata = {
        "suite": args.suite,
        "trials_per_task": args.trials_per_task,
        "seed": args.seed,
        "policy": "OpenPI pi05_libero",
        "source": "Gaussian initial noise",
        "noise_shape": [10, 32],
        "flow_steps": 10,
        "action_dimensions_returned": 7,
        "replan_steps": args.replan_steps,
        "checkpoint_repo": args.checkpoint_repo,
        "checkpoint_revision": args.checkpoint_revision,
        "project_commit": git_revision(project_root),
        "openpi_commit": git_revision(project_root / "vendor/openpi"),
        "lerobot_commit": git_revision(project_root / "vendor/lerobot"),
        "libero_checkout_commit": git_revision(project_root / "vendor/LIBERO"),
        "command_args": vars(args) | {"output_dir": str(args.output_dir)},
    }
    (args.output_dir / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")

    suites = benchmark.get_benchmark_dict()
    suite = suites[args.suite]()
    client = WebsocketClientPolicy(args.host, args.port)
    limits = {
        "libero_spatial": 220,
        "libero_object": 280,
        "libero_goal": 300,
        "libero_10": 520,
    }
    maximum_steps = limits[args.suite]
    task_results = []
    result_path = args.output_dir / "episode_results.jsonl"

    with result_path.open("w", encoding="utf-8") as result_file:
        for task_id in range(suite.n_tasks):
            task = suite.get_task(task_id)
            initial_states = suite.get_task_init_states(task_id)
            task_file = (
                pathlib.Path(get_libero_path("bddl_files"))
                / task.problem_folder
                / task.bddl_file
            )
            env = OffScreenRenderEnv(
                bddl_file_name=str(task_file),
                camera_heights=256,
                camera_widths=256,
            )
            task_successes = 0
            try:
                env.seed(args.seed)
                for episode_id in range(args.trials_per_task):
                    episode_start = time.perf_counter()
                    env.reset()
                    obs = env.set_init_state(initial_states[episode_id])
                    action_plan: collections.deque = collections.deque()
                    trace_states = []
                    trace_actions = []
                    trace_rewards = []
                    policy_latency_ms = []
                    replay_images = []
                    success = False
                    error = None
                    policy_calls = 0

                    for step in range(maximum_steps + args.num_steps_wait):
                        state = np.concatenate(
                            (
                                obs["robot0_eef_pos"],
                                quat_to_axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"],
                            )
                        )
                        if step < args.num_steps_wait:
                            action = np.asarray(LIBERO_DUMMY_ACTION, dtype=np.float32)
                        else:
                            img = image_tools.convert_to_uint8(
                                image_tools.resize_with_pad(
                                    np.ascontiguousarray(
                                        obs["agentview_image"][::-1, ::-1]
                                    ),
                                    args.resolution,
                                    args.resolution,
                                )
                            )
                            wrist_img = image_tools.convert_to_uint8(
                                image_tools.resize_with_pad(
                                    np.ascontiguousarray(
                                        obs["robot0_eye_in_hand_image"][::-1, ::-1]
                                    ),
                                    args.resolution,
                                    args.resolution,
                                )
                            )
                            if args.record_video:
                                replay_images.append(img)
                            if not action_plan:
                                request = {
                                    "observation/image": img,
                                    "observation/wrist_image": wrist_img,
                                    "observation/state": state,
                                    "prompt": str(task.language),
                                }
                                inference_start = time.perf_counter()
                                response = client.infer(request)
                                policy_latency_ms.append(
                                    (time.perf_counter() - inference_start) * 1000.0
                                )
                                policy_calls += 1
                                action_chunk = response["actions"]
                                if len(action_chunk) < args.replan_steps:
                                    raise ValueError(
                                        "policy action chunk shorter than replan_steps"
                                    )
                                action_plan.extend(action_chunk[: args.replan_steps])
                            action = np.asarray(action_plan.popleft(), dtype=np.float32)

                        obs, reward, done, _ = env.step(action.tolist())
                        trace_states.append(state.astype(np.float32))
                        trace_actions.append(action.astype(np.float32))
                        trace_rewards.append(float(reward))
                        if done:
                            success = True
                            break

                    episode_seconds = time.perf_counter() - episode_start
                    trace_path = (
                        trace_dir / f"task_{task_id:02d}_episode_{episode_id:03d}.npz"
                    )
                    np.savez_compressed(
                        trace_path,
                        state=np.stack(trace_states),
                        action=np.stack(trace_actions),
                        reward=np.asarray(trace_rewards, dtype=np.float32),
                        success=np.asarray(success),
                    )
                    video_path = None
                    if args.record_video and replay_images:
                        video_path = (
                            video_dir
                            / f"task_{task_id:02d}_episode_{episode_id:03d}_{'success' if success else 'failure'}.mp4"
                        )
                        imageio.mimwrite(video_path, replay_images, fps=10)

                    record = {
                        "suite": args.suite,
                        "task_id": task_id,
                        "task_name": task.name,
                        "instruction": task.language,
                        "episode_id": episode_id,
                        "seed": args.seed,
                        "initial_state_id": episode_id,
                        "success": success,
                        "steps": len(trace_actions),
                        "policy_calls": policy_calls,
                        "policy_latency_ms_mean": float(np.mean(policy_latency_ms))
                        if policy_latency_ms
                        else None,
                        "episode_seconds": episode_seconds,
                        "trace": str(trace_path.relative_to(args.output_dir)),
                        "video": str(video_path.relative_to(args.output_dir))
                        if video_path
                        else None,
                        "error": error,
                    }
                    result_file.write(json.dumps(record, sort_keys=True) + "\n")
                    result_file.flush()
                    task_successes += int(success)
                    task_results.append(record)
                    logger.info(
                        "task=%d episode=%d success=%s steps=%d policy_calls=%d",
                        task_id,
                        episode_id,
                        success,
                        len(trace_actions),
                        policy_calls,
                    )
            finally:
                env.close()
            logger.info(
                "task=%d success_rate=%.4f",
                task_id,
                task_successes / args.trials_per_task,
            )

    successes = sum(record["success"] for record in task_results)
    summary = {
        "suite": args.suite,
        "tasks": suite.n_tasks,
        "trials_per_task": args.trials_per_task,
        "episodes": len(task_results),
        "successes": successes,
        "success_rate": successes / len(task_results),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()

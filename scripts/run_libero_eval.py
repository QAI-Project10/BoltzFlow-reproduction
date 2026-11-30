"""Run reproducible Gaussian and Boltz-Flow source evaluations on LIBERO."""

from __future__ import annotations

import argparse
import collections
import json
import logging
import math
import pathlib
import signal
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


def load_completed_records(
    output_dir: pathlib.Path,
    suite: str,
    task_ids: list[int],
    trials_per_task: int,
    seed: int,
) -> list[dict]:
    result_path = output_dir / "episode_results.jsonl"
    records = [
        json.loads(line)
        for line in result_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    allowed_tasks = set(task_ids)
    keys = set()
    expected_traces = set()
    for record in records:
        key = (record["task_id"], record["episode_id"])
        if key in keys:
            raise ValueError(f"duplicate episode result: {key}")
        if (
            record["suite"] != suite
            or record["seed"] != seed
            or record["task_id"] not in allowed_tasks
            or not 0 <= record["episode_id"] < trials_per_task
        ):
            raise ValueError(f"episode record does not match this run: {key}")
        trace = output_dir / record["trace"]
        if not trace.is_file():
            raise ValueError(f"missing trace for completed episode {key}: {trace}")
        keys.add(key)
        expected_traces.add(trace.resolve())

    actual_traces = {path.resolve() for path in (output_dir / "episodes").glob("*.npz")}
    if actual_traces != expected_traces:
        raise ValueError("episode trace files do not match the completed JSONL records")
    return records


def write_run_status(output_dir: pathlib.Path, status: dict) -> None:
    temporary_path = output_dir / ".run_status.json.tmp"
    temporary_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(output_dir / "run_status.json")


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
    parser.add_argument("--replan-steps", type=int, default=10)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-repo", default="ryanhoangt/pi05_libero")
    parser.add_argument(
        "--checkpoint-revision", default="d67f3402666f323311f357b8f6dd4383415e12af"
    )
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--task-ids", type=int, nargs="+")
    parser.add_argument(
        "--source",
        choices=["gaussian", "random", "random_candidate", "cbm_sa"],
        default="gaussian",
    )
    parser.add_argument("--cbm-checkpoint", type=pathlib.Path)
    parser.add_argument("--candidate-count", type=int, default=8)
    parser.add_argument("--random-fraction", type=float, default=0.25)
    parser.add_argument("--sa-reads", type=int, default=8)
    parser.add_argument("--sa-sweeps", type=int, default=10)
    parser.add_argument("--sa-initial-temperature", type=float, default=5.0)
    parser.add_argument("--sa-final-temperature", type=float, default=0.05)
    args = parser.parse_args()
    if args.trials_per_task < 1 or args.replan_steps < 1 or args.resolution < 32:
        parser.error("trials, replan steps, and resolution must be positive")
    if args.source in {"random_candidate", "cbm_sa"} and args.cbm_checkpoint is None:
        parser.error("--cbm-checkpoint is required for model-based candidate sources")
    if args.candidate_count < 1 or not 0 <= args.random_fraction <= 1:
        parser.error("candidate count must be positive and random fraction in [0,1]")

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    logging.basicConfig(level=logging.INFO)
    np.random.seed(args.seed)
    suites = benchmark.get_benchmark_dict()
    suite = suites[args.suite]()
    task_ids = (
        args.task_ids if args.task_ids is not None else list(range(suite.n_tasks))
    )
    if any(task_id < 0 or task_id >= suite.n_tasks for task_id in task_ids):
        parser.error(f"task ids must be between 0 and {suite.n_tasks - 1}")
    client = WebsocketClientPolicy(args.host, args.port)
    from boltzflow.noise import decode_gray_noise

    capabilities = client.get_server_metadata().get("boltzflow_extensions", [])
    required = {"noise"}
    if args.source in {"random_candidate", "cbm_sa"}:
        required.add("condition")
        from boltzflow.candidates import generate_candidates
        from boltzflow.energy import binary_quadratic_from_full
        from boltzflow.sa import simulated_annealing
    if not required.issubset(capabilities):
        raise RuntimeError(
            f"server lacks Boltz-Flow extensions {sorted(required - set(capabilities))}; "
            "start scripts/serve_boltzflow_policy.py"
        )
    trace_dir = args.output_dir / "episodes"
    video_dir = args.output_dir / "videos"
    if args.resume:
        if not args.output_dir.is_dir() or not trace_dir.is_dir():
            parser.error("--resume requires an existing run directory and episodes/")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        trace_dir.mkdir()
    if args.record_video:
        video_dir.mkdir(exist_ok=args.resume)

    project_root = pathlib.Path(__file__).resolve().parents[1]
    metadata = {
        "suite": args.suite,
        "trials_per_task": args.trials_per_task,
        "seed": args.seed,
        "policy": "OpenPI pi05_libero",
        "robot": "Franka Panda, single arm (LIBERO)",
        "source": args.source,
        "source_description": {
            "gaussian": "seeded standard-normal noise",
            "random": "uniform random 980-bit source decoded to Gaussian quantiles",
            "random_candidate": "uniform selection from SA-low-energy and random mixed pool",
            "cbm_sa": "minimum-energy state from classical simulated annealing",
        }[args.source],
        "noise_shape": [10, 32],
        "noise_seed_scheme": "default_rng(seed + task_id * 100000 + episode_id), advanced once per policy query",
        "flow_steps": 10,
        "action_dimensions_returned": 7,
        "replan_steps": args.replan_steps,
        "checkpoint_repo": args.checkpoint_repo,
        "checkpoint_revision": args.checkpoint_revision,
        "project_commit": git_revision(project_root),
        "openpi_commit": git_revision(project_root / "vendor/openpi"),
        "lerobot_commit": git_revision(project_root / "vendor/lerobot"),
        "libero_checkout_commit": git_revision(project_root / "vendor/LIBERO"),
        "command_args": {
            key: str(value) if isinstance(value, pathlib.Path) else value
            for key, value in vars(args).items()
            if key != "resume"
        },
    }
    cbm = None
    if args.source in {"random_candidate", "cbm_sa"}:
        with np.load(args.cbm_checkpoint) as checkpoint:
            cbm = {
                "bias": checkpoint["bias"].copy(),
                "coupling": checkpoint["coupling"].copy(),
            }
        metadata["cbm_checkpoint"] = str(args.cbm_checkpoint)
        metadata["solver"] = "classical SA"
    config_path = args.output_dir / "config.json"
    summary_path = args.output_dir / "summary.json"
    if args.resume:
        if summary_path.exists():
            parser.error("cannot resume a run that already has summary.json")
        if not config_path.is_file() or json.loads(config_path.read_text()) != metadata:
            parser.error("resume config does not exactly match the existing run")
        task_results = load_completed_records(
            args.output_dir,
            args.suite,
            task_ids,
            args.trials_per_task,
            args.seed,
        )
    else:
        config_path.write_text(json.dumps(metadata, indent=2) + "\n")
        task_results = []

    limits = {
        "libero_spatial": 220,
        "libero_object": 280,
        "libero_goal": 300,
        "libero_10": 520,
    }
    maximum_steps = limits[args.suite]
    result_path = args.output_dir / "episode_results.jsonl"
    completed_keys = {
        (record["task_id"], record["episode_id"]) for record in task_results
    }
    run_status = {
        "status": "running",
        "suite": args.suite,
        "source": args.source,
        "seed": args.seed,
        "replan_steps": args.replan_steps,
        "episodes_expected": len(task_ids) * args.trials_per_task,
        "episodes_recorded": len(task_results),
        "successes_recorded": sum(record["success"] for record in task_results),
        "complete_benchmark_summary": False,
        "resume_supported": True,
    }
    write_run_status(args.output_dir, run_status)

    def handle_interrupt(signum, frame):
        run_status["status"] = "interrupted"
        write_run_status(args.output_dir, run_status)
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, handle_interrupt)
    signal.signal(signal.SIGTERM, handle_interrupt)

    result_mode = "a" if args.resume else "w"
    with result_path.open(result_mode, encoding="utf-8") as result_file:
        for task_id in task_ids:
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
            task_successes = sum(
                record["success"]
                for record in task_results
                if record["task_id"] == task_id
            )
            try:
                env.seed(args.seed)
                for episode_id in range(args.trials_per_task):
                    if (task_id, episode_id) in completed_keys:
                        continue
                    episode_start = time.perf_counter()
                    env.reset()
                    obs = env.set_init_state(initial_states[episode_id])
                    initial_sim_state = env.get_sim_state().copy()
                    model_xml = env.sim.model.get_xml()
                    sim_states = [initial_sim_state]
                    action_plan: collections.deque = collections.deque()
                    trace_states = []
                    trace_actions = []
                    trace_rewards = []
                    policy_latency_ms = []
                    solver_latency_ms = []
                    condition_latency_ms = []
                    replay_images = []
                    success = False
                    error = None
                    policy_calls = 0
                    noise_rng = np.random.default_rng(
                        args.seed + task_id * 100_000 + episode_id
                    )

                    for step in range(maximum_steps + args.num_steps_wait):
                        if args.record_video:
                            replay_images.append(
                                np.concatenate(
                                    (
                                        obs["agentview_image"][::-1, ::-1],
                                        obs["robot0_eye_in_hand_image"][::-1, ::-1],
                                    ),
                                    axis=1,
                                ).copy()
                            )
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
                            if not action_plan:
                                request = {
                                    "observation/image": img,
                                    "observation/wrist_image": wrist_img,
                                    "observation/state": state,
                                    "prompt": str(task.language),
                                }
                                if args.source == "gaussian":
                                    request["boltzflow_noise"] = (
                                        noise_rng.standard_normal(
                                            (10, 32), dtype=np.float32
                                        )
                                    )
                                elif args.source == "random":
                                    bits = noise_rng.integers(
                                        0, 2, size=(980,), dtype=np.uint8
                                    )
                                    request["boltzflow_noise"] = decode_gray_noise(
                                        bits, 10, 7, 14, 32, rng=noise_rng
                                    ).astype(np.float32)
                                elif args.source in {"random_candidate", "cbm_sa"}:
                                    condition_request = request | {
                                        "boltzflow_condition_only": True
                                    }
                                    condition_start = time.perf_counter()
                                    condition = client.infer(condition_request)[
                                        "condition"
                                    ]
                                    condition_latency_ms.append(
                                        (time.perf_counter() - condition_start) * 1000.0
                                    )
                                    solver_start = time.perf_counter()
                                    reads = max(
                                        args.sa_reads,
                                        args.candidate_count
                                        - round(
                                            args.candidate_count * args.random_fraction
                                        ),
                                    )
                                    _, linear, pair = binary_quadratic_from_full(
                                        condition, cbm["bias"], cbm["coupling"]
                                    )
                                    spins, energies = simulated_annealing(
                                        linear,
                                        pair,
                                        reads=reads,
                                        sweeps=args.sa_sweeps,
                                        initial_temperature=args.sa_initial_temperature,
                                        final_temperature=args.sa_final_temperature,
                                        seed=args.seed
                                        + task_id * 100_000
                                        + episode_id
                                        + step,
                                    )
                                    solver_latency_ms.append(
                                        (time.perf_counter() - solver_start) * 1000.0
                                    )
                                    order = np.argsort(energies)
                                    low_bits = ((spins[order] + 1) // 2).astype(
                                        np.uint8
                                    )
                                    hidden, _, _ = generate_candidates(
                                        low_bits,
                                        count=args.candidate_count,
                                        random_fraction=args.random_fraction,
                                        hidden_dim=980,
                                        rng=noise_rng,
                                    )
                                    if args.source == "cbm_sa":
                                        selected_bits = low_bits[0]
                                    else:
                                        selected_bits = hidden[
                                            int(noise_rng.integers(len(hidden)))
                                        ]
                                    request["boltzflow_noise"] = decode_gray_noise(
                                        selected_bits,
                                        10,
                                        7,
                                        14,
                                        32,
                                        rng=noise_rng,
                                    ).astype(np.float32)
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
                        sim_states.append(env.get_sim_state().copy())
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
                        initial_sim_state=initial_sim_state,
                        sim_state=np.stack(sim_states),
                        model_xml=np.asarray(model_xml),
                    )
                    video_path = None
                    if args.record_video and replay_images:
                        video_path = (
                            video_dir
                            / f"task_{task_id:02d}_episode_{episode_id:03d}_{'success' if success else 'failure'}.mp4"
                        )
                        replay_images.append(
                            np.concatenate(
                                (
                                    obs["agentview_image"][::-1, ::-1],
                                    obs["robot0_eye_in_hand_image"][::-1, ::-1],
                                ),
                                axis=1,
                            ).copy()
                        )
                        imageio.mimwrite(video_path, replay_images, fps=20)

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
                        "solver_latency_ms_mean": float(np.mean(solver_latency_ms))
                        if solver_latency_ms
                        else None,
                        "condition_latency_ms_mean": float(
                            np.mean(condition_latency_ms)
                        )
                        if condition_latency_ms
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
                    completed_keys.add((task_id, episode_id))
                    run_status["episodes_recorded"] = len(task_results)
                    run_status["successes_recorded"] = sum(
                        item["success"] for item in task_results
                    )
                    write_run_status(args.output_dir, run_status)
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
        "tasks": len(task_ids),
        "trials_per_task": args.trials_per_task,
        "episodes": len(task_results),
        "successes": successes,
        "success_rate": successes / len(task_results),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    run_status["status"] = "complete"
    run_status["complete_benchmark_summary"] = True
    write_run_status(args.output_dir, run_status)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()

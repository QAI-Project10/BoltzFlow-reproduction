"""Summarize a completed run_libero_eval.py experiment without dropping episodes."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path)
    args = parser.parse_args()

    config = json.loads((args.run_dir / "config.json").read_text())
    summary = json.loads((args.run_dir / "summary.json").read_text())
    records = [
        json.loads(line)
        for line in (args.run_dir / "episode_results.jsonl").read_text().splitlines()
        if line
    ]
    validate_completed_records(config, summary, records)

    by_task: dict[int, list[dict]] = {}
    for record in records:
        by_task.setdefault(record["task_id"], []).append(record)
    per_task = []
    for task_id, task_records in sorted(by_task.items()):
        successes = sum(record["success"] for record in task_records)
        latency = [
            record["policy_latency_ms_mean"]
            for record in task_records
            if record["policy_latency_ms_mean"] is not None
        ]
        per_task.append(
            {
                "task_id": task_id,
                "task_name": task_records[0]["task_name"],
                "successes": successes,
                "episodes": len(task_records),
                "success_rate": successes / len(task_records),
                "efficiency": efficiency_metrics(task_records),
                "mean_policy_call_latency_ms": statistics.mean(latency)
                if latency
                else None,
                "mean_solver_latency_ms": _mean_field(
                    task_records, "solver_latency_ms_mean"
                ),
                "mean_condition_latency_ms": _mean_field(
                    task_records, "condition_latency_ms_mean"
                ),
                "failed_episode_ids": [
                    record["episode_id"]
                    for record in task_records
                    if not record["success"]
                ],
            }
        )
    latencies = [
        record["policy_latency_ms_mean"]
        for record in records
        if record["policy_latency_ms_mean"] is not None
    ]
    solver_latencies = [
        record["solver_latency_ms_mean"]
        for record in records
        if record.get("solver_latency_ms_mean") is not None
    ]
    condition_latencies = [
        record["condition_latency_ms_mean"]
        for record in records
        if record.get("condition_latency_ms_mean") is not None
    ]
    result = {
        "classification": f"local {config['source']} benchmark result for {config['suite']} only",
        "project_commit": config["project_commit"],
        "openpi_commit": config["openpi_commit"],
        "lerobot_commit": config["lerobot_commit"],
        "libero_code_commit": config["libero_checkout_commit"],
        "checkpoint_repo": config["checkpoint_repo"],
        "checkpoint_revision": config["checkpoint_revision"],
        "policy_backend": "OpenPI JAX",
        "robot": config.get("robot", "Franka Panda, single arm (LIBERO)"),
        "suite": config["suite"],
        "tasks": summary["tasks"],
        "trials_per_task": summary["trials_per_task"],
        "seed": config["seed"],
        "source": config["source"],
        "noise_shape": config["noise_shape"],
        "prediction_horizon": config["flow_steps"],
        "execution_horizon": config["replan_steps"],
        "successes": summary["successes"],
        "episodes": summary["episodes"],
        "success_rate": summary["success_rate"],
        "efficiency": efficiency_metrics(records),
        "timing_note": "Episode wall time includes inference and simulator overhead; it is not simulated task duration. Latencies include initial compilation when present.",
        "mean_policy_call_latency_ms": statistics.mean(latencies)
        if latencies
        else None,
        "mean_solver_latency_ms": statistics.mean(solver_latencies)
        if solver_latencies
        else None,
        "mean_condition_latency_ms": statistics.mean(condition_latencies)
        if condition_latencies
        else None,
        "per_task": per_task,
        "failed_episodes": [
            {"task_id": record["task_id"], "episode_id": record["episode_id"]}
            for record in records
            if not record["success"]
        ],
        "raw_episode_records": str(args.run_dir / "episode_results.jsonl"),
        "per_episode_state_action_traces": str(args.run_dir / "episodes/*.npz"),
        "command_args": config["command_args"],
    }
    output = args.output or args.run_dir / "report.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "suite",
                    "successes",
                    "episodes",
                    "success_rate",
                    "mean_policy_call_latency_ms",
                )
            },
            sort_keys=True,
        )
    )


def _mean_field(records: list[dict], key: str) -> float | None:
    values = [record[key] for record in records if record.get(key) is not None]
    return statistics.mean(values) if values else None


def validate_completed_records(config: dict, summary: dict, records: list[dict]) -> None:
    task_ids = config["command_args"].get("task_ids")
    # All four supported evaluation suites contain ten tasks.
    task_ids = list(range(10)) if task_ids is None else task_ids
    expected = {
        (task_id, episode_id)
        for task_id in task_ids
        for episode_id in range(config["trials_per_task"])
    }
    actual = [(record["task_id"], record["episode_id"]) for record in records]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("incomplete or duplicate task/episode coverage")
    if any(
        record["suite"] != config["suite"] or record["seed"] != config["seed"]
        for record in records
    ):
        raise ValueError("record suite/seed differs from config")
    successes = sum(record["success"] for record in records)
    if (
        summary["episodes"] != len(records)
        or summary["successes"] != successes
        or summary["tasks"] != len(task_ids)
        or summary["trials_per_task"] != config["trials_per_task"]
        or summary["suite"] != config["suite"]
        or not math.isclose(summary["success_rate"], successes / len(records))
    ):
        raise ValueError("summary does not match raw episode results/config")


def efficiency_metrics(records: list[dict]) -> dict:
    successful = [record for record in records if record["success"]]
    return {
        "mean_steps_all_episodes": _mean_field(records, "steps"),
        "mean_steps_successful_episodes": _mean_field(successful, "steps"),
        "mean_policy_calls_all_episodes": _mean_field(records, "policy_calls"),
        "mean_policy_calls_successful_episodes": _mean_field(successful, "policy_calls"),
        "mean_episode_wall_seconds": _mean_field(records, "episode_seconds"),
    }


if __name__ == "__main__":
    main()

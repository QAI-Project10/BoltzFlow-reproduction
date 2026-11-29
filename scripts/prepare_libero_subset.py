"""Download a deterministic per-task LIBERO episode subset and write its split manifest."""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--episodes-per-task", type=int, default=5)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--suite", choices=["spatial", "all"], default="spatial")
    parser.add_argument("--repo-id", default="physical-intelligence/libero")
    parser.add_argument(
        "--revision", default="a4336d589d589045d1c56423ffdf3b88a0e19b1f"
    )
    args = parser.parse_args()
    if args.episodes_per_task < 3:
        parser.error(
            "at least 3 episodes per task are required for train/validation/test"
        )

    cache = pathlib.Path(
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            revision=args.revision,
            allow_patterns=[
                "meta/episodes.jsonl",
                "meta/tasks.jsonl",
                "meta/info.json",
            ],
        )
    )
    episodes = [
        json.loads(line)
        for line in (cache / "meta/episodes.jsonl").open(encoding="utf-8")
    ]
    task_rows = [
        json.loads(line) for line in (cache / "meta/tasks.jsonl").open(encoding="utf-8")
    ]
    task_names = {
        row["task"]
        for row in (task_rows[30:40] if args.suite == "spatial" else task_rows)
    }
    grouped: dict[str, list[dict]] = {task: [] for task in task_names}
    for episode in episodes:
        task = episode["tasks"][0]
        if task in grouped:
            grouped[task].append(episode)

    rng = np.random.default_rng(args.seed)
    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for task in sorted(grouped):
        candidates = sorted(grouped[task], key=lambda row: row["episode_index"])
        if len(candidates) < args.episodes_per_task:
            raise ValueError(f"task {task!r} has only {len(candidates)} demonstrations")
        selected = rng.choice(len(candidates), args.episodes_per_task, replace=False)
        selected_rows = [candidates[int(index)] for index in selected]
        for row in selected_rows[:-2]:
            splits["train"].append(row)
        splits["validation"].append(selected_rows[-2])
        splits["test"].append(selected_rows[-1])

    indices = sorted({row["episode_index"] for rows in splits.values() for row in rows})
    args.output_dir.mkdir(parents=True, exist_ok=False)
    patterns = ["meta/episodes.jsonl", "meta/tasks.jsonl", "meta/info.json"]
    patterns.extend(
        f"data/chunk-{index // 1000:03d}/episode_{index:06d}.parquet"
        for index in indices
    )
    dataset_root = pathlib.Path(
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            revision=args.revision,
            allow_patterns=patterns,
            local_dir=args.output_dir / "dataset",
            max_workers=8,
        )
    )
    manifest = {
        "repo_id": args.repo_id,
        "revision": args.revision,
        "suite": args.suite,
        "episodes_per_task": args.episodes_per_task,
        "seed": args.seed,
        "dataset_root": str(dataset_root),
        "train": splits["train"],
        "validation": splits["validation"],
        "test": splits["test"],
        "downloaded_episode_indices": indices,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "root": str(dataset_root),
                "episodes": len(indices),
                "splits": {k: len(v) for k, v in splits.items()},
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

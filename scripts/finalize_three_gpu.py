"""Validate all completed suite traces, export comparison videos, and hash return artifacts."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

from scripts.summarize_libero_eval import validate_completed_records


def main():
    root = Path(__file__).resolve().parents[1]
    assert root.is_relative_to(Path("/home/panhonghao"))
    out = root / "reports/video_comparison"
    out.mkdir(exist_ok=True)
    runs = [
        root / f"data/experiments/libero_cbm_sa_{s}_n50_seed{seed}_r10_threegpu"
        for s, seed in [("spatial", 101), ("object", 103), ("goal", 107)]
    ]
    while not all((r / "summary.json").exists() for r in runs):
        time.sleep(15)
    results = []
    candidates = {True: [], False: []}
    for run in runs:
        config = json.loads((run / "config.json").read_text())
        summary = json.loads((run / "summary.json").read_text())
        records = [
            json.loads(l)
            for l in (run / "episode_results.jsonl").read_text().splitlines()
        ]
        validate_completed_records(config, summary, records)
        assert len(list((run / "episodes").glob("*.npz"))) == 500
        baseline = (
            root
            / f"data/experiments/libero_gaussian_{config['suite'].removeprefix('libero_')}_n50_seed{config['seed']}_r10"
        )
        base = {
            (r["task_id"], r["episode_id"]): r
            for r in [
                json.loads(l)
                for l in (baseline / "episode_results.jsonl").read_text().splitlines()
            ]
        }
        for row in records:
            assert (run / row["video"]).is_file()
            with np.load(run / row["trace"]) as trace:
                assert bool(trace["success"]) == row["success"]
                assert len(trace["action"]) == row["steps"]
                assert len(trace["sim_state"]) == row["steps"] + 1
                assert "model_xml" in trace.files
            candidates[row["success"]].append(
                (run, row, base[(row["task_id"], row["episode_id"])])
            )
        results.append(
            {
                "suite": config["suite"],
                "episodes": 500,
                "successes": summary["successes"],
                "success_rate": summary["success_rate"],
                "gaussian_successes": sum(r["success"] for r in base.values()),
                "gaussian_success_rate": sum(r["success"] for r in base.values()) / 500,
                "delta_percentage_points": 100
                * (
                    summary["success_rate"]
                    - sum(r["success"] for r in base.values()) / 500
                ),
                "cbm_only_successes": sum(
                    r["success"]
                    and not base[(r["task_id"], r["episode_id"])]["success"]
                    for r in records
                ),
                "gaussian_only_successes": sum(
                    not r["success"]
                    and base[(r["task_id"], r["episode_id"])]["success"]
                    for r in records
                ),
                "trace_validation": "PASS",
                "cbm_training": "1000-step Spatial pilot; Object/Goal cross-suite generalization",
            }
        )
    exports = {}
    for success, name in [(True, "CBM_SA_success"), (False, "CBM_SA_failure")]:
        if not candidates[success]:
            exports[name] = {
                "status": "not observed",
                "reason": f"No episode with success={success}; no fabricated video",
            }
            continue
        # Prefer opposite outcomes under the existing Gaussian benchmark protocol.
        pool = sorted(
            candidates[success], key=lambda v: v[1]["success"] == v[2]["success"]
        )
        run, row, baseline = pool[0]
        shutil.copy2(run / row["video"], out / f"{name}.mp4")
        exports[name] = row | {
            "run_dir": str(run),
            "video_type": "direct RGB recording during formal CBM+SA evaluation",
            "baseline_success_same_episode": baseline["success"],
            "exported_video": f"{name}.mp4",
        }
    (out / "cbm_video_index.json").write_text(json.dumps(exports, indent=2) + "\n")
    while not (out / "gaussian_recording_complete.json").exists():
        time.sleep(15)
    exports.update(json.loads((out / "gaussian_video_index.json").read_text()))
    (out / "video_index.json").write_text(json.dumps(exports, indent=2) + "\n")
    acceptance = {
        "status": "PASS"
        if all(
            (out / f"{n}.mp4").is_file()
            for n in [
                "Gaussian_success",
                "Gaussian_failure",
                "CBM_SA_success",
                "CBM_SA_failure",
            ]
        )
        else "INCOMPLETE_VIDEO_CLASSES",
        "suites": results,
        "videos": exports,
        "comparison_note": "Gaussian videos are diagnostic reruns; CBM videos are direct formal-run recordings. Consult suite/task/episode metadata before interpreting as a matched pair.",
        "metric_hardware_note": "Historical Gaussian used local RTX 5070 Ti; current CBM uses remote RTX 4090D. Wall latency differences are not a controlled method-only comparison.",
    }
    (root / "reports/three_gpu_acceptance.json").write_text(
        json.dumps(acceptance, indent=2) + "\n"
    )
    files = []
    for d in runs + [out]:
        files.extend(p for p in d.rglob("*") if p.is_file())
    files.extend(p for p in (root / "logs").glob("*threegpu*") if p.is_file())
    files.extend(p for p in (root / "reports").glob("*threegpu.json") if p.is_file())
    files.append(root / "reports/three_gpu_acceptance.json")
    manifest = {}
    for p in files:
        assert p.resolve().is_relative_to(Path("/home/panhonghao"))
        manifest[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (root / "reports/three_gpu_return_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()

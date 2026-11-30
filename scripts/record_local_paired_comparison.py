"""Record local Gaussian and export four videos from the same Goal task."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    run = root / "data/experiments/libero_gaussian_goal_task02_local_video_seed107_r10"
    out = root / "reports/video_comparison/paired_goal_task02"
    out.mkdir(parents=True, exist_ok=True)
    logdir = root / "outputs/local_paired_goal_task02"
    logdir.mkdir(parents=True, exist_ok=True)
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": "0",
        "MUJOCO_EGL_DEVICE_ID": "0",
        "MUJOCO_GL": "egl",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "LIBERO_CONFIG_PATH": "/home/booster/.cache/boltzflow/libero",
        "OPENPI_DATA_HOME": "/home/booster/.cache/openpi",
        "PYTHONPATH": ":".join(
            str(root / p)
            for p in [
                "",
                "vendor/openpi/src",
                "vendor/openpi/scripts",
                "vendor/openpi/packages/openpi-client/src",
            ]
        ),
    }
    checkpoint = "/home/booster/.cache/huggingface/hub/models--ryanhoangt--pi05_libero/snapshots/d67f3402666f323311f357b8f6dd4383415e12af"
    server_command = [
        str(root / "vendor/openpi/.venv/bin/python"),
        "scripts/serve_boltzflow_policy.py",
        "--port",
        "8200",
        "policy:checkpoint",
        "--policy.config",
        "pi05_libero",
        "--policy.dir",
        checkpoint,
    ]
    with (logdir / "server.log").open("a") as log:
        server = subprocess.Popen(
            server_command, env=env, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.monotonic() + 600
            while True:
                if server.poll() is not None:
                    raise RuntimeError("Local policy server exited")
                try:
                    with socket.create_connection(("127.0.0.1", 8200), timeout=1):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Local policy server startup")
                    time.sleep(2)
            command = [
                str(root / "vendor/lerobot/.venv/bin/python"),
                "scripts/run_libero_eval.py",
                "--suite",
                "libero_goal",
                "--task-ids",
                "2",
                "--seed",
                "107",
                "--port",
                "8200",
                "--source",
                "gaussian",
                "--trials-per-task",
                "50",
                "--replan-steps",
                "10",
                "--record-video",
                "--output-dir",
                str(run),
            ]
            if run.exists() and not (run / "summary.json").exists():
                command.append("--resume")
            if not (run / "summary.json").exists():
                with (logdir / "eval.log").open("a") as log:
                    subprocess.run(
                        command,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
        finally:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    cbmrun = root / "data/experiments/libero_cbm_sa_goal_n50_seed107_r10_threegpu"
    cbm = {
        r["episode_id"]: r
        for r in [
            json.loads(l)
            for l in (cbmrun / "episode_results.jsonl").read_text().splitlines()
        ]
        if r["task_id"] == 2
    }
    gauss = [
        json.loads(l) for l in (run / "episode_results.jsonl").read_text().splitlines()
    ]
    exports = {}
    pairs = []
    for desired in [True, False]:
        candidates = [
            g
            for g in gauss
            if cbm[g["episode_id"]]["success"] == desired and g["success"] != desired
        ]
        if not candidates:
            raise RuntimeError(
                f"No opposite-outcome pair with CBM success={desired}; inspect actual rerun outcomes"
            )
        g = candidates[0]
        c = cbm[g["episode_id"]]
        for method, row, source in [("Gaussian", g, run), ("CBM_SA", c, cbmrun)]:
            name = f"{method}_{'success' if row['success'] else 'failure'}"
            shutil.copy2(source / row["video"], out / f"{name}.mp4")
            exports[name] = row | {
                "run_dir": str(source),
                "exported_video": f"{name}.mp4",
                "video_type": "direct RGB recording",
                "hardware": "local RTX 5070 Ti"
                if method == "Gaussian"
                else "remote RTX 4090D",
            }
        pairs.append(
            {
                "episode_id": g["episode_id"],
                "initial_state_id": g["initial_state_id"],
                "seed": 107,
                "gaussian_success": g["success"],
                "cbm_sa_success": c["success"],
            }
        )
    index = {
        "suite": "libero_goal",
        "task_id": 2,
        "task_name": "put_the_wine_bottle_on_top_of_the_cabinet",
        "r": 10,
        "seed": 107,
        "pairs": pairs,
        "videos": exports,
        "note": "Same task and initial state per pair; Gaussian is a local rerun, CBM is a direct original evaluation recording. Hardware differs.",
    }
    (out / "video_index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(
        json.dumps({"status": "complete", "output": str(out), "pairs": pairs}),
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Record Gaussian videos after the GPU-2 CBM suite completes, without overlapping GPU jobs."""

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
    assert root.is_relative_to(Path("/home/panhonghao"))
    os.chdir(root)
    marker = root / "logs/cbm_sa_goal_r10_threegpu.complete.json"
    while not marker.exists():
        time.sleep(15)
    # The worker writes its completion marker just before terminating its own server.
    while True:
        try:
            with socket.create_connection(("127.0.0.1", 8102), timeout=1):
                time.sleep(2)
        except OSError:
            break
    provenance = json.loads(
        (root / "logs/cbm_sa_goal_r10_threegpu.launch.json").read_text()
    )
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": "2",
        "MUJOCO_EGL_DEVICE_ID": "2",
        "MUJOCO_GL": "egl",
        "LIBERO_CONFIG_PATH": str(root / "runtime/libero_config"),
        "PYTHONPATH": provenance["environment"]["PYTHONPATH"],
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "OPENPI_DATA_HOME": "/home/panhonghao/.cache/openpi",
        "XDG_CACHE_HOME": str(root / "runtime/cache"),
        "HF_HOME": str(root / "runtime/cache/huggingface"),
        "NUMBA_CACHE_DIR": str(root / "runtime/cache/numba"),
        "TMPDIR": str(root / "runtime/tmp"),
    }
    out = root / "reports/video_comparison"
    out.mkdir(exist_ok=True)
    with open(root / "logs/gaussian_video.server.log", "a") as log:
        server = subprocess.Popen(
            provenance["server_command"], env=env, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.monotonic() + 600
            while True:
                if server.poll() is not None:
                    raise RuntimeError("Gaussian video server exited")
                try:
                    with socket.create_connection(("127.0.0.1", 8102), timeout=1):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError("video server timeout")
                    time.sleep(2)
            selected = {}
            for task in [2, 3, 6, 0, 1, 4, 5, 7, 8, 9]:
                run = (
                    root
                    / f"data/experiments/libero_gaussian_goal_video_task{task}_seed107_r10"
                )
                command = [
                    str(root / ".venv-eval/bin/python"),
                    "scripts/run_libero_eval.py",
                    "--suite",
                    "libero_goal",
                    "--seed",
                    "107",
                    "--port",
                    "8102",
                    "--source",
                    "gaussian",
                    "--task-ids",
                    str(task),
                    "--trials-per-task",
                    "50",
                    "--replan-steps",
                    "10",
                    "--record-video",
                    "--output-dir",
                    str(run),
                ]
                with open(root / "logs/gaussian_video.eval.log", "a") as log:
                    subprocess.run(
                        command,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                for line in (run / "episode_results.jsonl").read_text().splitlines():
                    row = json.loads(line)
                    name = "Gaussian_success" if row["success"] else "Gaussian_failure"
                    if name not in selected:
                        shutil.copy2(run / row["video"], out / f"{name}.mp4")
                        selected[name] = row | {
                            "video_type": "direct RGB recording of Gaussian diagnostic rerun",
                            "run_dir": str(run),
                            "exported_video": f"{name}.mp4",
                        }
                if len(selected) == 2:
                    break
            (out / "gaussian_video_index.json").write_text(
                json.dumps(selected, indent=2) + "\n"
            )
        finally:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    (out / "gaussian_recording_complete.json").write_text(
        json.dumps({"classes_observed": list(selected)}) + "\n"
    )


if __name__ == "__main__":
    main()

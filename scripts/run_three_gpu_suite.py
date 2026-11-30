"""Run one isolated suite worker; only GPU 0/1/2 are permitted."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, choices=[0, 1, 2], required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    assert root.is_relative_to(Path("/home/panhonghao"))
    os.chdir(root)
    suite, seed = [("spatial", 101), ("object", 103), ("goal", 107)][args.gpu]
    port = 8100 + args.gpu
    run = root / f"data/experiments/libero_cbm_sa_{suite}_n50_seed{seed}_r10_threegpu"
    log = root / "logs" / f"cbm_sa_{suite}_r10_threegpu"
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "MUJOCO_EGL_DEVICE_ID": str(args.gpu),
        "MUJOCO_GL": "egl",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "LIBERO_CONFIG_PATH": str(root / "runtime/libero_config"),
        "XDG_CACHE_HOME": str(root / "runtime/cache"),
        "HF_HOME": str(root / "runtime/cache/huggingface"),
        "OPENPI_DATA_HOME": "/home/panhonghao/.cache/openpi",
        "NUMBA_CACHE_DIR": str(root / "runtime/cache/numba"),
        "TMPDIR": str(root / "runtime/tmp"),
        "HTTPS_PROXY": "http://127.0.0.1:17897",
        "HTTP_PROXY": "http://127.0.0.1:17897",
        "NO_PROXY": "127.0.0.1,localhost",
        "PYTHONPATH": ":".join(
            str(root / p)
            for p in [
                "runtime/libero_python",
                "",
                "vendor/openpi/src",
                "vendor/openpi/scripts",
                "vendor/openpi/packages/openpi-client/src",
            ]
        ),
    }
    for name in ["OPENPI_DATA_HOME", "HF_HOME", "XDG_CACHE_HOME", "TMPDIR"]:
        assert Path(env[name]).resolve().is_relative_to(Path("/home/panhonghao"))
    server_command = [
        str(root / "vendor/openpi/.venv/bin/python"),
        "scripts/serve_boltzflow_policy.py",
        "--port",
        str(port),
        "policy:checkpoint",
        "--policy.config",
        "pi05_libero",
        "--policy.dir",
        str(root / "checkpoints/pi05_libero"),
    ]
    eval_command = [
        str(root / ".venv-eval/bin/python"),
        "scripts/run_libero_eval.py",
        "--suite",
        f"libero_{suite}",
        "--seed",
        str(seed),
        "--port",
        str(port),
        "--trials-per-task",
        "50",
        "--replan-steps",
        "10",
        "--source",
        "cbm_sa",
        "--cbm-checkpoint",
        "outputs/cbm_spatial_seed101_steps1000/cbm_checkpoint.npz",
        "--output-dir",
        str(run),
        "--record-video",
    ]
    if run.exists():
        eval_command.append("--resume")
    provenance = {
        "gpu": args.gpu,
        "suite": suite,
        "seed": seed,
        "server_command": server_command,
        "eval_command": eval_command,
        "environment": {
            k: env[k]
            for k in env
            if k
            in [
                "CUDA_VISIBLE_DEVICES",
                "MUJOCO_EGL_DEVICE_ID",
                "PYTHONPATH",
                "OPENBLAS_NUM_THREADS",
            ]
        },
        "classification": "1000-step Spatial-trained CBM; Object/Goal are cross-suite generalization",
        "cbm_sha256": hashlib.sha256(
            (
                root / "outputs/cbm_spatial_seed101_steps1000/cbm_checkpoint.npz"
            ).read_bytes()
        ).hexdigest(),
    }
    Path(str(log) + ".launch.json").write_text(json.dumps(provenance, indent=2) + "\n")
    with open(str(log) + ".server.log", "a") as server_log:
        server = subprocess.Popen(
            server_command, env=env, stdout=server_log, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"policy server exited: {server.returncode}")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        break
                except OSError:
                    time.sleep(2)
            else:
                raise TimeoutError("policy server readiness timeout")
            with open(str(log) + ".eval.log", "a") as eval_log:
                subprocess.run(
                    eval_command,
                    env=env,
                    stdout=eval_log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            subprocess.run(
                [
                    str(root / ".venv-eval/bin/python"),
                    "scripts/summarize_libero_eval.py",
                    str(run),
                    "--output",
                    f"reports/libero_cbm_sa_{suite}_n50_seed{seed}_r10_threegpu.json",
                ],
                env=env,
                check=True,
            )
            Path(str(log) + ".complete.json").write_text(
                json.dumps({"status": "complete", "run": str(run)}) + "\n"
            )
        finally:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()

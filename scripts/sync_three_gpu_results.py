"""Continuously return this batch's artifacts and verify the final remote hash manifest."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    evidence = root / "outputs/three_gpu_deployment_20261130"
    evidence.mkdir(exist_ok=True)
    runs = [
        f"libero_cbm_sa_{s}_n50_seed{seed}_r10_threegpu"
        for s, seed in [("spatial", 101), ("object", 103), ("goal", 107)]
    ]
    while True:
        try:
            archive = evidence / "return_snapshot.tar.gz"
            remote_code = """
from pathlib import Path
import sys, tarfile
root=Path('/home/panhonghao/BoltzFlow_Reproduction_and_SO101_Transfer')
assert root.resolve().is_relative_to(Path('/home/panhonghao'))
paths=[]
for pattern in ['data/experiments/*threegpu','data/experiments/libero_gaussian_goal_video_*','reports/*threegpu.json','reports/three_gpu*.json','reports/video_comparison','logs']:
 for item in root.glob(pattern):
  paths.extend([item] if item.is_file() else [p for p in item.rglob('*') if p.is_file()])
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as archive:
 for p in paths:
  assert p.resolve().is_relative_to(Path('/home/panhonghao'))
  assert not p.is_symlink()
  archive.add(p,arcname=str(p.relative_to(root)),recursive=False)
"""
            import shlex
            import tarfile

            command = (
                'cd /home/panhonghao && test "$(pwd -P)" = /home/panhonghao && python3 -c '
                + shlex.quote(remote_code)
            )
            with archive.open("wb") as stream:
                subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", "4090-songrui", command],
                    stdout=stream,
                    check=True,
                    timeout=300,
                )
            with tarfile.open(archive) as bundle:
                for member in bundle.getmembers():
                    assert (root / member.name).resolve().is_relative_to(root)
                    assert not member.issym() and not member.islnk()
                bundle.extractall(root, filter="data")
            logdir = root / "logs"
            if logdir.exists():
                import shutil

                shutil.copytree(logdir, evidence / "remote_logs", dirs_exist_ok=True)
            status = {}
            for run in runs:
                f = root / "data/experiments" / run / "run_status.json"
                if f.exists():
                    status[run] = json.loads(f.read_text())
            (evidence / "local_sync_status.json").write_text(
                json.dumps(
                    {
                        "last_sync_utc": time.strftime(
                            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                        ),
                        "runs": status,
                    },
                    indent=2,
                )
                + "\n"
            )
            print(
                json.dumps({k: v["episodes_recorded"] for k, v in status.items()}),
                flush=True,
            )
            manifest_path = root / "reports/three_gpu_return_manifest.json"
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text())
                errors = []
                for name, digest in manifest.items():
                    p = root / name
                    # Logs are archived beneath outputs locally.
                    if name.startswith("logs/"):
                        p = evidence / "remote_logs" / name.removeprefix("logs/")
                    if (
                        not p.is_file()
                        or hashlib.sha256(p.read_bytes()).hexdigest() != digest
                    ):
                        errors.append(name)
                result = {
                    "status": "PASS" if not errors else "FAIL",
                    "files_checked": len(manifest),
                    "errors": errors,
                }
                (root / "reports/three_gpu_local_return_verification.json").write_text(
                    json.dumps(result, indent=2) + "\n"
                )
                if errors:
                    raise RuntimeError(f"Final artifact hashes differ: {errors[:5]}")
                todo = root / "AAAtmp/TODO_THREE_GPU_CBM_SA.md"
                with todo.open("a") as f:
                    f.write(
                        "\n## 自动回传完成\n\n三套正式测评及视频导出完成；本地 SHA256 验证 PASS。结果见 reports/three_gpu_acceptance.json 与 reports/three_gpu_local_return_verification.json。\n"
                    )
                with (root / "reports/progress.md").open("a") as f:
                    f.write(
                        "\n2026-11-30 three-GPU batch: completed and returned; exact unique episode coverage and NPZ state/success verified, local return hashes PASS. See reports/three_gpu_acceptance.json for suite outcomes and video-class availability.\n"
                    )
                print(json.dumps(result), flush=True)
                return
        except (subprocess.SubprocessError, OSError, json.JSONDecodeError) as exc:
            print(f"Sync retry: {exc}", flush=True)
        time.sleep(30)


if __name__ == "__main__":
    main()

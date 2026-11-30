import json

import numpy as np
import pytest

from scripts.run_libero_eval import load_completed_records


def _write_record(run_dir, records):
    (run_dir / "episodes").mkdir(parents=True, exist_ok=True)
    for record in records:
        np.savez_compressed(
            run_dir / record["trace"],
            state=np.zeros((1, 8), dtype=np.float32),
            action=np.zeros((1, 7), dtype=np.float32),
            reward=np.zeros((1,), dtype=np.float32),
            success=np.asarray(record["success"]),
        )
    (run_dir / "episode_results.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )


def _record(task_id=0, episode_id=0):
    return {
        "suite": "libero_spatial",
        "seed": 101,
        "task_id": task_id,
        "episode_id": episode_id,
        "success": True,
        "trace": f"episodes/task_{task_id:02d}_episode_{episode_id:03d}.npz",
    }


def test_load_completed_records_accepts_matching_jsonl_and_traces(tmp_path):
    records = [_record(0, 0), _record(0, 1)]
    _write_record(tmp_path, records)

    assert load_completed_records(
        tmp_path, "libero_spatial", [0, 1], trials_per_task=50, seed=101
    ) == records


def test_load_completed_records_rejects_duplicate_episode(tmp_path):
    record = _record()
    _write_record(tmp_path, [record, record])

    with pytest.raises(ValueError, match="duplicate episode"):
        load_completed_records(
            tmp_path, "libero_spatial", [0], trials_per_task=50, seed=101
        )


def test_load_completed_records_rejects_orphan_trace(tmp_path):
    _write_record(tmp_path, [_record()])
    np.savez_compressed(tmp_path / "episodes/task_00_episode_001.npz", state=np.zeros(1))

    with pytest.raises(ValueError, match="trace files do not match"):
        load_completed_records(
            tmp_path, "libero_spatial", [0], trials_per_task=50, seed=101
        )

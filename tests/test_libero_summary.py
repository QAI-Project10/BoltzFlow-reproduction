import pytest

from scripts.summarize_libero_eval import efficiency_metrics, validate_completed_records


def fixture_records():
    config = {
        "suite": "libero_goal", "seed": 107, "trials_per_task": 2,
        "command_args": {"task_ids": [3]},
    }
    records = [
        {"suite": "libero_goal", "seed": 107, "task_id": 3,
         "episode_id": i, "success": i == 0, "steps": 10 + 20 * i,
         "policy_calls": 1 + 2 * i, "episode_seconds": 2 + 4 * i}
        for i in range(2)
    ]
    summary = {
        "suite": "libero_goal", "episodes": 2, "successes": 1,
        "tasks": 1, "trials_per_task": 2, "success_rate": 0.5,
    }
    return config, summary, records


def test_summary_requires_full_unique_coverage_and_correct_totals():
    config, summary, records = fixture_records()
    validate_completed_records(config, summary, records)
    for bad_records in [records[:1], [records[0], records[0]]]:
        with pytest.raises(ValueError, match="coverage"):
            validate_completed_records(config, summary, bad_records)
    with pytest.raises(ValueError, match="summary"):
        validate_completed_records(config, summary | {"successes": 2}, records)
    with pytest.raises(ValueError, match="suite/seed"):
        validate_completed_records(config | {"seed": 999}, summary, records)


def test_efficiency_keeps_failures_separate_from_successful_episode_cost():
    _, _, records = fixture_records()
    metrics = efficiency_metrics(records)
    assert metrics["mean_steps_all_episodes"] == 20
    assert metrics["mean_steps_successful_episodes"] == 10
    assert metrics["mean_policy_calls_all_episodes"] == 2
    assert metrics["mean_episode_wall_seconds"] == 4
    assert efficiency_metrics(records[1:])["mean_steps_successful_episodes"] is None

"""Train a frozen-policy CBM on a reproducible subset of LIBERO demonstrations.

This smoke-scale implementation uses a masked mean of the frozen OpenPI multimodal prefix
tokens as the CBM condition. That is an explicit local adapter and may differ from the paper's
condition encoder; all run-specific settings are written to config.json.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import pathlib
import pickle
import time
from collections import defaultdict

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pyarrow.parquet as pq
from PIL import Image

from boltzflow.candidates import generate_candidates
from boltzflow.energy import binary_quadratic_from_full
from boltzflow.noise import decode_gray_noise
from boltzflow.sa import simulated_annealing

logger = logging.getLogger(__name__)


def save_training_checkpoint(output_dir, step, params, optimizer_state, rng):
    """Publish complete milestones atomically; pickle is trusted local training state only."""
    destination = output_dir / "checkpoints" / f"step_{step:06d}"
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        temporary / "cbm_checkpoint.npz",
        bias=np.asarray(params["bias"]),
        coupling=np.asarray(params["coupling"]),
    )
    with (temporary / "training_state.pkl").open("wb") as stream:
        pickle.dump(
            {
                "step": step,
                "params": jax.device_get(params),
                "optimizer_state": jax.device_get(optimizer_state),
                "rng_state": rng.bit_generator.state,
                "numpy_rng_state": np.random.get_state(),
            },
            stream,
        )
    (temporary / "metadata.json").write_text(
        json.dumps(
            {
                "steps_completed": step,
                "policy_parameters_updated": False,
                "solver": "classical SA",
                "training_state_note": "trusted self-generated pickle; never load untrusted pickle",
            },
            indent=2,
        )
        + "\n"
    )
    temporary.rename(destination)


def image_value(value: dict) -> np.ndarray:
    if value.get("bytes"):
        with Image.open(io.BytesIO(value["bytes"])) as image:
            return np.asarray(image.convert("RGB"))
    if value.get("path"):
        with Image.open(value["path"]) as image:
            return np.asarray(image.convert("RGB"))
    raise ValueError("image record has neither bytes nor path")


def make_condition(policy, raw: dict) -> np.ndarray:
    import openpi.models.model as model_module

    transformed = policy._input_transform(raw)
    batched = jax.tree.map(lambda value: jnp.asarray(value)[None, ...], transformed)
    observation = model_module.Observation.from_dict(batched)
    tokens, mask, _ = policy._model.embed_prefix(observation)
    mask = mask.astype(tokens.dtype)
    pooled = jnp.sum(tokens * mask[..., None], axis=1) / jnp.maximum(
        jnp.sum(mask, axis=1, keepdims=True), 1
    )
    return np.asarray(jax.lax.stop_gradient(pooled[0]), dtype=np.float32)


def infer_action(policy, raw: dict, noise: np.ndarray) -> tuple[np.ndarray, float]:
    import openpi.models.model as model_module

    transformed = policy._input_transform(raw)
    batched = jax.tree.map(lambda value: jnp.asarray(value)[None, ...], transformed)
    observation = model_module.Observation.from_dict(batched)
    key = jax.random.PRNGKey(int(np.random.randint(0, 2**31 - 1)))
    start = time.perf_counter()
    action = policy._sample_actions(
        key, observation, noise=jnp.asarray(noise[None, ...])
    )
    action = action[0]
    output = policy._output_transform(
        {"state": np.asarray(transformed["state"]), "actions": np.asarray(action)}
    )["actions"]
    return np.asarray(output, dtype=np.float32), (time.perf_counter() - start) * 1000.0


def make_train_step(
    visible_dim: int,
    hidden_dim: int,
    learning_rate: float,
    regularization: float,
    target_temperature: float,
):
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(learning_rate))

    def energy(params, z, h):
        x = jnp.concatenate(
            (jnp.broadcast_to(z, (h.shape[0], visible_dim)), h), axis=-1
        )
        return -(x @ params["bias"]) - jnp.einsum(
            "ki,ij,kj->k", x, params["coupling"], x
        )

    @jax.jit
    def step(params, state, z, hidden, errors):
        def objective(current):
            energies = energy(current, z, hidden)
            centered = (errors - jnp.mean(errors)) / (jnp.std(errors) + 1e-8)
            targets = jax.nn.softmax(-centered / target_temperature)
            loss = -jnp.sum(targets * jax.nn.log_softmax(-energies))
            loss += regularization * jnp.mean(jnp.square(current["coupling"]))
            return loss

        loss, gradients = jax.value_and_grad(objective)(params)
        updates, state = optimizer.update(gradients, state, params)
        return optax.apply_updates(params, updates), state, loss

    return optimizer, step


def select_examples(
    episodes: list[dict], per_task: int, rng: np.random.Generator
) -> dict[str, list[dict]]:
    by_task: dict[str, list[dict]] = defaultdict(list)
    for episode in episodes:
        by_task[episode["tasks"][0]].append(episode)
    splits = {"train": [], "validation": [], "test": []}
    for task, task_episodes in sorted(by_task.items()):
        task_episodes = sorted(task_episodes, key=lambda item: item["episode_index"])
        if len(task_episodes) < per_task:
            raise ValueError(
                f"task {task!r} has {len(task_episodes)} episodes, needs {per_task}"
            )
        indices = rng.choice(len(task_episodes), per_task, replace=False)
        selected = [task_episodes[index] for index in sorted(indices)]
        splits["train"].extend(selected[:-2])
        splits["validation"].append(selected[-2])
        splits["test"].append(selected[-1])
    return splits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=pathlib.Path, required=True)
    parser.add_argument("--split-manifest", type=pathlib.Path)
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--split", choices=["spatial", "all"], default="spatial")
    parser.add_argument("--episodes-per-task", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--save-at-steps", type=int, nargs="+", default=[])
    parser.add_argument("--candidate-count", type=int, default=8)
    parser.add_argument("--random-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--bits-per-coordinate", type=int, default=14)
    parser.add_argument("--sa-reads", type=int, default=8)
    parser.add_argument("--sa-sweeps", type=int, default=10)
    parser.add_argument("--sa-initial-temperature", type=float, default=5.0)
    parser.add_argument("--sa-final-temperature", type=float, default=0.05)
    parser.add_argument("--target-temperature", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--regularization", type=float, default=1e-6)
    parser.add_argument("--max-steps-per-episode", type=int, default=32)
    args = parser.parse_args()
    if any(step < 1 or step > args.steps for step in args.save_at_steps):
        parser.error("checkpoint steps must lie within 1..steps")
    if (
        min(
            args.episodes_per_task,
            args.steps,
            args.candidate_count,
            args.sa_reads,
            args.sa_sweeps,
        )
        < 1
    ):
        parser.error("sample/step/read counts must be positive")

    from openpi.policies import policy_config
    from openpi.training import config as train_config

    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    revision = args.dataset_root / "meta"
    episodes = [
        json.loads(line)
        for line in (revision / "episodes.jsonl").open(encoding="utf-8")
    ]
    tasks = [
        json.loads(line) for line in (revision / "tasks.jsonl").open(encoding="utf-8")
    ]
    if args.split == "spatial":
        task_names = {task["task"] for task in tasks[30:40]}
        episodes = [
            episode for episode in episodes if episode["tasks"][0] in task_names
        ]
    if args.split_manifest:
        split_manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
        indexed_episodes = {episode["episode_index"]: episode for episode in episodes}
        splits = {
            split: [
                indexed_episodes[item["episode_index"]]
                for item in split_manifest[split]
            ]
            for split in ("train", "validation", "test")
        }
    else:
        splits = select_examples(episodes, args.episodes_per_task, rng)

    policy = policy_config.create_trained_policy(
        train_config.get_config("pi05_libero"), args.checkpoint
    )
    probe_episode = splits["train"][0]
    probe_path = (
        args.dataset_root
        / "data"
        / "chunk-001"
        / f"episode_{probe_episode['episode_index']:06d}.parquet"
    )
    probe_table = pq.read_table(probe_path)
    probe = probe_table.slice(0, 1).to_pylist()[0]
    probe_raw = {
        "observation/image": image_value(probe["image"]),
        "observation/wrist_image": image_value(probe["wrist_image"]),
        "observation/state": np.asarray(probe["state"], dtype=np.float32),
        "prompt": probe_episode["tasks"][0],
    }
    visible_dim = make_condition(policy, probe_raw).size
    horizon, action_dim, modeled_dim = 10, 32, 7
    bits_per_coordinate = args.bits_per_coordinate
    hidden_dim = horizon * modeled_dim * bits_per_coordinate
    params = {
        "bias": jnp.zeros((visible_dim + hidden_dim,), dtype=jnp.float32),
        "coupling": jnp.zeros(
            (visible_dim + hidden_dim, visible_dim + hidden_dim), dtype=jnp.float32
        ),
    }
    optimizer, train_step = make_train_step(
        visible_dim,
        hidden_dim,
        args.learning_rate,
        args.regularization,
        args.target_temperature,
    )
    optimizer_state = optimizer.init(params)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "seed": args.seed,
        "policy_config": "pi05_libero",
        "checkpoint": str(args.checkpoint),
        "dataset_root": str(args.dataset_root),
        "split": args.split,
        "train_episode_indices": [
            episode["episode_index"] for episode in splits["train"]
        ],
        "validation_episode_indices": [
            episode["episode_index"] for episode in splits["validation"]
        ],
        "test_episode_indices": [
            episode["episode_index"] for episode in splits["test"]
        ],
        "visible_dim": visible_dim,
        "horizon": horizon,
        "policy_internal_action_dim": action_dim,
        "modeled_action_dim": modeled_dim,
        "bits_per_coordinate": bits_per_coordinate,
        "hidden_bits": hidden_dim,
        "candidate_count": args.candidate_count,
        "random_candidate_fraction": args.random_fraction,
        "sa_reads": args.sa_reads,
        "sa_sweeps": args.sa_sweeps,
        "sa_initial_temperature": args.sa_initial_temperature,
        "sa_final_temperature": args.sa_final_temperature,
        "target_temperature": args.target_temperature,
        "learning_rate": args.learning_rate,
        "regularization": args.regularization,
        "steps": args.steps,
        "save_at_steps": sorted(set(args.save_at_steps) | {args.steps}),
        "condition_encoder": "frozen OpenPI multimodal prefix tokens, mask-weighted mean",
        "paper_parameter_status": "smoke settings are local choices; paper values only used where explicitly documented",
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    train_records = []
    train_log_path = args.output_dir / "train_log.jsonl"
    train_log_path.write_text("", encoding="utf-8")
    started = time.perf_counter()

    for step_index in range(args.steps):
        episode = splits["train"][int(rng.integers(len(splits["train"])))]
        episode_index = episode["episode_index"]
        path = (
            args.dataset_root
            / "data"
            / "chunk-001"
            / f"episode_{episode_index:06d}.parquet"
        )
        table = pq.read_table(path)
        rows = table.to_pylist()
        if len(rows) < horizon:
            raise ValueError(f"episode {episode_index} shorter than horizon {horizon}")
        frame_index = int(rng.integers(0, len(rows) - horizon + 1))
        current = rows[frame_index]
        raw = {
            "observation/image": image_value(current["image"]),
            "observation/wrist_image": image_value(current["wrist_image"]),
            "observation/state": np.asarray(current["state"], dtype=np.float32),
            "prompt": episode["tasks"][0],
        }
        z = make_condition(policy, raw)
        _, linear, pair = binary_quadratic_from_full(
            z, np.asarray(params["bias"]), np.asarray(params["coupling"])
        )
        reads = max(
            args.sa_reads,
            args.candidate_count - round(args.candidate_count * args.random_fraction),
        )
        solver_start = time.perf_counter()
        states_spin, energies = simulated_annealing(
            linear,
            pair,
            reads=reads,
            sweeps=args.sa_sweeps,
            initial_temperature=args.sa_initial_temperature,
            final_temperature=args.sa_final_temperature,
            seed=args.seed + step_index,
        )
        order = np.argsort(energies)
        low_bits = ((states_spin[order] + 1) // 2).astype(np.uint8)
        hidden, solver_count, random_count = generate_candidates(
            low_bits,
            count=args.candidate_count,
            random_fraction=args.random_fraction,
            hidden_dim=hidden_dim,
            rng=rng,
        )
        noises = decode_gray_noise(
            hidden,
            horizon,
            modeled_dim,
            bits_per_coordinate,
            action_dim,
            rng=rng,
        ).astype(np.float32)
        expert = np.asarray(
            [row["actions"] for row in rows[frame_index : frame_index + horizon]],
            dtype=np.float32,
        )
        errors = []
        action_latencies = []
        for candidate_noise in noises:
            prediction, latency_ms = infer_action(policy, raw, candidate_noise)
            errors.append(
                float(
                    np.mean(
                        np.square(prediction[:, :modeled_dim] - expert[:, :modeled_dim])
                    )
                )
            )
            action_latencies.append(latency_ms)
        params, optimizer_state, loss = train_step(
            params,
            optimizer_state,
            jnp.asarray(z),
            jnp.asarray(hidden, dtype=jnp.float32),
            jnp.asarray(errors, dtype=jnp.float32),
        )
        record = {
            "step": step_index,
            "episode_index": episode_index,
            "task": episode["tasks"][0],
            "frame_index": frame_index,
            "listwise_loss": float(loss),
            "best_action_mse": float(np.min(errors)),
            "candidate_errors": errors,
            "candidate_count": len(errors),
            "solver_candidates": solver_count,
            "random_candidates": random_count,
            "sa_solver_latency_ms": (time.perf_counter() - solver_start) * 1000.0,
            "policy_candidate_latency_ms_mean": float(np.mean(action_latencies)),
        }
        train_records.append(record)
        with train_log_path.open("a", encoding="utf-8") as train_log:
            train_log.write(json.dumps(record, sort_keys=True) + "\n")
        completed = step_index + 1
        if completed in set(args.save_at_steps) | {args.steps}:
            save_training_checkpoint(
                args.output_dir, completed, params, optimizer_state, rng
            )
            logger.info("checkpoint saved at step=%d; continuing training", completed)
        (args.output_dir / "training_status.json").write_text(
            json.dumps(
                {
                    "status": "training",
                    "steps_completed": completed,
                    "steps_target": args.steps,
                    "elapsed_seconds": time.perf_counter() - started,
                },
                indent=2,
            )
            + "\n"
        )
        if (step_index + 1) % 5 == 0 or step_index == 0:
            logger.info(
                "step=%d loss=%.5f best_mse=%.5f",
                step_index + 1,
                record["listwise_loss"],
                record["best_action_mse"],
            )

    evaluation_records: dict[str, list[dict]] = {"validation": [], "test": []}
    for split_name in ("validation", "test"):
        for episode in splits[split_name]:
            episode_index = episode["episode_index"]
            path = (
                args.dataset_root
                / "data"
                / "chunk-001"
                / f"episode_{episode_index:06d}.parquet"
            )
            rows = pq.read_table(path).to_pylist()
            frame_index = min(len(rows) - horizon, max(0, len(rows) // 2))
            current = rows[frame_index]
            raw = {
                "observation/image": image_value(current["image"]),
                "observation/wrist_image": image_value(current["wrist_image"]),
                "observation/state": np.asarray(current["state"], dtype=np.float32),
                "prompt": episode["tasks"][0],
            }
            expert = np.asarray(
                [row["actions"] for row in rows[frame_index : frame_index + horizon]],
                dtype=np.float32,
            )
            z = make_condition(policy, raw)
            gaussian_action, gaussian_latency = infer_action(
                policy,
                raw,
                rng.standard_normal((horizon, action_dim), dtype=np.float32),
            )
            random_bits = rng.integers(
                0, 2, size=(args.candidate_count, hidden_dim), dtype=np.uint8
            )
            random_noises = decode_gray_noise(
                random_bits,
                horizon,
                modeled_dim,
                bits_per_coordinate,
                action_dim,
                rng=rng,
            ).astype(np.float32)
            random_errors = []
            random_latencies = []
            for candidate_noise in random_noises:
                action, latency = infer_action(policy, raw, candidate_noise)
                random_errors.append(float(np.mean(np.square(action - expert))))
                random_latencies.append(latency)
            _, linear, pair = binary_quadratic_from_full(
                z, np.asarray(params["bias"]), np.asarray(params["coupling"])
            )
            solver_start = time.perf_counter()
            spins, energies = simulated_annealing(
                linear,
                pair,
                reads=args.sa_reads,
                sweeps=args.sa_sweeps,
                initial_temperature=args.sa_initial_temperature,
                final_temperature=args.sa_final_temperature,
                seed=args.seed + episode_index,
            )
            best_spin = spins[int(np.argmin(energies))]
            cbm_noise = decode_gray_noise(
                ((best_spin + 1) // 2).astype(np.uint8),
                horizon,
                modeled_dim,
                bits_per_coordinate,
                action_dim,
                rng=rng,
            ).astype(np.float32)
            cbm_action, cbm_latency = infer_action(policy, raw, cbm_noise)
            record = {
                "split": split_name,
                "episode_index": episode_index,
                "task": episode["tasks"][0],
                "frame_index": frame_index,
                "gaussian_action_mse": float(
                    np.mean(np.square(gaussian_action - expert))
                ),
                "gaussian_policy_latency_ms": gaussian_latency,
                "random_candidate_action_mse": float(rng.choice(random_errors)),
                "random_candidate_best_action_mse": float(np.min(random_errors)),
                "random_candidate_mean_policy_latency_ms": float(
                    np.mean(random_latencies)
                ),
                "cbm_sa_action_mse": float(np.mean(np.square(cbm_action - expert))),
                "cbm_sa_policy_latency_ms": cbm_latency,
                "cbm_sa_solver_latency_ms": (time.perf_counter() - solver_start)
                * 1000.0,
                "selected_cbm_energy": float(np.min(energies)),
                "solver": "classical SA",
            }
            evaluation_records[split_name].append(record)
            logger.info(
                "%s episode=%d gaussian=%.5f random=%.5f cbm_sa=%.5f",
                split_name,
                episode_index,
                record["gaussian_action_mse"],
                record["random_candidate_action_mse"],
                record["cbm_sa_action_mse"],
            )

    np.savez_compressed(
        args.output_dir / "cbm_checkpoint.npz",
        bias=np.asarray(params["bias"]),
        coupling=np.asarray(params["coupling"]),
    )
    for split_name, records in evaluation_records.items():
        (args.output_dir / f"{split_name}_evaluation.jsonl").write_text(
            "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
            encoding="utf-8",
        )

    def evaluate_mean(split_name: str, key: str) -> float:
        return float(
            np.mean([record[key] for record in evaluation_records[split_name]])
        )

    summary = {
        "steps_completed": len(train_records),
        "training_seconds": time.perf_counter() - started,
        "mean_listwise_loss": float(
            np.mean([record["listwise_loss"] for record in train_records])
        ),
        "checkpoint": str(args.output_dir / "cbm_checkpoint.npz"),
        "policy_parameters_updated": False,
        "train_episodes": len(splits["train"]),
        "validation_episodes": len(splits["validation"]),
        "test_episodes": len(splits["test"]),
        "evaluation_unit": "one middle action chunk per held-out demonstration; action MSE, not closed-loop success",
        "validation_evaluation": {
            "gaussian_action_mse": evaluate_mean("validation", "gaussian_action_mse"),
            "random_candidate_action_mse": evaluate_mean(
                "validation", "random_candidate_action_mse"
            ),
            "cbm_sa_action_mse": evaluate_mean("validation", "cbm_sa_action_mse"),
        },
        "test_evaluation": {
            "gaussian_action_mse": evaluate_mean("test", "gaussian_action_mse"),
            "random_candidate_action_mse": evaluate_mean(
                "test", "random_candidate_action_mse"
            ),
            "cbm_sa_action_mse": evaluate_mean("test", "cbm_sa_action_mse"),
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "training_status.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "steps_completed": args.steps,
                "steps_target": args.steps,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()

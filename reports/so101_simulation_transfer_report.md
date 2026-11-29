# SO-101 Simulation Transfer Report

Status: a single-arm simulator startup/reset smoke test passes; no policy transfer episode or baseline comparison has been produced.

## Candidate simulator/model

The local Isaac Lab 3.0.0 source tree at `/home/booster/IsaacLab_3p0` has commit `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`; the existing Isaac Sim 6.2.0 standalone runtime at `/home/booster/isaac-sim-standalone-6.2.0-linux-x86_64` was reused. The SO-101 stack task successfully reset with seed 101 twice to identical arm joint and cube position states, then completed two physics steps. It reports `physics_dt=0.01 s`, `decimation=5`, and `20 Hz` control. Action shape is `[1,6]`: five ordered arm joint-position commands plus a binary gripper command. The policy observation contains state/object terms only; `rgb_camera` is empty. The smoke action did not satisfy success termination. Full resolved shapes and command are in `reports/so101_runtime_smoke.json`.

The task uses the Isaac Lab three-cube stack scenario and inherited cube-stack success termination, which is a valid pick-and-place sequence but not yet the requested standalone pick-and-place benchmark with a full evaluation protocol. No policy checkpoint, demonstrations, Gaussian/CBM comparison, or task success episode has been run. Source task control frequency and repeatable reset are now verified; task completion success still needs behavioral rollouts.

No verified dual-arm SO-101 model/task was found in the initial asset-name search. No bimanual result is reported. A task/model inspection must establish whether a maintainable two-arm composition is available and validate the actual action interface before any experiment.

## Results

| Configuration | Gaussian source | Random selection | CBM + SA |
|---|---|---|---|
| SO-101 single-arm simulation | NOT RUN | NOT RUN | NOT RUN |
| SO-101 dual-arm simulation | BLOCKED pending model/task evidence | BLOCKED | BLOCKED |

No hardware, real-world, or LIBERO-benchmark claim is made.


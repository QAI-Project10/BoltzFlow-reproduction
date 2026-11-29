# SO-101 Simulation Schema (Source-Level)

Status: derived from and smoke-tested against the pinned local Isaac Lab 3.0.0 checkout at `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`, using the already installed Isaac Sim 6.2.0 runtime. The task resets reproducibly with a fixed seed and steps at 20 Hz. LeRobot is a policy/data/software framework here, not the simulator.

## Single arm

Source: `source/isaaclab_assets/isaaclab_assets/robots/so101.py` and the Isaac Lab stack task config `source/isaaclab_tasks/isaaclab_tasks/contrib/stack/config/so101/stack_joint_pos_env_cfg.py`.

| Field | Source-level definition |
|---|---|
| Simulator | NVIDIA Isaac Lab 3.0.0, configured for Isaac Sim PhysX by the SO-101 stack task |
| Robot | TheRobotStudio SO-101 USD; asset path resolves under `ISAAC_NUCLEUS_DIR`, so runtime asset availability remains to be checked |
| Joint state order | Named joints: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`; all six are revolute |
| Arm command | Five joint-position targets in the listed arm-joint order, scaled by 0.5 with default offsets |
| Gripper command | One binary command mapped to the `gripper` joint, open 1.745 rad, closed 0.0 rad |
| Policy observation terms | Previous action, relative joint position/velocity, object features, cube world positions/orientations, end-effector position/quaternion, gripper position |
| Camera observations | None in the stack task's `PolicyCfg` shown in source; therefore it is not a direct visual π0.5 observation interface |
| Task | Three-cube stacking task |
| Reset | Randomized joint state and cube positions; two resets with seed 101 produced identical joint and cube position tensors |
| Success | Inherited `cubes_stacked` termination is present; smoke action did not succeed, so positive success behavior still needs task rollout validation |
| Control frequency | 20 Hz (`sim.dt=0.01 s`, decimation 5) |

The schema is incompatible with the π0.5-LIBERO checkpoint: the simulator exposes no camera images and uses five joint-position commands plus a binary gripper, while the LIBERO checkpoint expects state `[8]`, two RGB images and emits 7-dimensional Cartesian actions after its 32-dimensional internal flow. A SO-101 visual flow policy or an explicit image/state/action adapter trained with corresponding demonstrations is required. Do not copy LIBERO dimensions into this configuration.

## Dual arm

No dual-arm SO-101 articulation/task was found in the initial pinned Isaac Lab asset/task inventory. There is no validated left/right coordinate-frame, joint ordering, or action schema. A bimanual composed model and a task that requires both arms remain unimplemented and unverified.


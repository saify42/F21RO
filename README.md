See the wiki for a basic tutorial.

# F20/21RO Coursework 1: ANN-based inverse kinematics

Requirements: Webots R2023b and Python 3.8+.
Libraries: the Python standard library, the Webots `controller` module, and **numpy + scikit-learn for `scripts/train_network.py` only**.
Every other script and all Webots controllers (including the network demo) use the standard library only:
trained networks are stored as JSON and evaluated in pure Python (`ik_utils/ann_model.py`).

## Quick start (order to run things)

```
python kinematics/test_fk.py           # 1. check the FK
python scripts/make_dataset.py         # 2. datasets      -> data/datasets/
python scripts/train_network.py        # 3. train         -> models/ik_small|medium|large.json, data/training/
python scripts/evaluate_network.py     # 4.A FK-based evaluation on the test sets -> data/eval/
python scripts/webots_eval.py export   # 4.B Webots inputs, then run Webots, then:
python scripts/webots_eval.py compare
```
Steps 2 and 3 can be skipped: the generated datasets and trained models are included.

## Project structure (Task 1)

| Path | Task | What it is |
|---|---|---|
| `kinematics/fk_ned.py`, `kinematics/fk_scara.py` | 1.B | Forward kinematics: active joints → TCP (x, y, z) in the robot's own frame. Also holds the motor names and joint limits |
| `kinematics/test_fk.py` | 1.B | Self-checks, including a rebuild of each robot from its PROTO file |
| `docs/fk_derivation.md` | 1.B | Derivation of both FK models |
| `controllers/ned_controller/`, `controllers/scara_controller/` | 1.A | Webots controllers: command joints, wait to settle, read the TCP from the supervisor |
| `webots_utils/arm_runner.py` | 1.A | Logic shared by both controllers (settling, TCP reading, CSV in/out) |
| `scripts/make_fk_check_joints.py` | 1.C | Creates the joint configurations to test |
| `scripts/evaluate_fk.py` | 1.C | Compares FK with the TCP measured in Webots |
| `data/fk_check/` | 1.C | CSV inputs/outputs (created by the scripts) |

The course-provided files (`worlds/`, `protos/`, `controllers/tcp_pose`, `controllers/ned_sphere_ik`, `scripts/ik_*.py`, ...) are unchanged, except for `worlds/scara.wbt`: the ScaraT6 now runs `scara_controller` with `supervisor TRUE`, and the "position" robot no longer runs `tcp_pose`. `worlds/articulated.wbt` already runs `ned_controller` with `supervisor TRUE`.

## How to run Task 1

Run every command from the project folder (the one containing this README). All paths are relative.

1. **Check the FK (no Webots needed)**
   `python kinematics/test_fk.py` should end with "All checks passed".
2. **Create the joint configurations to test**
   `python scripts/make_fk_check_joints.py` writes `data/fk_check/ned_joints.csv` and `scara_joints.csv`: 7 special poses plus 200 random poses each, random seed 42. Change these with `--n` and `--seed`.
3. **Measure in Webots (Task 1.A controllers)**
   Open `worlds/articulated.wbt` (Ned) and run it. Fast mode is fine. The controller visits every configuration, writes `data/fk_check/ned_webots.csv` and pauses the simulation. Repeat with `worlds/scara.wbt`, which writes `scara_webots.csv`.
4. **Evaluate (Task 1.C)**
   `python scripts/evaluate_fk.py` prints error statistics (mm) for both robots and saves per-sample errors to `data/fk_check/<robot>_fk_errors.csv` for plotting.

Controller options go in the robot's `controllerArgs` field in the world file. They are all optional:

| Option | Effect |
|---|---|
| `--input <csv>` | joint configurations to visit, with a header naming the motors, e.g. `joint_1,joint_2,joint_3` |
| `--output <csv>` | where to save the measurements |
| `--joints Q1 Q2 Q3` | visit one configuration and print the measured TCP |
| `--quit` | close Webots when finished instead of pausing |

Relative paths are relative to the project folder. If the input CSV does not exist, the controller runs a few built-in demo poses.

Output columns: `cmd_*` (commanded joints, after clamping to the limits), `meas_*` (joint sensors), `settled` (1 if every joint reached its target and stopped moving within 10 s simulated), `settle_time_s`, and `tcp_x/y/z` (TCP relative to the robot node, in metres).

## Task 2: datasets

`python scripts/make_dataset.py` (options `--sizes S M L`, `--test-size N`, `--seed K`) writes `data/datasets/`:
`<arm>_<small|medium|large>_<train|val>.csv` and `<arm>_test.csv` for `arm` = `ned`, `scara`.
Columns: `q1_norm,q2_norm,q3_norm,x,y,z` (joints normalised to [-1, 1] with the robot's joint limits, `ik_utils/normalisation.py`; TCP in metres, robot frame).
Defaults: 1000 / 5000 / 20000 samples per arm before the 80/20 train/validation split (nested sets), 1000 test samples per arm, seed 42 (test set seed 42 + 1000).

## Task 3: training

`python scripts/train_network.py` trains ONE network for both arms per dataset size (Ned + SCARA sets combined).
Input `[is_scara, is_ned, x, y, z]` (x, y, z standardised with the training-set mean/std), output the 3 normalised joints.
It tries every combination of `--hidden`, `--activation` and `--lr` (e.g. `--hidden 64,64 128,128 --activation tanh relu --lr 0.001 0.0003`),
trains epoch by epoch up to `--epochs`, keeps the epoch with the lowest validation MSE (early stopping with `--patience`),
and saves the best combination per size. Other options: `--batch-size`, `--alpha`, `--sizes`, `--seed` (MLPRegressor `random_state`, default 0).
The test sets are not used.

Outputs: `models/ik_<size>.json` (weights, activation, input scaling, hyperparameters), `data/training/learning_curves.csv`
(train/validation MSE per epoch), `data/training/validation_summary.csv` (one row per network, incl. validation position error in mm).

Training was run in two rounds. Round 1: the default grid (3 layer sizes x relu/tanh, 300 epochs max), saved as
`data/training/round1_validation_summary.csv` and `round1_learning_curves.csv`. Round 2 (the models in `models/`):
`python scripts/train_network.py --hidden 128,128,128 --activation relu tanh --epochs 600 --patience 50`, which writes
`validation_summary.csv` and `learning_curves.csv` (a new run overwrites these two files). Seed 0 in both rounds.

## Task 4: evaluation

**4.A (no simulator):** `python scripts/evaluate_network.py` runs every model on both test sets:
target xyz → network → de-normalise → FK → position error (Euclidean, mm), plus joint errors (revolute: `atan2(sin(Δq), cos(Δq))` in rad,
SCARA shaft: `(Δd)²` in m²). Writes `data/eval/test_position_errors.csv`, `test_joint_errors.csv` and per-sample `test_samples_<model>_<arm>.csv`.

**4.B (Webots, first 100 test samples per arm):**
1. `python scripts/webots_eval.py export` writes `data/eval/webots_in_<model>_<arm>.csv` (predicted joints) and prints the `controllerArgs` to use.
2. For each of the 6 runs, set the robot's `controllerArgs` in `worlds/articulated.wbt` (Ned) or `worlds/scara.wbt` (SCARA) to the printed line, e.g.
   `--input data/eval/webots_in_large_ned.csv --output data/eval/webots_out_large_ned.csv --quit`, and run the world.
3. `python scripts/webots_eval.py compare` matches the measured TCP to the targets by sample index and writes `data/eval/webots_position_errors.csv`.
   Samples that did not settle are reported separately.

**Demo:** `worlds/ned_ann_demo.wbt` and `worlds/scara_ann_demo.wbt` run `controllers/ann_sphere_ik`: the arm follows the red sphere using the
trained network. Drag the sphere (shift + drag), or add `"--tour" "10"` to `controllerArgs` to move the sphere through the first 10 test targets.
`--model small|medium|large` picks the network.

## Results produced by the code

Numbers only, copied from the output files named below (mm, mean ± std). Test sets are 1000 samples per arm (Task 4.A);
Webots uses the first 100 test samples per arm, settled samples only (Task 4.B). Models in `models/` are the second training round.

| Model | Ned 4.A | Ned 4.B (Webots) | SCARA 4.A | SCARA 4.B (Webots) |
|---|---|---|---|---|
| small | 10.07 ± 7.84 | 9.48 ± 5.25 (94/100 settled) | 3.87 ± 2.43 | 3.86 ± 1.96 (100/100) |
| medium | 4.15 ± 2.74 | 4.41 ± 3.31 (95/100) | 2.65 ± 1.53 | 2.42 ± 1.21 (100/100) |
| large | 2.93 ± 1.86 | 2.82 ± 1.61 (95/100) | 1.39 ± 1.01 | 1.49 ± 1.13 (100/100) |

Files: `data/eval/test_position_errors.csv`, `test_joint_errors.csv` (4.A, position and all 18 joint-error sets),
`webots_position_errors.csv` and `webots_errors_<model>_<arm>.csv` (4.B), `tour_position_errors.csv` (demo tour, 20 test targets),
`data/training/validation_summary.csv` and `round1_validation_summary.csv` (validation results of the networks tried).
The Ned samples that did not settle in Webots are listed in the output of `python scripts/webots_eval.py compare`.

## Conventions

- Joint order follows the CW: Ned (`joint_1`, `joint_2`, `joint_3`) in rad; SCARA (`base_arm_motor`, `arm_motor`, `shaft_linear_motor`) in rad, rad, m.
- Fixed joints: Ned `joint_4..6` = 0, SCARA `shaft_rotation_motor` = 0.
- Random seeds: `make_fk_check_joints.py` 42, `make_dataset.py` 42 (test set 1042), `train_network.py` 0.

## Use of AI

Files marked "AI-assisted" in their header were first drafted with Claude (Anthropic) and then reviewed by the group. See the AI statement.

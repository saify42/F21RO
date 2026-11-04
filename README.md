# F20/21RO Coursework 1 - ANN inverse kinematics

One neural network that does inverse kinematics for both the Niryo Ned and the Epson SCARA in Webots.
You give it a target x, y, z plus which arm it's for, and it gives back the 3 joint values.

You need **Webots R2023b** and **Python 3.8+**.
Libraries: just the standard library and Webots' own `controller` module, except `scripts/train_network.py` which also needs numpy and scikit-learn.
The trained models are saved as JSON and run in plain Python (`ik_utils/ann_model.py`), so nothing in Webots needs numpy.

Run everything from the project folder (the one with this README in it). All paths are relative, nothing is hard coded.


The datasets, trained models and all our results are already in the repo, so you can skip straight to whatever step you want to check.

```
python scripts/make_fk_check_joints.py      # 1.C  joint values to test the FK with
  -> run worlds/articulated.wbt and worlds/scara.wbt in Webots
python scripts/evaluate_fk.py               # 1.C  FK vs Webots
python scripts/make_dataset.py              # 2    datasets
python scripts/train_network.py             # 3    training (needs numpy + sklearn)
python scripts/evaluate_network.py          # 4.A  test sets, no Webots
python scripts/webots_eval.py export        # 4.B  then run the 6 Webots runs (see below)
python scripts/webots_eval.py compare
  -> demo: run worlds/ned_ann_demo.wbt or worlds/scara_ann_demo.wbt in Webots (see "Video demo")
```


## What's where

```
kinematics/fk_ned.py, fk_scara.py   FK for each arm (Task 1.B), also has the motor names + joint limits
controllers/ned_controller/         Webots controllers (Task 1.A)
controllers/scara_controller/
controllers/ann_sphere_ik/          video demo: the arm follows the red sphere using the trained network
webots_utils/arm_runner.py          the code both controllers share: move, wait to settle, read TCP
ik_utils/normalisation.py           normalise / de-normalise joints to [-1, 1]
ik_utils/ann_model.py               network input, loading datasets, save/load models, predict()
scripts/                            everything you run from the terminal (see each task below)
data/fk_check/                      Task 1.C inputs and outputs
data/datasets/                      Task 2 datasets
data/training/                      Task 3 learning curves + validation results
models/                             the 3 trained models (ik_small, ik_medium, ik_large .json)
data/eval/                          Task 4 results
worlds/, protos/                    Webots worlds and the Ned robot (ned_ann_demo.wbt, scara_ann_demo.wbt are the demo worlds)
```

These came with the course repo and we didn't change them: `controllers/discover_devices`, `ned_keyboard`, `ned_simple`, `ned_sphere_ik`, `scara_simple`, `tcp_pose`, `scripts/ik_exact.py`, `scripts/ik_simple.py` and `protos/`.
The only course files we changed are the two worlds: `articulated.wbt` now runs `ned_controller`, and in `scara.wbt` the ScaraT6 runs `scara_controller` with `supervisor TRUE` (and the "position" robot doesn't run `tcp_pose` anymore).


## Task 1 - forward kinematics

**1.A controllers.** `ned_controller` and `scara_controller` take a list of joint values, move the arm, wait until the joints are at the target and stopped (or give up after 10 s simulated), then read the TCP from the supervisor relative to the robot. Reading the TCP is done the same way as the course's `tcp_pose.py`.

Options go in the robot's `controllerArgs` in the world file. All optional:

```
--input <csv>       joint values to visit (header = motor names, e.g. joint_1,joint_2,joint_3)
--output <csv>      where to save the results
--joints Q1 Q2 Q3   just do one pose and print it
--quit              close Webots at the end (otherwise it pauses)
```

With no options it reads `data/fk_check/<robot>_joints.csv` and writes `data/fk_check/<robot>_webots.csv`.
If the input file doesn't exist it just runs a few demo poses from the controller file.

Output columns: `cmd_*` (joints we sent, clamped to the limits), `meas_*` (joint sensors), `settled` (1 or 0), `settle_time_s`, `tcp_x/y/z` (metres, robot frame).

**1.B FK.** `kinematics/fk_ned.py` and `fk_scara.py`. Input is only the active joints, output is x, y, z in metres. The header of each file explains the maths. Running either file prints a few example poses.

**1.C checking the FK against Webots.**
1. `python scripts/make_fk_check_joints.py` -> 7 special poses + 200 random ones per robot (seed 42)
2. open `worlds/articulated.wbt` in Webots and press play (fast mode is fine). It goes through all 207 poses, saves `ned_webots.csv` and pauses. Same again with `worlds/scara.wbt`.
3. `python scripts/evaluate_fk.py` prints the errors in mm and saves `<robot>_fk_errors.csv` for plotting.

`data/fk_check/fk_summary.txt` is just a saved copy of what `evaluate_fk.py` printed.
For the Ned it compares two versions of the FK: the plain one from the coursework offsets (tilt = 0) and our final one which includes the small tilt in the PROTO file.


## Task 2 - datasets

`python scripts/make_dataset.py` writes to `data/datasets/`:
`<arm>_<small|medium|large>_train.csv`, `<arm>_<small|medium|large>_val.csv` and `<arm>_test.csv`, for arm = ned and scara.
Columns are `q1_norm, q2_norm, q3_norm, x, y, z` (joints normalised to [-1, 1] with the robot's limits, x y z in metres).

- sizes: 1000 / 5000 / 20000 samples per arm before the 80/20 split, test set 1000 per arm
- elbow-up only: Ned joint_3 >= 0, SCARA arm_motor >= 0
- SCARA shaft only sampled down to -0.17 m, because it hits the floor below that (we found this in 1.C)
- the sets are nested (small is inside medium is inside large)
- seed 42, test set uses 42 + 1000 = 1042

Options: `--sizes S M L`, `--test-size N`, `--seed K`.


## Task 3 - training

`python scripts/train_network.py` trains ONE network for both arms per dataset size (Ned + SCARA data combined), so 3 models: small, medium, large.

- input: `[is_scara, is_ned, x, y, z]`, x y z standardised with the training set mean/std
- output: the 3 normalised joints
- sklearn `MLPRegressor`, Adam, MSE loss, batch size 64, L2 alpha 1e-5
- trains one epoch at a time and keeps the epoch with the best validation MSE (early stopping with `--patience`)
- tries every combination of `--hidden`, `--activation` and `--lr` and keeps the best one per size
- seed 0 (MLPRegressor random_state)
- the test sets are never used here

Saves `models/ik_<size>.json`, `data/training/learning_curves.csv` (train/val MSE per epoch) and `data/training/validation_summary.csv` (one row per network tried).

We trained in two rounds:
- round 1 = the default grid (64-64, 128-128, 128-128-128 x relu/tanh, max 300 epochs). Results kept as `round1_learning_curves.csv` and `round1_validation_summary.csv`
- round 2 = the models in `models/`:
  `python scripts/train_network.py --hidden 128,128,128 --activation relu tanh --epochs 600 --patience 50`

Note a new run overwrites `learning_curves.csv` and `validation_summary.csv`.


## Task 4 - evaluation

**4.A (no Webots):** `python scripts/evaluate_network.py`
target x y z -> network -> de-normalise -> FK -> position error. Also the joint errors (wrapped angle for revolute joints, squared difference for the SCARA shaft).
Writes `data/eval/test_position_errors.csv`, `test_joint_errors.csv` and `test_samples_<model>_<arm>.csv`.

**4.B (Webots, first 100 test samples per arm):**
1. `python scripts/webots_eval.py export` - writes `data/eval/webots_in_<model>_<arm>.csv` and prints the 6 controllerArgs lines
2. for each of the 6, put the line in `controllerArgs` of `articulated.wbt` (ned) or `scara.wbt` (scara) and run the world. In the world file each argument is its own string, e.g.
   ```
   controllerArgs [
     "--input"
     "data/eval/webots_in_large_ned.csv"
     "--output"
     "data/eval/webots_out_large_ned.csv"
     "--quit"
   ]
   ```
3. `python scripts/webots_eval.py compare` - writes `data/eval/webots_position_errors.csv` and `webots_errors_<model>_<arm>.csv`

Samples that didn't settle (a few Ned poses where the arm touches itself) are left out of the stats and listed by `compare`.
Put `controllerArgs []` back afterwards so the worlds go back to the 1.C setup.


## Video demo - the network moving the arms

Open `worlds/ned_ann_demo.wbt` (Ned) or `worlds/scara_ann_demo.wbt` (SCARA) in Webots and press play.
Both run `controllers/ann_sphere_ik`, which is based on the course's `ned_sphere_ik` but uses our trained network instead of analytical IK. The same network and code drive both arms, only the arm flag, motor names and joint limits change.

Every 0.05 s (simulated) it:
1. reads the red sphere's position relative to the arm (supervisor, same as `ned_sphere_ik`)
2. runs the network on `[is_scara, is_ned, x, y, z]` and de-normalises the 3 outputs with that robot's limits
3. sends the joint values to the motors (the fixed joints stay at 0)

Every 0.5 s it prints the target, the predicted joints, the error our FK expects for those joints and the TCP error measured by the supervisor (this one is big while the arm is still moving).

Options in `controllerArgs`:

```
--arm ned|scara    which robot the controller is on (default ned)
--model NAME       uses models/ik_<NAME>.json (default large)
--tour N           moves the sphere through the first N test-set targets of that arm, 4 s each, then switches to free mode
```

The demo worlds are set to `--model large --tour 20`. In free mode (after the tour, or straight away without `--tour`) you can move the sphere yourself (select it, then shift + drag) and the arm follows it.


## Our results

Position error in mm (mean +- std). 4.A uses the whole test set (1000 per arm), 4.B the first 100 per arm, settled samples only.

| model  | Ned 4.A      | Ned 4.B (Webots)       | SCARA 4.A   | SCARA 4.B (Webots)   |
|--------|--------------|------------------------|-------------|----------------------|
| small  | 10.07 +- 7.84 | 9.48 +- 5.25 (94/100) | 3.87 +- 2.43 | 3.86 +- 1.96 (100/100) |
| medium | 4.15 +- 2.74 | 4.41 +- 3.31 (95/100)  | 2.65 +- 1.53 | 2.42 +- 1.21 (100/100) |
| large  | 2.93 +- 1.86 | 2.82 +- 1.61 (95/100)  | 1.39 +- 1.01 | 1.49 +- 1.13 (100/100) |

The joint errors are in `data/eval/test_joint_errors.csv`.


## Seeds

- `make_fk_check_joints.py`: 42
- `make_dataset.py`: 42 (test set 1042)
- `train_network.py`: 0


## Use of AI

Files marked "AI-assisted" in their header were first drafted with Claude (Anthropic) and then reviewed by the group. See the AI statement.

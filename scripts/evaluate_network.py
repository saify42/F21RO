"""
Task 4.A - evaluate the trained networks on the TEST sets, without the simulator.

For each model (small, medium, large) and each arm (Ned, SCARA), for every test sample:
    target xyz -> network -> normalised joints -> de-normalise (robot limits) -> our FK -> reached xyz
and two kinds of error are computed:

  * Position error [m]: Euclidean distance between the target and the reached position,
        e = sqrt((x_t - x_p)^2 + (y_t - y_p)^2 + (z_t - z_p)^2)
  * Joint errors, per joint, between the test set's true joint value and the predicted one:
        revolute joints (rad):   e = atan2(sin(q_true - q_pred), cos(q_true - q_pred))
            (the angle difference wrapped to [-pi, pi], so e.g. 3.1 and -3.1 rad count as close)
        prismatic joint (m^2):   e = (d_true - d_pred)^2      (SCARA shaft_linear_motor only)
    Ned: all 3 joints revolute. SCARA: q1, q2 revolute, the 3rd output is the prismatic shaft.

Mean and standard deviation are reported for the 6 position-error sets (3 models x 2 arms) and the
18 joint-error sets (3 models x 2 arms x 3 joints). The revolute rows also give the mean ABSOLUTE
error, because the signed errors can cancel out in the mean.

Outputs:
    data/eval/test_position_errors.csv     model, arm, n, mean_mm, std_mm, median_mm, max_mm
    data/eval/test_joint_errors.csv        model, arm, joint, kind, unit, mean, std, mean_abs
    data/eval/test_samples_<model>_<arm>.csv   per-sample errors (for histograms / plots)

Usage (from the project folder):  python scripts/evaluate_network.py [--models small medium large]

AI-assisted: first draft generated with Claude (Anthropic). Reviewed by: <names>
"""

import argparse
import csv
import math
import os
import statistics
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, PROJECT_ROOT)

from kinematics import fk_ned, fk_scara                    # noqa: E402
from ik_utils.normalisation import denormalise              # noqa: E402
from ik_utils import ann_model                              # noqa: E402

EVAL_DIR = os.path.join(PROJECT_ROOT, "data", "eval")
MODEL_NAMES = ("small", "medium", "large")
ROBOTS = {
    "ned": {"fk": fk_ned.fk_ned, "limits": fk_ned.JOINT_LIMITS, "joints": fk_ned.MOTOR_NAMES,
            "prismatic": (False, False, False)},
    "scara": {"fk": fk_scara.fk_scara, "limits": fk_scara.JOINT_LIMITS, "joints": fk_scara.MOTOR_NAMES,
              "prismatic": (False, False, True)},      # shaft_linear_motor moves in metres
}


def joint_error(q_true, q_pred, prismatic):
    if prismatic:
        return (q_true - q_pred) ** 2
    return math.atan2(math.sin(q_true - q_pred), math.cos(q_true - q_pred))


def evaluate(model, arm):
    """Per-sample rows: true joints, predicted joints, joint errors, position error [m]."""
    robot = ROBOTS[arm]
    xyz_test, q_norm_test = ann_model.load_dataset(arm, "test")
    rows = []
    for xyz, q_norm_true in zip(xyz_test, q_norm_test):
        q_true = denormalise(q_norm_true, robot["limits"])
        q_pred = denormalise(ann_model.predict(model, arm, xyz), robot["limits"])
        reached = robot["fk"](*q_pred)
        errors = [joint_error(t, p, pr) for t, p, pr in zip(q_true, q_pred, robot["prismatic"])]
        rows.append({"xyz": xyz, "q_true": q_true, "q_pred": q_pred, "joint_errors": errors,
                     "pos_error": math.dist(xyz, reached)})
    return rows


def write_samples(path, arm, rows):
    names = ROBOTS[arm]["joints"]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample", "x", "y", "z"] + [f"true_{n}" for n in names] + [f"pred_{n}" for n in names]
                        + [f"err_{n}" for n in names] + ["pos_error_m"])
        for i, r in enumerate(rows):
            writer.writerow([i] + r["xyz"] + r["q_true"] + r["q_pred"] + r["joint_errors"] + [r["pos_error"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    args = parser.parse_args()
    os.makedirs(EVAL_DIR, exist_ok=True)

    pos_rows, joint_rows = [], []
    for name in args.models:
        model = ann_model.load_model(os.path.join(ann_model.MODEL_DIR, f"ik_{name}.json"))
        for arm, robot in ROBOTS.items():
            rows = evaluate(model, arm)
            write_samples(os.path.join(EVAL_DIR, f"test_samples_{name}_{arm}.csv"), arm, rows)
            pos_mm = [1000.0 * r["pos_error"] for r in rows]
            pos_rows.append([name, arm, len(rows), statistics.mean(pos_mm), statistics.pstdev(pos_mm),
                             statistics.median(pos_mm), max(pos_mm)])
            print(f"{name:<6} {arm:<5}  position error {pos_rows[-1][3]:7.2f} +- {pos_rows[-1][4]:6.2f} mm")
            for j, (joint, prismatic) in enumerate(zip(robot["joints"], robot["prismatic"])):
                e = [r["joint_errors"][j] for r in rows]
                joint_rows.append([name, arm, joint, "prismatic" if prismatic else "revolute",
                                   "m^2" if prismatic else "rad", statistics.mean(e), statistics.pstdev(e),
                                   statistics.mean(abs(v) for v in e)])
                print(f"    {joint:<20} mean {joint_rows[-1][5]: .3e}  std {joint_rows[-1][6]:.3e} "
                      f"{joint_rows[-1][4]}")

    with open(os.path.join(EVAL_DIR, "test_position_errors.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "arm", "n", "mean_mm", "std_mm", "median_mm", "max_mm"])
        writer.writerows(pos_rows)
    with open(os.path.join(EVAL_DIR, "test_joint_errors.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "arm", "joint", "kind", "unit", "mean", "std", "mean_abs"])
        writer.writerows(joint_rows)
    print(f"\nSaved to {os.path.relpath(EVAL_DIR, PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()

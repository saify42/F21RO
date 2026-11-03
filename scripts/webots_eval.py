"""
Task 4.B - evaluate the trained networks in Webots 

Step 1  export: for the FIRST 100 test samples of each arm, predict the joints with each model and
        write them as controller input, one CSV per (model, arm), header = the motor names:
            data/eval/webots_in_<model>_<arm>.csv     Ned: joint_1,joint_2,joint_3
                                                      SCARA: base_arm_motor,arm_motor,shaft_linear_motor
Step 2  run Webots: set the Robot node's controllerArgs in the world file (articulated.wbt for the
        Ned, scara.wbt for the SCARA) to e.g.
            --input data/eval/webots_in_large_ned.csv --output data/eval/webots_out_large_ned.csv --quit
        and run the simulation; repeat for every (model, arm). The export step prints the 6 lines.
Step 3  compare: for every webots_out_<model>_<arm>.csv found, match each row to its target by the
        `sample` index (= row of the input file = test sample index) and compute
            position error = |TCP measured by the supervisor - target xyz|   [mm]
        Samples that did not settle (`settled` = 0, e.g. a link blocked by the floor or the robot itself)
        are reported separately and left out of the statistics.
        Writes data/eval/webots_position_errors.csv and per-sample webots_errors_<model>_<arm>.csv.

        AI- assisted and has been reviewed


"""

import argparse
import csv
import math
import os
import statistics
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, PROJECT_ROOT)

from kinematics import fk_ned, fk_scara                    
from ik_utils.normalisation import denormalise              
from ik_utils import ann_model                              

EVAL_DIR = os.path.join(PROJECT_ROOT, "data", "eval")
MODEL_NAMES = ("small", "medium", "large")
ROBOTS = {"ned": (fk_ned.MOTOR_NAMES, fk_ned.JOINT_LIMITS, "articulated.wbt"),
          "scara": (fk_scara.MOTOR_NAMES, fk_scara.JOINT_LIMITS, "scara.wbt")}


def rel(path):
    return os.path.relpath(path, PROJECT_ROOT)


def export(n):
    os.makedirs(EVAL_DIR, exist_ok=True)
    for name in MODEL_NAMES:
        model = ann_model.load_model(os.path.join(ann_model.MODEL_DIR, f"ik_{name}.json"))
        for arm, (motors, limits, world) in ROBOTS.items():
            xyz_test, _ = ann_model.load_dataset(arm, "test")
            path = os.path.join(EVAL_DIR, f"webots_in_{name}_{arm}.csv")
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(motors)
                for xyz in xyz_test[:n]:
                    writer.writerow(denormalise(ann_model.predict(model, arm, xyz), limits))
            out = os.path.join(EVAL_DIR, f"webots_out_{name}_{arm}.csv")
            print(f"{world:<16} controllerArgs: --input {rel(path)} --output {rel(out)} --quit")


def compare():
    summary = []
    for name in MODEL_NAMES:
        for arm in ROBOTS:
            path = os.path.join(EVAL_DIR, f"webots_out_{name}_{arm}.csv")
            if not os.path.exists(path):
                print(f"missing {rel(path)} (run it in Webots first)")
                continue
            xyz_test, _ = ann_model.load_dataset(arm, "test")
            settled_mm, blocked, rows = [], [], []
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    i = int(row["sample"])
                    measured = [float(row["tcp_x"]), float(row["tcp_y"]), float(row["tcp_z"])]
                    error_mm = 1000.0 * math.dist(measured, xyz_test[i])
                    ok = row["settled"] == "1"
                    rows.append([i, *xyz_test[i], *measured, int(ok), error_mm])
                    if ok:
                        settled_mm.append(error_mm)
                    else:
                        blocked.append((i, error_mm))
            with open(os.path.join(EVAL_DIR, f"webots_errors_{name}_{arm}.csv"), "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["sample", "x", "y", "z", "tcp_x", "tcp_y", "tcp_z", "settled", "pos_error_mm"])
                writer.writerows(rows)
            summary.append([name, arm, len(settled_mm), len(blocked), statistics.mean(settled_mm),
                            statistics.pstdev(settled_mm), statistics.median(settled_mm), max(settled_mm)])
            print(f"{name:<6} {arm:<5} settled {len(settled_mm):3d}: {summary[-1][4]:7.2f} +- {summary[-1][5]:6.2f} mm"
                  + (f"   not settled: " + ", ".join(f"#{i} ({e:.1f} mm)" for i, e in blocked) if blocked else ""))
    with open(os.path.join(EVAL_DIR, "webots_position_errors.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "arm", "n_settled", "n_not_settled", "mean_mm", "std_mm", "median_mm", "max_mm"])
        writer.writerows(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = parser.add_subparsers(dest="step", required=True)
    sub.add_parser("export").add_argument("--n", type=int, default=100, help="first N test samples per arm")
    sub.add_parser("compare")
    args = parser.parse_args()
    if args.step == "export":
        export(args.n)
    else:
        compare()


if __name__ == "__main__":
    main()

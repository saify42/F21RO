"""
Task 4.B: checks the trained models in Webots, using the first 100 test samples per arm.
 
1. export: predicts the joints for each model and arm, writes them to
   data/eval/webots_in_<model>_<arm>.csv and prints the controllerArgs to use.
2. In Webots: put a printed line into the controllerArgs of articulated.wbt (Ned) or
   scara.wbt (SCARA) and run the world. Do this for all 6. The controller saves the
   measured TCP to webots_out_<model>_<arm>.csv.
3. compare: matches each result to its target by sample number and works out the Euclidean
   distance between the measured TCP and the target, in mm. Samples that didn't settle are
   listed separately and not included in the mean and std.
 
The difference from Task 4.A is that the final position comes from the simulator, not from
our FK.
Run: python scripts/webots_eval.py export   then   python scripts/webots_eval.py compare
 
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

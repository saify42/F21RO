"""
Task 1.C

For every row of data/fk_check/<robot>_webots.csv (written by the controllers):
    error = TCP measured by the supervisor - TCP predicted by our FK
This is computed for two sets of FK inputs:
    FK(commanded joints)  total error = FK model error + the arm not exactly reaching the target
    FK(measured joints)   leaves out joint tracking: FK of the PositionSensor readings
For each set the script prints, in millimetres:
    the per-axis mean and std. The mean is the constant part of the error (bias) and
      the std is the part that changes from pose to pose;
    the Euclidean error: mean, std, median and max.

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

from kinematics import fk_ned, fk_scara  # noqa: E402

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "fk_check")


FK_MODELS = {
    "ned": [("ideal", "CW offsets only (tilt = 0)", lambda q: fk_ned.fk_ned(*q, tilt=0.0)),
            ("final", "final model (with PROTO arm-plane tilt)", lambda q: fk_ned.fk_ned(*q))],
    "scara": [("final", "final model", lambda q: fk_scara.fk_scara(*q))],
}
MOTOR_NAMES = {"ned": fk_ned.MOTOR_NAMES, "scara": fk_scara.MOTOR_NAMES}


def load_measurements(robot):
    path = os.path.join(DATA_DIR, f"{robot}_webots.csv")
    if not os.path.exists(path):
        sys.exit(f"{os.path.relpath(path, PROJECT_ROOT)} not found - run the {robot} Webots world first.")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    names = MOTOR_NAMES[robot]
    return [{
        "sample": int(row["sample"]),
        "cmd": [float(row[f"cmd_{n}"]) for n in names],
        "meas": [float(row[f"meas_{n}"]) for n in names],
        "settled": row["settled"] == "1",
        "tcp": [float(row["tcp_x"]), float(row["tcp_y"]), float(row["tcp_z"])],
    } for row in rows]


def error_mm(sample, fk, joints):
    """Measured minus predicted TCP, per axis, in mm. `joints` is "cmd" or "meas"."""
    return [1000 * (m - p) for m, p in zip(sample["tcp"], fk(sample[joints]))]


def norm(v):
    return math.sqrt(sum(c * c for c in v))


def describe(errors):
    """Per-axis mean/std and Euclidean mean/std/median/max of error vectors (mm).
    std is the population standard deviation (same as numpy.std's default)."""
    axes = list(zip(*errors))
    lengths = [norm(e) for e in errors]
    return {
        "mean_xyz": [statistics.fmean(a) for a in axes],
        "std_xyz": [statistics.pstdev(a) for a in axes],
        "mean": statistics.fmean(lengths), "std": statistics.pstdev(lengths),
        "median": statistics.median(lengths), "max": max(lengths),
    }


def print_stats(label, s):
    mx, my, mz = s["mean_xyz"]
    sx, sy, sz = s["std_xyz"]
    print(f"  {label:<21} {mx:8.3f} {my:8.3f} {mz:8.3f} | {sx:7.3f} {sy:7.3f} {sz:7.3f} | "
          f"{s['mean']:7.3f} {s['std']:7.3f} {s['median']:7.3f} {s['max']:8.3f}")


def print_sample(s, fk):
    e_meas, e_cmd = error_mm(s, fk, "meas"), error_mm(s, fk, "cmd")
    gap = [m - c for m, c in zip(s["meas"], s["cmd"])]
    print(f"   sample {s['sample']:4d}  cmd={[round(q, 4) for q in s['cmd']]}  "
          f"meas-cmd={[round(g, 4) for g in gap]}  "
          f"|e| FK(cmd)={norm(e_cmd):.3f}  FK(meas)={norm(e_meas):.3f}  "
          f"e(meas)=({e_meas[0]:.3f}, {e_meas[1]:.3f}, {e_meas[2]:.3f})")


def save_errors(robot, samples):
    rows = []
    for s in samples:
        row = {"sample": s["sample"], "settled": int(s["settled"])}
        row.update({f"cmd_{n}": q for n, q in zip(MOTOR_NAMES[robot], s["cmd"])})
        for key, _, fk in FK_MODELS[robot]:
            e_meas, e_cmd = error_mm(s, fk, "meas"), error_mm(s, fk, "cmd")
            row.update({f"{key}_meas_err_{axis}_mm": c for axis, c in zip("xyz", e_meas)})
            row[f"{key}_meas_err_norm_mm"] = norm(e_meas)
            row[f"{key}_cmd_err_norm_mm"] = norm(e_cmd)
        rows.append(row)
    path = os.path.join(DATA_DIR, f"{robot}_fk_errors.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f" Per-sample errors saved to {os.path.relpath(path, PROJECT_ROOT)}")


def evaluate(robot):
    samples = load_measurements(robot)
    settled = [s for s in samples if s["settled"]]
    unsettled = [s for s in samples if not s["settled"]]
    print(f"\n=== {robot.upper()}: {len(samples)} samples, {len(settled)} settled. "
          f"Statistics use the settled samples. ===")
    print(f"  {'error = Webots - FK':<21} {'mean_x':>8} {'mean_y':>8} {'mean_z':>8} | {'std_x':>7} {'std_y':>7} "
          f"{'std_z':>7} | {'|e|mean':>7} {'std':>7} {'median':>7} {'max':>8}   [mm]")

    for _, description, fk in FK_MODELS[robot]:
        print(f" {description}")
        if settled:
            print_stats("FK(commanded joints)", describe([error_mm(s, fk, "cmd") for s in settled]))
            print_stats("FK(measured joints)", describe([error_mm(s, fk, "meas") for s in settled]))

    _, _, final_fk = FK_MODELS[robot][-1]
    print(" 5 largest errors among settled samples (final model) [mm]:")
    for s in sorted(settled, key=lambda s: -norm(error_mm(s, final_fk, "meas")))[:5]:
        print_sample(s, final_fk)
    if unsettled:
        print(f" {len(unsettled)} sample(s) did NOT settle at the commanded joints:")
        for s in unsettled:
            print_sample(s, final_fk)
    save_errors(robot, samples)


def main():
    parser = argparse.ArgumentParser(description="Compare our FK with the TCP measured in Webots.")
    parser.add_argument("--robot", choices=["ned", "scara", "both"], default="both")
    args = parser.parse_args()
    for robot in (["ned", "scara"] if args.robot == "both" else [args.robot]):
        evaluate(robot)


if __name__ == "__main__":
    main()

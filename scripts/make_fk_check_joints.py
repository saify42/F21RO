"""
Task 1.C.

Writes, for each robot:
    data/fk_check/ned_joints.csv     columns joint_1, joint_2, joint_3                      [rad]
    data/fk_check/scara_joints.csv   columns base_arm_motor, arm_motor, shaft_linear_motor  [rad, rad, m]

    AI- assisted and has been reviewed

"""

import argparse
import csv
import os
import random
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, PROJECT_ROOT)

from kinematics import fk_ned, fk_scara 

ROBOTS = {"ned": fk_ned, "scara": fk_scara}
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "fk_check")


def special_poses(limits):
    """Zero pose, then each joint at its lower and upper limit with the others at 0."""
    poses = [[0.0] * len(limits)]
    for joint, (low, high) in enumerate(limits):
        for value in (low, high):
            pose = [0.0] * len(limits)
            pose[joint] = value
            poses.append(pose)
    return poses


def random_poses(limits, n, rng):
    """n configurations, each joint uniform over its full range."""
    return [[rng.uniform(low, high) for low, high in limits] for _ in range(n)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--n", type=int, default=200, help="random configurations per robot")
    parser.add_argument("--seed", type=int, default=42, help="random seed (state it in the report)")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for robot, module in ROBOTS.items():
        poses = special_poses(module.JOINT_LIMITS) + random_poses(module.JOINT_LIMITS, args.n, rng)
        path = os.path.join(OUTPUT_DIR, f"{robot}_joints.csv")
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(module.MOTOR_NAMES)
            writer.writerows([[round(q, 6) for q in pose] for pose in poses])
        print(f"Wrote {len(poses)} configurations to {os.path.relpath(path, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

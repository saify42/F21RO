"""
Task 2 - create the training / validation / test datasets for the ANN inverse kinematics.

For each arm (Ned, SCARA) this script
  1. draws random joint values inside the allowed (elbow-up) ranges,
  2. calculates the TCP position (x, y, z) of each with our forward kinematics (Task 1.B),
  3. normalises the joint values to [-1, 1],
  4. splits them ~80/20 into training and validation sets, in 3 NESTED sizes,
  5. creates a separate test set that shares no samples with the others.

  We use one network for both arms. Its input is [is_scara, is_ned, x, y, z], where the flags
say which robot the target is for (SCARA = [1, 0], Ned = [0, 1]). The network needs this
because the same x, y, z means completely different joint values on the two arms.
x, y and z are standardised with the mean and std of the training set, because the Ned's
workspace is much bigger than the SCARA's (the SCARA's z only covers about 0.17 m).
 
The output is three normalised joint values in [-1, 1]:
q1 = joint_1 / base_arm_motor, q2 = joint_2 / arm_motor, q3 = joint_3 / shaft_linear_motor.
predict() clips them to [-1, 1] so the de-normalised joints never go past the limits.
  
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
from ik_utils.normalisation import normalise     

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "datasets")
SIZE_NAMES = ("small", "medium", "large")
VALIDATION_EVERY = 5     # every 5th sample is validation -> 80 / 20 split
TEST_SEED_OFFSET = 1000  # test set seed = seed + this, so it never repeats the training stream

# For each arm: the FK function, the robot's joint limits (used for normalisation) and the range we
ROBOTS = {
    "ned": {
        "fk": fk_ned.fk_ned,
        "limits": fk_ned.JOINT_LIMITS,                    # ((-2.8, 2.8), (-0.8, 0.8), (-1.5, 1.3))
        "sample_ranges": ((-2.8, 2.8), (-0.8, 0.8), (0.0, 1.3)),     # q3 (elbow) >= 0: elbow-up
    },
    "scara": {
        "fk": fk_scara.fk_scara,
        "limits": fk_scara.JOINT_LIMITS,                  # ((-0.73, 0.73), (-0.83, 0.83), (-0.2, 0.0))
        "sample_ranges": ((-0.73, 0.73), (0.0, 0.83), (-0.17, 0.0)),  # q2 (elbow) >= 0; q4 above the floor
    },
}


def make_samples(robot, n, seed):
    """n random joint configurations and their TCP positions, as (joints, xyz) pairs.
    The stream is deterministic: the first k samples are the same for any n >= k (needed for nesting)."""
    rng = random.Random(seed)
    samples = []
    for _ in range(n):
        joints = [rng.uniform(low, high) for low, high in robot["sample_ranges"]]
        samples.append((joints, robot["fk"](*joints)))
    return samples


def write_csv(path, robot, samples):
    """One row per sample: normalised joints, then x, y, z [m]."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["q1_norm", "q2_norm", "q3_norm", "x", "y", "z"])
        for joints, xyz in samples:
            writer.writerow(normalise(joints, robot["limits"]) + list(xyz))


def split_train_val(samples):
    """Role by index: every VALIDATION_EVERY-th sample is validation (80/20). Index-based, so nested."""
    train = [s for i, s in enumerate(samples) if i % VALIDATION_EVERY != VALIDATION_EVERY - 1]
    val = [s for i, s in enumerate(samples) if i % VALIDATION_EVERY == VALIDATION_EVERY - 1]
    return train, val


def make_arm_datasets(arm, robot, sizes, test_size, seed):
    pool = make_samples(robot, max(sizes), seed)  # largest set; smaller ones are its first n samples
    for name, n in zip(SIZE_NAMES, sizes):
        train, val = split_train_val(pool[:n])
        write_csv(os.path.join(OUTPUT_DIR, f"{arm}_{name}_train.csv"), robot, train)
        write_csv(os.path.join(OUTPUT_DIR, f"{arm}_{name}_val.csv"), robot, val)
        print(f"  {arm:<5} {name:<6}: {n:6d} samples -> {len(train):6d} train / {len(val):5d} validation")

    test = make_samples(robot, test_size, seed + TEST_SEED_OFFSET)
    seen = {tuple(joints) for joints, _ in pool}
    duplicates = sum(tuple(joints) in seen for joints, _ in test)
    if duplicates:
        raise RuntimeError(f"{arm}: {duplicates} test samples also appear in the training/validation pool")
    write_csv(os.path.join(OUTPUT_DIR, f"{arm}_test.csv"), robot, test)
    print(f"  {arm:<5} test  : {test_size:6d} samples (no overlap with train/validation)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--sizes", type=int, nargs=3, default=[1000, 5000, 20000],
                        metavar=("SMALL", "MEDIUM", "LARGE"),
                        help="samples per arm BEFORE the 80/20 split (smallest must be >= 1000)")
    parser.add_argument("--test-size", type=int, default=1000, help="test samples per arm (must be >= 500)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (state it in the report)")
    args = parser.parse_args()

    if not args.sizes[0] < args.sizes[1] < args.sizes[2]:
        parser.error("--sizes must be increasing (small < medium < large)")
    if args.sizes[0] < 1000 or args.test_size < 500:
        parser.error("brief: smallest set >= 1000 samples before the split, test set >= 500")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Writing datasets to {os.path.relpath(OUTPUT_DIR, PROJECT_ROOT)} (seed {args.seed})")
    for arm, robot in ROBOTS.items():
        make_arm_datasets(arm, robot, args.sizes, args.test_size, args.seed)


if __name__ == "__main__":
    main()

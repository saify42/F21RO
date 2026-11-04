"""
Helper functions for the IK network (Tasks 3 and 4): building the inputs, loading the
datasets, saving/loading models and running them.
 
We use one network for both arms. Its input is [is_scara, is_ned, x, y, z], where the flags
say which robot the target is for (SCARA = [1, 0], Ned = [0, 1]). The network needs this
because the same x, y, z means completely different joint values on the two arms.
x, y and z are standardised with the mean and std of the training set, because the Ned's
workspace is much bigger than the SCARA's (the SCARA's z only covers about 0.17 m).
 
The output is three normalised joint values in [-1, 1]:
q1 = joint_1 / base_arm_motor, q2 = joint_2 / arm_motor, q3 = joint_3 / shaft_linear_motor.
predict() clips them to [-1, 1] so the de-normalised joints never go past the limits.
 
Models are saved as JSON instead of pickle. That way they don't depend on the scikit-learn
version, and predict() only needs plain Python, so it also runs inside the Webots
controllers without numpy.

AI- assisted and has been reviewed
"""

import csv
import json
import math
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATASET_DIR = os.path.join(PROJECT_ROOT, "data", "datasets")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")

ARMS = ("ned", "scara")
ARM_FLAGS = {"scara": [1.0, 0.0], "ned": [0.0, 1.0]}   # [is_scara, is_ned]


def load_dataset(arm, split):
    xyz, q_norm = [], []
    with open(os.path.join(DATASET_DIR, f"{arm}_{split}.csv"), newline="") as f:
        for row in csv.DictReader(f):
            q_norm.append([float(row["q1_norm"]), float(row["q2_norm"]), float(row["q3_norm"])])
            xyz.append([float(row["x"]), float(row["y"]), float(row["z"])])
    return xyz, q_norm


def raw_inputs(arm, xyz_rows):
    return [ARM_FLAGS[arm] + list(xyz) for xyz in xyz_rows]


def scale_inputs(rows, xyz_mean, xyz_std):
    return [row[:2] + [(v - m) / s for v, m, s in zip(row[2:], xyz_mean, xyz_std)] for row in rows]


def save_model(path, coefs, intercepts, activation, xyz_mean, xyz_std, info):
    model = {"activation": activation, "xyz_mean": list(xyz_mean), "xyz_std": list(xyz_std),
             "coefs": coefs, "intercepts": intercepts, "info": info}
    with open(path, "w") as f:
        json.dump(model, f)


def load_model(path):
    with open(path) as f:
        return json.load(f)


_ACTIVATIONS = {
    "relu": lambda v: v if v > 0.0 else 0.0,
    "tanh": math.tanh,
    "logistic": lambda v: 1.0 / (1.0 + math.exp(-v)),
    "identity": lambda v: v,
}


def predict(model, arm, xyz):
    layer = scale_inputs(raw_inputs(arm, [xyz]), model["xyz_mean"], model["xyz_std"])[0]
    act = _ACTIVATIONS[model["activation"]]
    n_layers = len(model["coefs"])
    for i, (weights, bias) in enumerate(zip(model["coefs"], model["intercepts"])):
        out = list(bias)
        for value, row in zip(layer, weights):
            for j, w in enumerate(row):
                out[j] += value * w
        layer = out if i == n_layers - 1 else [act(v) for v in out]
    return [max(-1.0, min(1.0, v)) for v in layer]

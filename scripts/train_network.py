"""
Task 3 - train ONE neural network for the inverse kinematics of BOTH arms.

For each dataset size this script
  1. combines the Ned and SCARA TRAINING sets of that size into one training set, and the two
     VALIDATION sets into one validation set 
  2. builds the inputs and standardises x, y, z with the mean / std
     of the combined training set ;
  3. trains an sklearn MLPRegressor  for every
     hyperparameter combination given on the command line, one epoch at a time with partial_fit,
     and after each epoch records the training and validation MSE;
  4. keeps, for each combination, the weights of the epoch with the lowest validation MSE
  5. picks the combination with the lowest validation MSE and saves it as models/ik_<size>.json.

  AI- assisted and has been reviewed

"""

import argparse
import csv
import itertools
import math
import os
import sys
import time

import numpy as np
from sklearn.neural_network import MLPRegressor

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, PROJECT_ROOT)

from kinematics import fk_ned, fk_scara                    # noqa: E402
from ik_utils.normalisation import denormalise              # noqa: E402
from ik_utils import ann_model                              # noqa: E402

TRAINING_DIR = os.path.join(PROJECT_ROOT, "data", "training")
SIZE_NAMES = ("small", "medium", "large")
FK = {"ned": (fk_ned.fk_ned, fk_ned.JOINT_LIMITS), "scara": (fk_scara.fk_scara, fk_scara.JOINT_LIMITS)}


def load_combined(split):
    """Ned + SCARA rows of one split as raw inputs X (n x 5), targets Y (n x 3) and the arm of each row."""
    X, Y, arms = [], [], []
    for arm in ann_model.ARMS:
        xyz, q_norm = ann_model.load_dataset(arm, split)
        X += ann_model.raw_inputs(arm, xyz)
        Y += q_norm
        arms += [arm] * len(xyz)
    return np.array(X), np.array(Y), np.array(arms)


def scale(X, xyz_mean, xyz_std):
    """numpy version of ann_model.scale_inputs: standardise columns 2..4 (x, y, z), keep the flags."""
    X = X.copy()
    X[:, 2:] = (X[:, 2:] - xyz_mean) / xyz_std
    return X


def position_errors_mm(arm, xyz_true, q_norm_pred):
    """Euclidean distance [mm] between the targets and FK(de-normalised predicted joints)."""
    fk, limits = FK[arm]
    errors = []
    for target, q in zip(xyz_true, q_norm_pred):
        reached = fk(*denormalise(np.clip(q, -1.0, 1.0), limits))
        errors.append(1000.0 * math.dist(target, reached))
    return np.array(errors)


def train_one(config, X_train, Y_train, X_val, Y_val, args):
    """Train one network epoch by epoch; return it with the best-validation weights and its learning curve."""
    net = MLPRegressor(hidden_layer_sizes=config["hidden"], activation=config["activation"],
                       solver="adam", learning_rate_init=config["lr"], batch_size=args.batch_size,
                       alpha=args.alpha, random_state=args.seed, shuffle=True)
    curve, best = [], {"val_mse": math.inf, "epoch": 0}
    for epoch in range(1, args.epochs + 1):
        net.partial_fit(X_train, Y_train)       
        train_mse = float(np.mean((net.predict(X_train) - Y_train) ** 2))
        val_mse = float(np.mean((net.predict(X_val) - Y_val) ** 2))
        curve.append((epoch, train_mse, val_mse))
        if val_mse < best["val_mse"]:
            best = {"val_mse": val_mse, "epoch": epoch,
                    "coefs": [w.copy() for w in net.coefs_], "intercepts": [b.copy() for b in net.intercepts_]}
        elif epoch - best["epoch"] >= args.patience:
            break
    net.coefs_, net.intercepts_ = best["coefs"], best["intercepts"]   
    return net, best, curve


def config_name(config):
    return f"h{'-'.join(map(str, config['hidden']))}_{config['activation']}_lr{config['lr']:g}"


def train_size(size, configs, args, curve_writer, summary_writer):
    X_train, Y_train, _ = load_combined(f"{size}_train")
    X_val, Y_val, val_arms = load_combined(f"{size}_val")
    xyz_mean, xyz_std = X_train[:, 2:].mean(axis=0), X_train[:, 2:].std(axis=0)
    X_train_s, X_val_s = scale(X_train, xyz_mean, xyz_std), scale(X_val, xyz_mean, xyz_std)
    print(f"\n[{size}] {len(X_train)} training / {len(X_val)} validation samples (Ned + SCARA)")

    results = []
    for config in configs:
        start = time.time()
        net, best, curve = train_one(config, X_train_s, Y_train, X_val_s, Y_val, args)
        for epoch, train_mse, val_mse in curve:
            curve_writer.writerow([size, config_name(config), epoch, f"{train_mse:.6g}", f"{val_mse:.6g}"])
        pred = net.predict(X_val_s)
        pos = {arm: position_errors_mm(arm, X_val[val_arms == arm, 2:], pred[val_arms == arm])
               for arm in ann_model.ARMS}
        results.append((best["val_mse"], config, net, best, pos))
        print(f"  {config_name(config):<28} best epoch {best['epoch']:4d}/{len(curve):4d}  "
              f"val MSE {best['val_mse']:.2e}  val pos. error Ned {pos['ned'].mean():6.2f} mm, "
              f"SCARA {pos['scara'].mean():6.2f} mm  ({time.time() - start:.0f} s)")

    chosen = min(results, key=lambda r: r[0])
    for val_mse, config, net, best, pos in results:
        summary_writer.writerow([size, config_name(config), "-".join(map(str, config["hidden"])),
                                 config["activation"], config["lr"], args.batch_size, args.alpha, args.seed,
                                 best["epoch"], f"{val_mse:.6g}",
                                 f"{pos['ned'].mean():.4f}", f"{pos['ned'].std():.4f}",
                                 f"{pos['scara'].mean():.4f}", f"{pos['scara'].std():.4f}", int(config is chosen[1])])
    save_chosen(size, chosen, xyz_mean, xyz_std, args)


def save_chosen(size, chosen, xyz_mean, xyz_std, args):
    val_mse, config, net, best, pos = chosen
    path = os.path.join(ann_model.MODEL_DIR, f"ik_{size}.json")
    info = {"size": size, "config": config_name(config), "hidden": list(config["hidden"]),
            "learning_rate_init": config["lr"], "batch_size": args.batch_size, "alpha": args.alpha,
            "seed": args.seed, "best_epoch": best["epoch"], "val_mse": val_mse,
            "val_pos_error_mm": {arm: float(pos[arm].mean()) for arm in pos}}
    ann_model.save_model(path, [w.tolist() for w in net.coefs_], [b.tolist() for b in net.intercepts_],
                         config["activation"], xyz_mean.tolist(), xyz_std.tolist(), info)
    check_saved_model(path, net, xyz_mean, xyz_std)
    print(f"  -> selected {config_name(config)}, saved {os.path.relpath(path, PROJECT_ROOT)}")


def check_saved_model(path, net, xyz_mean, xyz_std):
    """The pure-Python predict() on the saved JSON must give the same output as sklearn."""
    model = ann_model.load_model(path)
    for arm, xyz in (("ned", [0.2, 0.1, 0.3]), ("scara", [0.3, -0.1, 0.1])):
        x = scale(np.array(ann_model.raw_inputs(arm, [xyz])), xyz_mean, xyz_std)
        expected = np.clip(net.predict(x)[0], -1.0, 1.0)
        if not np.allclose(ann_model.predict(model, arm, xyz), expected, atol=1e-9):
            raise RuntimeError(f"{path}: saved model does not reproduce the trained network")


def parse_hidden(text):
    return tuple(int(n) for n in text.split(","))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--sizes", nargs="+", choices=SIZE_NAMES, default=list(SIZE_NAMES))
    parser.add_argument("--hidden", nargs="+", type=parse_hidden, default=[(64, 64), (128, 128), (128, 128, 128)],
                        help="hidden layer sizes, comma-separated per network, e.g. 128,128")
    parser.add_argument("--activation", nargs="+", choices=("relu", "tanh", "logistic"), default=["relu", "tanh"])
    parser.add_argument("--lr", nargs="+", type=float, default=[1e-3], help="Adam initial learning rate(s)")
    parser.add_argument("--epochs", type=int, default=300, help="maximum epochs")
    parser.add_argument("--patience", type=int, default=30, help="stop after this many epochs without improvement")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=1e-5, help="L2 regularisation")
    parser.add_argument("--seed", type=int, default=0, help="MLPRegressor random_state (state it in the report)")
    args = parser.parse_args()

    configs = [{"hidden": h, "activation": a, "lr": lr}
               for h, a, lr in itertools.product(args.hidden, args.activation, args.lr)]
    os.makedirs(TRAINING_DIR, exist_ok=True)
    os.makedirs(ann_model.MODEL_DIR, exist_ok=True)
    with open(os.path.join(TRAINING_DIR, "learning_curves.csv"), "w", newline="") as curves, \
            open(os.path.join(TRAINING_DIR, "validation_summary.csv"), "w", newline="") as summary:
        curve_writer, summary_writer = csv.writer(curves), csv.writer(summary)
        curve_writer.writerow(["size", "config", "epoch", "train_mse", "val_mse"])
        summary_writer.writerow(["size", "config", "hidden", "activation", "lr", "batch_size", "alpha", "seed",
                                 "best_epoch", "val_mse", "ned_pos_err_mean_mm", "ned_pos_err_std_mm",
                                 "scara_pos_err_mean_mm", "scara_pos_err_std_mm", "selected"])
        for size in args.sizes:
            train_size(size, configs, args, curve_writer, summary_writer)


if __name__ == "__main__":
    main()

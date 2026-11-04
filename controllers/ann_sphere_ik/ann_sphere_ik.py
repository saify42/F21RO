"""
Demo controller for the video: the arm follows the red target sphere using the TRAINED NETWORK
(Task 3) instead of analytical IK. Based on the course's ned_sphere_ik example.
Worlds: worlds/ned_ann_demo.wbt (Ned) and worlds/scara_ann_demo.wbt (SCARA).

Every COMMAND_PERIOD seconds:
  1. read the sphere's position in the ARM's frame (supervisor getPose, as in ned_sphere_ik),
  2. network: [is_scara, is_ned, x, y, z] -> normalised joints -> de-normalise with the robot's limits,
  3. command the 3 active motors (fixed joints held at 0).
Every PRINT_PERIOD seconds it prints the target, the predicted joints, the position our FK expects
for them, and the TCP position/error measured by the supervisor.

The same network and code drive both arms; only the arm flag, the motor names and the joint limits
differ (Ned: joint_1..3 in rad; SCARA: base_arm_motor, arm_motor in rad, shaft_linear_motor in m).
The network runs in pure Python (ik_utils/ann_model.py), so no extra packages are needed in Webots.

Controller arguments (Robot node `controllerArgs`):
  --arm ned|scara    which robot this controller is attached to (default: ned)
  --model NAME       models/ik_<NAME>.json (default: large)
  --tour N           move the sphere itself through the first N test targets of this arm, holding each
                     for HOLD_S seconds (for the video), then switch to free mode. In free mode (or
                     without --tour) drag the sphere with the mouse (select it, then shift + drag) and
                     the arm follows.

AI-assisted and has been reviewed
"""

import argparse
import math
import os
import sys

from controller import Supervisor

# Make the project folder importable (path relative to this file, nothing hard-coded)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from kinematics import fk_ned, fk_scara                    # noqa: E402
from ik_utils.normalisation import denormalise              # noqa: E402
from ik_utils import ann_model                              # noqa: E402

ROBOTS = {
    "ned": {"motors": fk_ned.MOTOR_NAMES, "limits": fk_ned.JOINT_LIMITS, "fk": fk_ned.fk_ned,
            "fixed": {"joint_4": 0.0, "joint_5": 0.0, "joint_6": 0.0}},
    "scara": {"motors": fk_scara.MOTOR_NAMES, "limits": fk_scara.JOINT_LIMITS, "fk": fk_scara.fk_scara,
              "fixed": {"shaft_rotation_motor": 0.0}},
}
COMMAND_PERIOD = 0.05   # s between network predictions
PRINT_PERIOD = 0.5      # s between console reports
HOLD_S = 4.0            # s per target in --tour mode
SPEED_FRACTION = 0.3    # fraction of each motor's max velocity


def xyz_in_arm_frame(node, arm_node):
    """Translation part (elements 3, 7, 11) of the node's 4x4 pose relative to the arm."""
    pose = node.getPose(arm_node)
    return [pose[3], pose[7], pose[11]]


def arm_to_world(arm_node, xyz):
    """Point in the arm's frame -> world frame (used to place the sphere in --tour mode)."""
    m = arm_node.getPose()       # 4x4 pose of the arm in the world, row by row
    return [m[4 * r] * xyz[0] + m[4 * r + 1] * xyz[1] + m[4 * r + 2] * xyz[2] + m[4 * r + 3] for r in range(3)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ROBOTS, default="ned")
    parser.add_argument("--model", default="large")
    parser.add_argument("--tour", type=int, default=0)
    args = parser.parse_args()
    robot_cfg = ROBOTS[args.arm]
    model = ann_model.load_model(os.path.join(ann_model.MODEL_DIR, f"ik_{args.model}.json"))
    tour = ann_model.load_dataset(args.arm, "test")[0][:args.tour]

    robot = Supervisor()
    timestep = int(robot.getBasicTimeStep())
    arm_node, target_node, tcp_node = (robot.getFromDef(d) for d in ("ARM", "TARGET", "TCP"))
    if arm_node is None or target_node is None:
        raise RuntimeError("The world needs DEF ARM (the robot) and DEF TARGET (the sphere)")

    motors = [robot.getDevice(name) for name in robot_cfg["motors"]]
    for motor in motors:
        motor.setVelocity(SPEED_FRACTION * motor.getMaxVelocity())
    for name, value in robot_cfg["fixed"].items():
        robot.getDevice(name).setPosition(value)

    print(f"ANN IK demo: arm={args.arm}, model=models/ik_{args.model}.json "
          f"({model['info']['config']})" + (f", touring {len(tour)} test targets" if tour else ""))
    last_command, last_print, tour_index = -math.inf, -math.inf, -1
    touring = bool(tour)
    while robot.step(timestep) != -1:
        now = robot.getTime()
        if touring and int(now // HOLD_S) != tour_index:       # next test target
            tour_index = int(now // HOLD_S)
            if tour_index >= len(tour):
                # Tour done: stop moving the sphere and carry on in free mode
                touring = False
                print("\nTour finished. Free mode: drag the sphere (select it, then shift + drag) "
                      "and the arm follows.")
            else:
                target_node.getField("translation").setSFVec3f(arm_to_world(arm_node, tour[tour_index]))

        target = xyz_in_arm_frame(target_node, arm_node)
        if now - last_command >= COMMAND_PERIOD:
            q = denormalise(ann_model.predict(model, args.arm, target), robot_cfg["limits"])
            for motor, value in zip(motors, q):
                motor.setPosition(value)
            last_command = now

        if now - last_print >= PRINT_PERIOD:
            expected = robot_cfg["fk"](*q)
            print(f"\ntarget   x={target[0]: .4f} y={target[1]: .4f} z={target[2]: .4f} m"
                  + (f"   (test sample {tour_index})" if touring else ""))
            print("joints   " + "  ".join(f"{n}={v: .4f}" for n, v in zip(robot_cfg["motors"], q)))
            print(f"FK of predicted joints: error to target {1000 * math.dist(expected, target):.1f} mm")
            if tcp_node is not None:
                print(f"measured TCP error {1000 * math.dist(xyz_in_arm_frame(tcp_node, arm_node), target):.1f} mm"
                      " (large while the arm is still moving)")
            last_print = now


if __name__ == "__main__":
    main()

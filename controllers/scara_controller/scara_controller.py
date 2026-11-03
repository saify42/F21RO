"""
SCARA controller for Task 1.A (world: worlds/scara.wbt).
 
Moves the arm to each set of joint values, waits until it settles and records the TCP
position from the supervisor. The actual work is done in webots_utils/arm_runner.py, which is
shared with the Ned controller. This file just gives the SCARA's details: base_arm_motor and
arm_motor (radians) and shaft_linear_motor (metres, 0 = up, -0.2 = down) are the active
joints, and shaft_rotation_motor is held at 0 because we ignore it.
 
The joint values come from controllerArgs (see arm_runner.py). If there are none it reads
data/fk_check/scara_joints.csv, and if that file doesn't exist it runs DEMO_CONFIGS below
(all elbow-up with arm_motor >= 0, and the shaft kept above the floor). The robot needs
supervisor TRUE and DEF TCP in its handSlot.
 
  AI- assisted and has been reviewed
"""

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from kinematics.fk_scara import MOTOR_NAMES, JOINT_LIMITS  
from webots_utils.arm_runner import run_arm_controller     

FIXED_MOTORS = {"shaft_rotation_motor": 0.0}

DEMO_CONFIGS = [
    [0.0, 0.0, 0.0],
    [0.5, 0.3, -0.05],
    [-0.6, 0.8, -0.10],
    [0.7, 0.1, -0.15],
    [0.0, 0.83, 0.0],
]

if __name__ == "__main__":
    run_arm_controller("scara", MOTOR_NAMES, JOINT_LIMITS, FIXED_MOTORS, DEMO_CONFIGS)

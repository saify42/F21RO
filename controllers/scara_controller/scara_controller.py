"""
SCARA controller (Task 1.A)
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

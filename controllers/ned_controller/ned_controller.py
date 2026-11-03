"""
Ned controller (Task 1.A). 
"""

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from kinematics.fk_ned import MOTOR_NAMES, JOINT_LIMITS 
from webots_utils.arm_runner import run_arm_controller   

FIXED_MOTORS = {"joint_4": 0.0, "joint_5": 0.0, "joint_6": 0.0}

DEMO_CONFIGS = [
    [0.0, 0.0, 0.0],
    [0.5, 0.3, 0.8],
    [-1.2, -0.4, 1.0],
    [1.2, 0.4, 0.2],
    [0.0, -0.8, 0.8],
]

if __name__ == "__main__":
    run_arm_controller("ned", MOTOR_NAMES, JOINT_LIMITS, FIXED_MOTORS, DEMO_CONFIGS)

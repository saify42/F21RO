"""
Ned controller for Task 1.A (world: worlds/articulated.wbt).
 
Moves the arm to each set of joint values, waits until it settles and records the TCP
position from the supervisor. The actual work is done in webots_utils/arm_runner.py, which is
shared with the SCARA controller. This file just gives the Ned's details: joint_1, joint_2
and joint_3 are the active joints (radians) and the wrist joints 4 to 6 are held at 0.
On the Ned, joint_1 = 0 points along +y.
 
The joint values come from controllerArgs (see arm_runner.py). If there are none it reads
data/fk_check/ned_joints.csv, and if that file doesn't exist it runs DEMO_CONFIGS below
(all elbow-up, joint_3 >= 0). The robot needs supervisor TRUE and DEF TCP in its tcpSlot.
 
  AI- assisted and has been reviewed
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

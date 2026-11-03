"""
Task 1.B

Input: the 3 active joints, 
    q1 = base_arm_motor      base rotation        [rad]  -0.73 .. +0.73
    q2 = arm_motor           second arm rotation  [rad]  -0.83 .. +0.83
    q4 = shaft_linear_motor  shaft displacement   [m]    -0.200 .. 0.0

Output: (x, y, z) of the TCP in metres. 

Formula from the spec:   p = a + Rz(q1) (b + Rz(q2) c)
with a = (0.060, 0, 0.220), b = (0.310, 0.005, -0.004) and c = (0.2545, -0.005, q4 - 0.034).

AI- assisted and has been reviewed
"""

import math

MOTOR_NAMES = ("base_arm_motor", "arm_motor", "shaft_linear_motor")
JOINT_LIMITS = ((-0.73, 0.73), (-0.83, 0.83), (-0.200, 0.0))  # rad, rad, m


BASE_TO_J1 = (0.060, 0.000, 0.220)     
J1_TO_J2 = (0.310, 0.005, -0.004)      # joint 1 axis -> joint 2 axis (turns with q1)
J2_TO_TCP = (0.2545, -0.005, -0.034)   # joint 2 axis -> TCP, shaft fully up (turns with q1 + q2)


def fk_scara(q1, q2, q4):
    """Return the TCP position (x, y, z) for base_arm_motor = q1, arm_motor = q2
    and shaft_linear_motor = q4."""
    
    c1, s1 = math.cos(q1), math.sin(q1)
    c12, s12 = math.cos(q1 + q2), math.sin(q1 + q2)

    x = (BASE_TO_J1[0]
         + J1_TO_J2[0] * c1 - J1_TO_J2[1] * s1
         + J2_TO_TCP[0] * c12 - J2_TO_TCP[1] * s12)
    y = (BASE_TO_J1[1]
         + J1_TO_J2[0] * s1 + J1_TO_J2[1] * c1
         + J2_TO_TCP[0] * s12 + J2_TO_TCP[1] * c12)

    z = BASE_TO_J1[2] + J1_TO_J2[2] + J2_TO_TCP[2] + q4
    return x, y, z


if __name__ == "__main__":
    for q in [(0.0, 0.0, 0.0), (0.0, 0.0, -0.2), (0.73, 0.0, -0.1), (-0.5, 0.83, -0.05)]:
        x, y, z = fk_scara(*q)
        print(f"q = {q} -> TCP = ({x:.4f}, {y:.4f}, {z:.4f}) m")

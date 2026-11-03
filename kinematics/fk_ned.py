"""
Task 1.B - Forward kinematics (FK) of the Ned 

Input: the 3 active joints, in coursework order [rad]
    q1 = joint_1  waist/base yaw   -2.8 .. +2.8   (q1 = 0 faces +y, not +x)
    q2 = joint_2  shoulder pitch   -0.8 .. +0.8   (+ tips the upper arm forward)
    q3 = joint_3  elbow pitch      -1.5 .. +1.3   (+ bends the forearm down = elbow-up side)
    The wrist joints (joint_4..6) are fixed at 0. They sit after the TCP, so they
    cannot move it and are not inputs.

Output: (x, y, z) of the TCP in metres. The TCP is TeachingNed's tcpSlot: the end
of the link from the elbow to the first wrist motor. Coordinates are in the Ned's
own frame, which is the frame the supervisor reports with tcp.getPose(arm).

AI- assisted and has been reviewed
"""

import math

# Webots motor names of the active joints, in the order of the network outputs q1, q2, q3
MOTOR_NAMES = ("joint_1", "joint_2", "joint_3")
JOINT_LIMITS = ((-2.8, 2.8), (-0.8, 0.8), (-1.5, 1.3))  # rad


H = 0.1065 + 0.0650    # shoulder (joint_2) axis height: base -> joint 1 -> joint 2 = 0.1715
A, B = 0.2210, 0.0120  # shoulder -> elbow:  0.221 up, 0.012 forward  (at the zero pose)
U, V = 0.03185, 0.23   # elbow -> TCP:     0.03185 up, 0.230 forward (at the zero pose)


ARM_PLANE_TILT = math.pi / 2 - 1.57  # rad


def fk_ned(q1, q2, q3, tilt=ARM_PLANE_TILT):
    """Return the TCP position (x, y, z) [m] for joint_1..3 = q1, q2, q3 [rad]."""
    
    q23 = q2 + q3
    r = (B * math.cos(q2) + A * math.sin(q2)          # upper arm (B, A) turned by q2
         + V * math.cos(q23) + U * math.sin(q23))     # forearm (V, U) turned by q2 + q3
    h = (A * math.cos(q2) - B * math.sin(q2)
         + U * math.cos(q23) - V * math.sin(q23))

    side = h * math.sin(tilt)
    up = h * math.cos(tilt)

    c1, s1 = math.cos(q1), math.sin(q1)
    x = side * c1 - r * s1
    y = side * s1 + r * c1
    z = H + up
    return x, y, z


if __name__ == "__main__":
    for q in [(0.0, 0.0, 0.0), (math.pi / 2, 0.0, 0.0), (0.5, 0.3, 0.8), (-1.2, -0.4, 1.0)]:
        x, y, z = fk_ned(*q)
        print(f"q = {q} -> TCP = ({x:.4f}, {y:.4f}, {z:.4f}) m")

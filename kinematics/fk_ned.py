"""
Task 1.B: forward kinematics for the Ned.
 
fk_ned(q1, q2, q3) takes joint_1, joint_2 and joint_3 in radians and returns the TCP
position (x, y, z) in metres, in the robot's own frame (the same frame the supervisor uses).
The wrist joints are fixed at 0 and come after the TCP, so they are not inputs.
 
joint_2 and joint_3 both pitch about horizontal axes, so the arm moves in a vertical plane.
First we work out the reach r and height h of the TCP in that plane, using the offsets from
the spec: (A, B) is shoulder to elbow and (U, V) is elbow to TCP. The forearm angle is q2 + q3
because the forearm is attached to the upper arm.
 
    r = B cos(q2) + A sin(q2) + V cos(q2+q3) + U sin(q2+q3)
    h = A cos(q2) - B sin(q2) + U cos(q2+q3) - V sin(q2+q3)
 
Then joint_1 rotates the plane around z. On the Ned q1 = 0 points along +y instead of +x,
so (ignoring the tilt below):
 
    x = -r sin(q1)     y = r cos(q1)     z = H + h      (H = 0.1715 m)
 
The PROTO rotates the arm frame by 1.57 rad instead of exactly pi/2, so the arm plane leans
sideways by about 0.0008 rad. We added this as `tilt`; it moves the TCP by up to ~0.36 mm.
tilt=0 gives the plain model from the coursework offsets, and evaluate_fk.py compares both.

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

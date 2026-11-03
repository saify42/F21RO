"""
Normalising joint values to [-1, 1] and back again (used in Tasks 2, 3 and 4).
 
The network gives the same three outputs for both arms, but the real joints have different
units (radians, and metres for the SCARA shaft) and different ranges. So all joints are
scaled to [-1, 1] with the formulas from the brief:
 
    q_norm = 2 (q - q_min) / (q_max - q_min) - 1
    q      = q_min + (q_norm + 1) / 2 * (q_max - q_min)
 
q_min and q_max are always the robot's joint limits from kinematics/fk_*.py, not the range we
sample in make_dataset.py. So a joint we only sample partly (e.g. Ned q3 >= 0) only fills part
of [-1, 1], but de-normalising with the same limits still gives the right value back.
"""


def normalise(q, limits):
    return [2.0 * (value - low) / (high - low) - 1.0 for value, (low, high) in zip(q, limits)]


def denormalise(q_norm, limits):
    return [low + (value + 1.0) / 2.0 * (high - low) for value, (low, high) in zip(q_norm, limits)]

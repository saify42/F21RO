"""
Joint normalisation / de-normalisation
"""


def normalise(q, limits):
    return [2.0 * (value - low) / (high - low) - 1.0 for value, (low, high) in zip(q, limits)]


def denormalise(q_norm, limits):
    return [low + (value + 1.0) / 2.0 * (high - low) for value, (low, high) in zip(q_norm, limits)]

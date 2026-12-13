import numpy as np

def manhattan_distance(x: list, y: list) -> float:
    """
    Returns the Manhattan distance as a Python float.
    """
    x = np.asarray(x)
    y = np.asarray(y)

    differnce = np.abs(x - y)

    return differnce.sum()
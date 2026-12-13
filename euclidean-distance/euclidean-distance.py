import numpy as np

def euclidean_distance(x: list, y: list) -> float:
    """
    Returns the Euclidean distance as a Python float.
    """
    x = np.asarray(x)
    y = np.asarray(y)

    difference = (x - y) ** 2
 
    return np.sqrt(difference.sum())
import numpy as np

def rotate_around_z(points: list, theta: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as points.
    """
    points = np.array(points, dtype = np.float64)

    c,s = np.cos(theta), np.sin(theta)

    x = points[...,0].copy()
    y = points[..., 1]
    points[..., 0] = x * c - y * s
    points[..., 1] = x * s + y * c

    return points

    
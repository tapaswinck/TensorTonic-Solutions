import math
import numpy as np

def vector_norm_3d(v: list) -> float | np.ndarray:
    """
    Returns a float or a NumPy array.
    """
    # fast path: a single 3-vector, skip NumPy entirely
    if len(v) == 3 and not hasattr(v[0], "__len__"):
        return math.hypot(v[0], v[1], v[2])

    # batch of vectors, shape (N, 3)
    v = np.asarray(v, dtype=float)
    return np.sqrt(np.einsum("ij,ij->i", v, v))
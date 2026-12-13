import numpy as np

def matrix_trace(A: list) -> float:
    """
    Returns the trace as a float.
    """
    A = np.asarray(A)

    N = np.arange(len(A))

    return float(A[N, N].sum())
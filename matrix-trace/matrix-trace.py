import numpy as np

def matrix_trace(A: list) -> float:
    """
    Returns the trace as a float.
    """
    A = np.asarray(A)

    N = len(A)

    trace_elements = []
    for i in range(0, N ):
        trace = A[i][i]
        trace_elements.append(trace)

    trace_elements = np.asarray(trace_elements)

    return float(trace_elements.sum())
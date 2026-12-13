import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as matrix.
    """
    matrix = np.asarray(matrix, dtype = np.float64)


    def l1(x: np.ndarray, axis: int | None = None):

        return np.sum(np.abs(x), axis = axis, keepdims = True)

    def l2(x: np.ndarray, axis: int | None = None):
        
        return np.sqrt(np.sum(x**2, axis=axis, keepdims=True))
    def max_norm(x: np.ndarray, axis: int | None = None):

        return np.max(np.abs(x), axis = axis, keepdims = True)

    norms = {
        "l1": l1,
        "l2": l2,
        "max": max_norm,
    }

    stored_norm = norms[norm_type](matrix, axis)

    stored_norm = np.where(stored_norm == 0, 1, stored_norm)
    
    return matrix / stored_norm
    
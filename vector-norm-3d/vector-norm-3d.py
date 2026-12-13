import numpy as np

def vector_norm_3d(v: list) -> float | np.ndarray:
    """
    Returns a float or a NumPy array.
    """
    v = np.asarray(v)

    if v.shape != (3,):
        array_sum = np.sum(v ** 2, axis = 1)
        
        return np.sqrt(array_sum)
        
    squared_sum_list = []
    for i in range(len(v)):
        squared_sum = v[i] ** 2
        squared_sum_list.append(squared_sum)
        
    sum_all = np.asarray(squared_sum_list)

    norm = np.sqrt(sum_all.sum())
    

    return norm
import numpy as np
import math
def t_test_one_sample(x: list, mu0: float) -> float:
    """
    Returns the t-statistic as a float.
    """
    x = np.asarray(x)
    n = x.shape[0]
    
    x_bar = np.mean(x, axis = 0)

    denom = n - 1

    if np.all(x == x[0]):
        if x_bar == mu0:
            return 0.0
        return np.copysign(math.inf, x_bar - mu0)

    s = np.sqrt(np.sum((x - x_bar) ** 2) / denom)

    
    
    t = (x_bar - mu0) / (s / np.sqrt(n))

    return float(t)

    
    
    
    
import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    x = np.asarray(x)
    n = len(x)

    sample_mean = x.mean()
    s_2  = (1 / (n - 1)) * np.sum((x - sample_mean) ** 2)

    s = np.sqrt(s_2)

    return {
        "variance" : s_2,
        "standard_deviation": s
    }
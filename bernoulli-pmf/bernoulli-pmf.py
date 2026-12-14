import numpy as np

def bernoulli_pmf_and_moments(x: list, p: float) -> dict:
    """
    Returns a dictionary with pmf, mean, and variance.
    """
    x = np.asarray(x)
    P = []

    for i in x:
        if i == 1:
            P.append(p)
        else:
            P.append(1 - p)


    mu = p
    var = p * (1 - p)

    return {
        "pmf": np.asarray(P),
        "mean": mu,
        "variance": var,
    }
    

    
    
import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    X = np.asarray(X, dtype = np.float64)

    N = X.shape[0]

    mu = X.mean(axis = 0)

    X_s = X - mu

    #Co-variance
    Sigma = (X_s.T @ X_s ) / (N - 1)

    #Standard deviation
    sigma = np.sqrt(np.diag(Sigma))

    
    denom = np.outer(sigma, sigma)

    constant = np.all(X == X[0], axis = 0)

    with np.errstate(divide ="ignore", invalid = "ignore"):
        corr = Sigma / denom

    mask = constant[:, None] | constant[None, :]
    corr[mask] = np.nan
    
    return corr
    
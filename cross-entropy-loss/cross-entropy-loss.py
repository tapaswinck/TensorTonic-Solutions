import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    N = len(y_true)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    rows = np.arange(N)

    loss = -np.mean(np.log(y_pred[rows, y_true]))

    return float(loss)

            
import numpy as np

def mean_squared_error(y_pred: list, y_true: list) -> float:
    """
    Returns the error as a float.
    """
    N = len(y_pred)

    sum_of_errors_squared = []
    
    for i in range(len(y_pred)):
        error = y_pred[i] - y_true[i]
        sum_of_errors_squared.append(error **2)

    return sum(sum_of_errors_squared) / N
import numpy as np

def finite_difference_derivative(coefficients: list, x: float, h: float) -> tuple[float, float, float]:
    """
    Returns the value at x, the value at x plus h, and the estimated slope.
    """
    n = len(coefficients)
    
    coefficients = np.asarray(coefficients, dtype = np.float64)
    
    function_x = np.sum(coefficients * x ** np.arange(n))

    function_x_h = np.sum(coefficients * (x+h) ** np.arange(n))


    estimated_slope = (function_x_h - function_x) / h

    return (function_x, function_x_h , estimated_slope)
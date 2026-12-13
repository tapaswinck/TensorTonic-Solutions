import numpy as np

def gradient_check_product_chain(
    a: float,
    b: float,
    c: float,
    f: float,
    h: float,
) -> tuple[float, list, list, float]:
    """
    Returns loss, analytic gradients, numerical gradients, and maximum error.
    """
    def loss(a,b,c,f):
        loss = (a*b +c) * f
        return loss
    #Analytic gradients
    dL_de = f
    analytic_gradients = [
        dL_de * b,
        dL_de * a,
        dL_de * 1.0,
        a*b + c
    ]

    numerical = [
        (loss(a+h, b,c,f)  - loss(a,b,c,f))/ h,
        (loss(a, b + h, c, f) - loss(a,b,c,f)) / h,
        (loss(a,b,c+h, f) - loss(a,b,c,f)) / h,
        (loss(a,b,c,f + h) - loss(a,b,c,f)) / h,
    ]

    max_difference = max(abs(x-y) for x, y in zip(analytic_gradients, numerical))

    return (loss(a,b,c,f), analytic_gradients, numerical, max_difference)
    

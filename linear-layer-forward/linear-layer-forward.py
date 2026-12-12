def linear_layer_forward(X: list, W: list, b: list) -> list:
    """
    Returns the affine transformation for every input row.
    """

    d_in = len(W)
    out = []

    for row in X:
        y_row = []
        for j, w_row in enumerate(zip(*W)):

            s = sum(xi * wj for xi, wj in zip(row, w_row))
            s += b[j]
            y_row.append(s)
        out.append(y_row)

    return out
            
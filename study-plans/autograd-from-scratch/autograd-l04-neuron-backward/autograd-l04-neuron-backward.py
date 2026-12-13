import torch

def neuron_backward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, upstream_gradient: torch.Tensor) -> tuple:
    """
    Returns a tuple of tensors: output, input gradients, weight gradients, bias gradient.
    """
    n = len(inputs)

    a = torch.dot(weights, inputs) + bias

    y = torch.tanh(a)

    delta = upstream_gradient * ( 1 - y **2)

    dL_dxi = delta * weights 

    dL_dwi = delta * inputs

    dL_db = delta

    return (y, dL_dxi, dL_dwi, dL_db)
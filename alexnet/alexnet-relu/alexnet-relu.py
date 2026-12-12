import torch

def relu(x: torch.Tensor) -> torch.Tensor:
    """
    Returns the elementwise ReLU of x as a tensor with the shape and dtype of x.
    """
    zero_tensor = torch.zeros_like(x)

    return torch.maximum(zero_tensor, x)

    
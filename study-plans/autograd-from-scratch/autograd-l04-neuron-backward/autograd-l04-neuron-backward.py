import torch

def neuron_backward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, upstream_gradient: torch.Tensor) -> tuple:
    """
    Returns a tuple of tensors: output, input gradients, weight gradients, bias gradient.
    """
    output = torch.tanh(torch.sum(inputs * weights) + bias)
    localGrad = upstream_gradient * (1 - output.square())
    inputGrad = localGrad * weights
    weightGrad = localGrad * inputs
    biasGrad = localGrad
    return (output, inputGrad, weightGrad, biasGrad)

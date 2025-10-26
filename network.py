import torch
import torch.nn as nn

def create_flow_matching_mlp(n: int, hidden_dims: list = None) -> nn.Module:
    """
    Creates a simple MLP for flow matching in PyTorch.

    The model takes a state 'x' (n-dim) and time 't' (1-dim) as input
    and outputs a velocity vector 'v' (n-dim).
    
    Args:
        n: The dimension of the data (input and output vector dimension).
        hidden_dims: A list of integers specifying the size of the hidden layers.
                     Defaults to [64, 64, 64].
    
    Returns:
        A torch.nn.Module that implements the velocity field model.
    """
    if hidden_dims is None:
        hidden_dims = [64, 64, 64]

    # Input dimension is n (for x) + 1 (for t)
    input_dim = n + 1
    
    # Output dimension is n (for the velocity vector v)
    output_dim = n

    layers: list[torch.nn.Module] = []
    current_dim = input_dim

    for h_dim in hidden_dims:
        layers.append(nn.Linear(current_dim, h_dim))
        layers.append(nn.ReLU()) # ReLU is a standard and effective choice
        current_dim = h_dim

    # Output layer
    layers.append(nn.Linear(current_dim, output_dim))

    return nn.Sequential(*layers)
import torch


def generate_gmm_data(
    n_samples: int,
    n_dims: int,
    n_components: int,
    seed: int = 42,
    means: torch.Tensor | None = None,
    std_devs: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Generates synthetic data from a Mixture of Gaussians in N dimensions using PyTorch.

    Each component has a random mean and a diagonal covariance matrix.

    Args:
        n_samples: Total number of samples to generate.
        n_dims: The dimensionality of the data (N).
        n_components: The number of Gaussian components in the mixture.
        seed: Random seed for reproducibility.

    Returns:
        A torch.Tensor of shape (n_samples, n_dims) containing the generated data.
    """
    torch.manual_seed(seed)

    if means is None:
        means = torch.randn(n_components, n_dims) * 5.0

    assert means.shape[0] == n_components, f"Means shape: {means.shape}, n_components: {n_components}"
    assert means.shape[1] == n_dims, f"Means shape: {means.shape}, n_dims: {n_dims}"

    if std_devs is None:
        std_devs = torch.rand(n_components, n_dims) * 1.5 + 0.5

    assert std_devs.shape[0] == n_components, f"Std devs shape: {std_devs.shape}, n_components: {n_components}"
    assert std_devs.shape[1] == n_dims, f"Std devs shape: {std_devs.shape}, n_dims: {n_dims}"

    if weights is None:
        weights = torch.rand(n_components)

    assert weights.shape[0] == n_components, f"Weights shape: {weights.shape}, n_components: {n_components}"
    weights_normalized = weights / torch.sum(weights)

    component_indices = torch.multinomial(
        weights_normalized, n_samples, replacement=True
    )

    data = torch.empty(n_samples, n_dims)

    for i in range(n_components):
        mask = component_indices == i
        n_i = int(mask.sum().item())

        if n_i > 0:
            noise = torch.randn(n_i, n_dims)

            mean_i = means[i]
            std_i = std_devs[i]

            component_data = mean_i + noise * std_i

            data[mask] = component_data

    return data

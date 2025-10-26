import matplotlib.pyplot as plt
import seaborn as sns
import torch

# --- Low-Level Visualization Functions ---

def visualize_points_1d(data: torch.Tensor):
    """
    Plots a 1D density/KDE and histogram using seaborn.
    
    Args:
        data: A torch.Tensor of datapoints.
    """
    # Convert the tensor to a numpy array for plotting
    np_data = data.detach().cpu().numpy()
    
    # Handle 2D tensor of shape (N, 1) by squeezing
    if np_data.ndim == 2 and np_data.shape[1] == 1:
        np_data = np_data.squeeze(axis=1)

    plt.figure(figsize=(10, 6))
    
    # Use histplot with KDE overlay for a clear visualization of density
    sns.histplot(
        np_data, 
        kde=True, 
        bins=50, 
        stat="density", # Normalize such that bar area sums to 1
        color="#1f77b4", 
        alpha=0.6,
        line_kws={'linewidth': 3, 'color': 'red'}
    )
    
    plt.title("1D Data Distribution (Histogram and KDE)", fontsize=16)
    plt.xlabel("Data Value (Dimension 0)", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()

def visualize_points_2d(data: torch.Tensor):
    """
    Plots a 2D density heatmap (KDE) using seaborn.
    
    Args:
        data: A torch.Tensor of datapoints (N_samples, 2).
    """
    # Convert the tensor to a numpy array for plotting
    np_data = data.detach().cpu().numpy()
    
    plt.figure(figsize=(8, 8))
    
    # Use kdeplot for a smooth, filled density heatmap
    sns.kdeplot(
        x=np_data[:, 0], 
        y=np_data[:, 1], 
        fill=True, 
        cmap="viridis", # A good color map for density heatmaps
        levels=10, 
        thresh=0.05
    )
    
    # Add scatter plot overlay for raw point visualization (optional, but helpful)
    plt.scatter(np_data[:, 0], np_data[:, 1], s=1, alpha=0.1, color='gray')
    
    plt.title("2D Data Distribution (Density Heatmap)", fontsize=16)
    plt.xlabel("Dimension 0", fontsize=12)
    plt.ylabel("Dimension 1", fontsize=12)
    plt.gca().set_aspect('equal', adjustable='box') # Keep aspect ratio square
    plt.show()


# --- Main Entry Function ---

def visualize_points(data: torch.Tensor):
    """
    Visualizes torch tensor data, asserting that it is 1D or 2D.

    Args:
        data: The torch.Tensor containing the data points.
    
    Raises:
        ValueError: If the data dimension is not 1 or 2.
    """
    if not isinstance(data, torch.Tensor):
        raise TypeError("Input data must be a torch.Tensor.")
        
    # Check for correct dimensionality based on tensor shape
    # We use data.shape[1] if ndim=2, otherwise it's 1 (for 1D tensors)
    n_dims = data.shape[1] if data.ndim == 2 else 1
    
    data = data.cpu()

    if n_dims == 1:
        # Pass the raw tensor to the plotting function
        visualize_points_1d(data)
        
    elif n_dims == 2:
        # Pass the raw tensor to the plotting function
        visualize_points_2d(data)
        
    else:
        # Raise error for incorrect dimension
        raise ValueError(
            f"Data must be 1D or 2D. Got {n_dims} dimensions "
            f"(tensor shape: {data.shape})."
        )
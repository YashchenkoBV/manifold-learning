"""
Evaluation for hyperbolic embeddings.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple
from sklearn.metrics import mean_squared_error


def cosh_distances_vectorized(points: np.ndarray) -> np.ndarray:
    """
    Computes the matrix of hyperbolic cosine distances between each pair of points.

    Parameters:
    -----------
    points : np.ndarray
        Matrix of points in hyperboloid model, where each row is a point
        with first component as time and remaining as spatial coordinates

    Returns:
    --------
    np.ndarray
        Matrix of hyperbolic cosine distances
    """
    time_components = points[:, 0]
    spatial_components = points[:, 1:]

    spatial_dot_products = np.dot(spatial_components, spatial_components.T)

    time_outer_products = np.outer(time_components, time_components)

    cosh_distances = time_outer_products - spatial_dot_products

    cosh_distances = np.maximum(cosh_distances, 1.0)  # Bound values by force

    np.fill_diagonal(cosh_distances, 1.0)  # Set distance to itself to 1 by force

    return cosh_distances


def calculate_rmse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """
    Calculate the Root Mean Square Error between original and reconstructed matrices.

    Parameters:
    -----------
    original : np.ndarray
        The original matrix
    reconstructed : np.ndarray
        The reconstructed matrix

    Returns:
    --------
    float
        The RMSE between the two matrices
    """
    # Extract the upper triangular part of the matrices (excluding diagonal)
    n = original.shape[0]
    orig_flat = []
    recon_flat = []

    for i in range(n):
        for j in range(i + 1, n):  # Upper triangular only
            orig_flat.append(original[i, j])
            recon_flat.append(reconstructed[i, j])

    # Calculate RMSE
    rmse = np.sqrt(mean_squared_error(orig_flat, recon_flat))
    return rmse


def calculate_distance_rmse(original_cosh_distances: np.ndarray, reconstructed_cosh_distances: np.ndarray) -> float:
    """
    Calculate the Root Mean Square Error between original and reconstructed hyperbolic distances.

    Parameters:
    -----------
    original_cosh_distances : np.ndarray
        The original hyperbolic cosine distance matrix
    reconstructed_cosh_distances : np.ndarray
        The reconstructed hyperbolic cosine distance matrix from the embedding

    Returns:
    --------
    float
        The RMSE between hyperbolic distances (actual distances, not cosh values)
    """
    # Extract the upper triangular part of the matrices and convert to actual distances
    n = original_cosh_distances.shape[0]
    orig_distances = []
    recon_distances = []

    for i in range(n):
        for j in range(i + 1, n):  # Upper triangular only
            # Ensure values are at least 1.0 (valid for cosh)
            orig_cosh = np.maximum(original_cosh_distances[i, j], 1.0)
            recon_cosh = np.maximum(reconstructed_cosh_distances[i, j], 1.0)

            # Convert to hyperbolic distances
            orig_distances.append(np.arccosh(orig_cosh))
            recon_distances.append(np.arccosh(recon_cosh))

    # Calculate RMSE of hyperbolic distances
    rmse = np.sqrt(mean_squared_error(orig_distances, recon_distances))
    return rmse


def calculate_correlation(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """
    Calculate the correlation coefficient between original and reconstructed matrices.

    Parameters:
    -----------
    original : np.ndarray
        The original matrix
    reconstructed : np.ndarray
        The reconstructed matrix

    Returns:
    --------
    float
        The correlation coefficient
    """
    # Extract the upper triangular part of the matrices (excluding diagonal)
    n = original.shape[0]
    orig_flat = []
    recon_flat = []

    for i in range(n):
        for j in range(i + 1, n):  # Upper triangular only
            orig_flat.append(original[i, j])
            recon_flat.append(reconstructed[i, j])

    # Calculate correlation
    correlation = np.corrcoef(orig_flat, recon_flat)[0, 1]
    return correlation


def plot_distance_histograms(original_cosh_distances: np.ndarray,
                             custom_cosh_distances: np.ndarray,
                             sklearn_cosh_distances: np.ndarray,
                             figsize: Tuple[int, int] = (15, 10)) -> plt.Figure:
    """
    Create a figure with histograms comparing original and reconstructed distances.
    Shows both hyperbolic cosine values and actual hyperbolic distances.

    Parameters:
    -----------
    original_cosh_distances : np.ndarray
        The original hyperbolic cosine distance matrix
    custom_cosh_distances : np.ndarray
        The reconstructed hyperbolic cosine distance matrix from custom embedding
    sklearn_cosh_distances : np.ndarray
        The reconstructed hyperbolic cosine distance matrix from sklearn embedding
    figsize : Tuple[int, int]
        Figure size for the plots

    Returns:
    --------
    plt.Figure
        The matplotlib figure with histograms
    """
    # Extract the upper triangular part of the matrices
    n = original_cosh_distances.shape[0]
    orig_cosh_flat = []
    custom_cosh_flat = []
    sklearn_cosh_flat = []

    orig_dist_flat = []
    custom_dist_flat = []
    sklearn_dist_flat = []

    for i in range(n):
        for j in range(i + 1, n):
            # Store hyperbolic cosine values
            orig_cosh_flat.append(original_cosh_distances[i, j])
            custom_cosh_flat.append(custom_cosh_distances[i, j])
            sklearn_cosh_flat.append(sklearn_cosh_distances[i, j])

            # Calculate and store actual hyperbolic distances
            orig_dist_flat.append(np.arccosh(np.maximum(original_cosh_distances[i, j], 1.0)))
            custom_dist_flat.append(np.arccosh(np.maximum(custom_cosh_distances[i, j], 1.0)))
            sklearn_dist_flat.append(np.arccosh(np.maximum(sklearn_cosh_distances[i, j], 1.0)))

    # Calculate RMSEs
    cosh_custom_rmse = calculate_rmse(original_cosh_distances, custom_cosh_distances)
    cosh_sklearn_rmse = calculate_rmse(original_cosh_distances, sklearn_cosh_distances)

    dist_custom_rmse = calculate_distance_rmse(original_cosh_distances, custom_cosh_distances)
    dist_sklearn_rmse = calculate_distance_rmse(original_cosh_distances, sklearn_cosh_distances)

    # Create figure and subplots (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    bins = 30
    alpha = 0.7

    # Custom embedding - Hyperbolic cosine values
    axes[0, 0].hist(orig_cosh_flat, bins=bins, alpha=alpha, label='Original', color='blue')
    axes[0, 0].hist(custom_cosh_flat, bins=bins, alpha=alpha, label='Custom Embedding', color='red')

    axes[0, 0].set_title("Custom Embedding: Hyperbolic Cosine Values")
    axes[0, 0].set_xlabel('Hyperbolic Cosine (cosh)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].text(0.05, 0.95, f'RMSE: {cosh_custom_rmse:.4f}', transform=axes[0, 0].transAxes,
                    bbox=dict(facecolor='white', alpha=0.8))

    # Sklearn embedding - Hyperbolic cosine values
    axes[0, 1].hist(orig_cosh_flat, bins=bins, alpha=alpha, label='Original', color='blue')
    axes[0, 1].hist(sklearn_cosh_flat, bins=bins, alpha=alpha, label='Sklearn MDS', color='green')

    axes[0, 1].set_title("Sklearn MDS: Hyperbolic Cosine Values")
    axes[0, 1].set_xlabel('Hyperbolic Cosine (cosh)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].text(0.05, 0.95, f'RMSE: {cosh_sklearn_rmse:.4f}', transform=axes[0, 1].transAxes,
                    bbox=dict(facecolor='white', alpha=0.8))

    # Custom embedding - Hyperbolic distances
    axes[1, 0].hist(orig_dist_flat, bins=bins, alpha=alpha, label='Original', color='blue')
    axes[1, 0].hist(custom_dist_flat, bins=bins, alpha=alpha, label='Custom Embedding', color='red')

    axes[1, 0].set_title("Custom Embedding: Hyperbolic Distances")
    axes[1, 0].set_xlabel('Hyperbolic Distance')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].text(0.05, 0.95, f'RMSE: {dist_custom_rmse:.4f}', transform=axes[1, 0].transAxes,
                    bbox=dict(facecolor='white', alpha=0.8))

    # Sklearn embedding - Hyperbolic distances
    axes[1, 1].hist(orig_dist_flat, bins=bins, alpha=alpha, label='Original', color='blue')
    axes[1, 1].hist(sklearn_dist_flat, bins=bins, alpha=alpha, label='Sklearn MDS', color='green')

    axes[1, 1].set_title("Sklearn MDS: Hyperbolic Distances")
    axes[1, 1].set_xlabel('Hyperbolic Distance')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].text(0.05, 0.95, f'RMSE: {dist_sklearn_rmse:.4f}', transform=axes[1, 1].transAxes,
                    bbox=dict(facecolor='white', alpha=0.8))

    # Add a figure title
    fig.suptitle("Hyperbolic Embedding Evaluation: Cosh and Distance Values",
                 fontsize=16, y=0.98)

    # Print metrics to console
    print(f"Custom Embedding Cosh RMSE: {cosh_custom_rmse:.6f}")
    print(f"Sklearn MDS Cosh RMSE: {cosh_sklearn_rmse:.6f}")
    print(f"Custom Embedding Distance RMSE: {dist_custom_rmse:.6f}")
    print(f"Sklearn MDS Distance RMSE: {dist_sklearn_rmse:.6f}")

    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust for the suptitle

    return fig


def plot_distance_scatter(original_cosh_distances: np.ndarray,
                          custom_cosh_distances: np.ndarray,
                          sklearn_cosh_distances: np.ndarray,
                          figsize: Tuple[int, int] = (15, 10)) -> plt.Figure:
    """
    Create a figure with scatter plots comparing original and reconstructed distances.
    Shows both hyperbolic cosine values and actual hyperbolic distances.

    Parameters:
    -----------
    original_cosh_distances : np.ndarray
        The original hyperbolic cosine distance matrix
    custom_cosh_distances : np.ndarray
        The reconstructed hyperbolic cosine distance matrix from custom embedding
    sklearn_cosh_distances : np.ndarray
        The reconstructed hyperbolic cosine distance matrix from sklearn embedding
    figsize : Tuple[int, int]
        Figure size for the plots

    Returns:
    --------
    plt.Figure
        The matplotlib figure with scatter plots
    """
    # Extract the upper triangular part of the matrices
    n = original_cosh_distances.shape[0]
    orig_cosh_flat = []
    custom_cosh_flat = []
    sklearn_cosh_flat = []

    orig_dist_flat = []
    custom_dist_flat = []
    sklearn_dist_flat = []

    for i in range(n):
        for j in range(i + 1, n):
            # Store hyperbolic cosine values
            orig_cosh_flat.append(original_cosh_distances[i, j])
            custom_cosh_flat.append(custom_cosh_distances[i, j])
            sklearn_cosh_flat.append(sklearn_cosh_distances[i, j])

            # Calculate and store actual hyperbolic distances
            orig_dist_flat.append(np.arccosh(np.maximum(original_cosh_distances[i, j], 1.0)))
            custom_dist_flat.append(np.arccosh(np.maximum(custom_cosh_distances[i, j], 1.0)))
            sklearn_dist_flat.append(np.arccosh(np.maximum(sklearn_cosh_distances[i, j], 1.0)))

    # Calculate RMSEs
    cosh_custom_rmse = calculate_rmse(original_cosh_distances, custom_cosh_distances)
    cosh_sklearn_rmse = calculate_rmse(original_cosh_distances, sklearn_cosh_distances)

    dist_custom_rmse = calculate_distance_rmse(original_cosh_distances, custom_cosh_distances)
    dist_sklearn_rmse = calculate_distance_rmse(original_cosh_distances, sklearn_cosh_distances)

    # Create figure and subplots (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # Custom embedding - Hyperbolic cosine values
    axes[0, 0].scatter(orig_cosh_flat, custom_cosh_flat, alpha=0.6, s=15)
    min_val = min(min(orig_cosh_flat), min(custom_cosh_flat))
    max_val = max(max(orig_cosh_flat), max(custom_cosh_flat))
    axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--')

    axes[0, 0].set_title("Custom Embedding: Original vs Reconstructed Cosh")
    axes[0, 0].set_xlabel("Original Hyperbolic Cosine")
    axes[0, 0].set_ylabel("Reconstructed Hyperbolic Cosine")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].text(0.05, 0.95, f'RMSE: {cosh_custom_rmse:.4f}', transform=axes[0, 0].transAxes,
                    bbox=dict(facecolor='white', alpha=0.8))

    # Sklearn embedding - Hyperbolic cosine values
    axes[0, 1].scatter(orig_cosh_flat, sklearn_cosh_flat, alpha=0.6, s=15)
    min_val = min(min(orig_cosh_flat), min(sklearn_cosh_flat))
    max_val = max(max(orig_cosh_flat), max(sklearn_cosh_flat))
    axes[0, 1].plot([min_val, max_val], [min_val, max_val], 'r--')

    axes[0, 1].set_title("Sklearn MDS: Original vs Reconstructed Cosh")
    axes[0, 1].set_xlabel("Original Hyperbolic Cosine")
    axes[0, 1].set_ylabel("Reconstructed Hyperbolic Cosine")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].text(0.05, 0.95, f'RMSE: {cosh_sklearn_rmse:.4f}', transform=axes[0, 1].transAxes,
                    bbox=dict(facecolor='white', alpha=0.8))

    # Custom embedding - Hyperbolic distances
    axes[1, 0].scatter(orig_dist_flat, custom_dist_flat, alpha=0.6, s=15)
    min_val = min(min(orig_dist_flat), min(custom_dist_flat))
    max_val = max(max(orig_dist_flat), max(custom_dist_flat))
    axes[1, 0].plot([min_val, max_val], [min_val, max_val], 'r--')

    axes[1, 0].set_title("Custom Embedding: Original vs Reconstructed Distances")
    axes[1, 0].set_xlabel("Original Hyperbolic Distance")
    axes[1, 0].set_ylabel("Reconstructed Hyperbolic Distance")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].text(0.05, 0.95, f'RMSE: {dist_custom_rmse:.4f}', transform=axes[1, 0].transAxes,
                    bbox=dict(facecolor='white', alpha=0.8))

    # Sklearn embedding - Hyperbolic distances
    axes[1, 1].scatter(orig_dist_flat, sklearn_dist_flat, alpha=0.6, s=15)
    min_val = min(min(orig_dist_flat), min(sklearn_dist_flat))
    max_val = max(max(orig_dist_flat), max(sklearn_dist_flat))
    axes[1, 1].plot([min_val, max_val], [min_val, max_val], 'r--')

    axes[1, 1].set_title("Sklearn MDS: Original vs Reconstructed Distances")
    axes[1, 1].set_xlabel("Original Hyperbolic Distance")
    axes[1, 1].set_ylabel("Reconstructed Hyperbolic Distance")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].text(0.05, 0.95, f'RMSE: {dist_sklearn_rmse:.4f}', transform=axes[1, 1].transAxes,
                    bbox=dict(facecolor='white', alpha=0.8))

    # Add a figure title
    fig.suptitle("Hyperbolic Embedding Evaluation: Distance Preservation",
                 fontsize=16, y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust for the suptitle

    return fig


def visualize_hyperbolic_evaluation(original_points: np.ndarray,
                                    custom_embedding: np.ndarray,
                                    sklearn_embedding: np.ndarray,
                                    show_scatter: bool = True) -> None:
    """
    Visualize the comparison of embeddings with original distances.
    Takes coordinate matrices as input, not distance matrices.

    Parameters:
    -----------
    original_points : np.ndarray
        The original coordinate points in hyperboloid model
    custom_embedding : np.ndarray
        The coordinate embedding from custom algorithm
    sklearn_embedding : np.ndarray
        The coordinate embedding from sklearn MDS algorithm in Euclidean space
    show_scatter : bool
        Whether to also show scatter plots comparing distances
    """
    # Make sure inputs are properly shaped for distance calculations
    if original_points.shape[1] != custom_embedding.shape[1]:
        print(
            f"Warning: Dimension mismatch between original ({original_points.shape[1]}) and custom embedding ({custom_embedding.shape[1]})")

    # For sklearn_embedding, we need to convert it to hyperboloid coordinates
    # since MDS generally produces Euclidean embeddings
    if len(sklearn_embedding.shape) > 1 and sklearn_embedding.shape[1] == original_points.shape[1] - 1:
        # Assuming sklearn_embedding only has spatial coordinates, compute time coordinates
        spatial_norm_squared = np.sum(sklearn_embedding ** 2, axis=1)
        time_coord = np.sqrt(spatial_norm_squared + 1)

        # Combine to create hyperboloid points
        sklearn_hyperboloid = np.column_stack([time_coord, sklearn_embedding])
    else:
        # If dimensions don't match expectations, just use as is and warn
        print(
            f"Warning: Sklearn embedding shape ({sklearn_embedding.shape}) doesn't match expected format. Using as is.")
        sklearn_hyperboloid = sklearn_embedding

    # Calculate hyperbolic cosine distances
    original_cosh_distances = cosh_distances_vectorized(original_points)
    custom_cosh_distances = cosh_distances_vectorized(custom_embedding)
    sklearn_cosh_distances = cosh_distances_vectorized(sklearn_hyperboloid)

    # Create histogram visualization
    hist_fig = plot_distance_histograms(original_cosh_distances, custom_cosh_distances, sklearn_cosh_distances)

    # Create scatter visualization if requested
    if show_scatter:
        scatter_fig = plot_distance_scatter(original_cosh_distances, custom_cosh_distances, sklearn_cosh_distances)

    plt.show()
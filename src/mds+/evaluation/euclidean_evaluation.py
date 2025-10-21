"""
Evaluation for Euclidean embeddings.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple
from sklearn.metrics import mean_squared_error


def calculate_rmse(original_distances: np.ndarray, reconstructed_distances: np.ndarray) -> float:
    """
    Calculate the Root Mean Square Error between original and reconstructed distance matrices.

    Parameters:
    -----------
    original_distances : np.ndarray
        The original distance matrix
    reconstructed_distances : np.ndarray
        The reconstructed distance matrix from MDS embedding

    Returns:
    --------
    float
        The RMSE between the two distance matrices
    """
    # Extract the upper triangular part of the matrices (excluding diagonal)
    n = original_distances.shape[0]
    orig_flat = []
    recon_flat = []

    for i in range(n):
        for j in range(i + 1, n):  # Upper triangular only
            orig_flat.append(original_distances[i, j])
            recon_flat.append(reconstructed_distances[i, j])

    # Calculate RMSE
    rmse = np.sqrt(mean_squared_error(orig_flat, recon_flat))
    return rmse


def calculate_reconstruction_distances(embedding: np.ndarray) -> np.ndarray:
    """
    Calculate the distance matrix from a coordinate embedding.

    Parameters:
    -----------
    embedding : np.ndarray
        The coordinate embedding produced by MDS

    Returns:
    --------
    np.ndarray
        The reconstructed distance matrix
    """
    n = embedding.shape[0]
    dist_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            # Calculate Euclidean distance
            dist = np.sqrt(np.sum((embedding[i] - embedding[j]) ** 2))
            dist_matrix[i, j] = dist
            dist_matrix[j, i] = dist  # Distance matrix is symmetric

    return dist_matrix


def plot_distance_histograms(original_distances: np.ndarray,
                             custom_distances: np.ndarray,
                             sklearn_distances: np.ndarray,
                             figsize: Tuple[int, int] = (15, 6)) -> plt.Figure:
    """
    Create a figure with histograms comparing original distances with distances
    reconstructed from both custom and sklearn MDS embeddings.

    Parameters:
    -----------
    original_distances : np.ndarray
        The original distance matrix
    custom_distances : np.ndarray
        The reconstructed distance matrix from custom MDS embedding
    sklearn_distances : np.ndarray
        The reconstructed distance matrix from sklearn MDS embedding
    figsize : Tuple[int, int]
        Figure size for the plots

    Returns:
    --------
    plt.Figure
        The matplotlib figure with histograms
    """
    # Extract the upper triangular part of the matrices
    n = original_distances.shape[0]
    orig_flat = []
    custom_flat = []
    sklearn_flat = []

    for i in range(n):
        for j in range(i + 1, n):
            orig_flat.append(original_distances[i, j])
            custom_flat.append(custom_distances[i, j])
            sklearn_flat.append(sklearn_distances[i, j])

    # Calculate RMSEs
    custom_rmse = calculate_rmse(original_distances, custom_distances)
    sklearn_rmse = calculate_rmse(original_distances, sklearn_distances)

    # Create figure and subplots
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    bins = 30
    alpha = 0.7

    # Custom MDS histogram
    axes[0].hist(orig_flat, bins=bins, alpha=alpha, label='Original Distances', color='blue')
    axes[0].hist(custom_flat, bins=bins, alpha=alpha, label='Custom MDS Distances', color='red')

    axes[0].set_title("Custom MDS Distance Distribution")
    axes[0].set_xlabel('Distance')
    axes[0].set_ylabel('Frequency')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Add RMSE information
    axes[0].text(0.05, 0.95, f'RMSE: {custom_rmse:.4f}', transform=axes[0].transAxes,
                 bbox=dict(facecolor='white', alpha=0.8))

    # Sklearn MDS histogram
    axes[1].hist(orig_flat, bins=bins, alpha=alpha, label='Original Distances', color='blue')
    axes[1].hist(sklearn_flat, bins=bins, alpha=alpha, label='Sklearn MDS Distances', color='green')

    axes[1].set_title("Sklearn MDS Distance Distribution")
    axes[1].set_xlabel('Distance')
    axes[1].set_ylabel('Frequency')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Add RMSE information
    axes[1].text(0.05, 0.95, f'RMSE: {sklearn_rmse:.4f}', transform=axes[1].transAxes,
                 bbox=dict(facecolor='white', alpha=0.8))

    # Add a figure title
    fig.suptitle("MDS Embedding Evaluation: Distance Distribution Comparison",
                 fontsize=16, y=0.98)

    # Print evaluation to console
    print(f"Custom MDS RMSE: {custom_rmse:.6f}")
    print(f"Sklearn MDS RMSE: {sklearn_rmse:.6f}")

    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust for the suptitle

    return fig


def plot_distance_scatter(original_distances: np.ndarray,
                          custom_distances: np.ndarray,
                          sklearn_distances: np.ndarray,
                          figsize: Tuple[int, int] = (15, 6)) -> plt.Figure:
    """
    Create a figure with scatter plots comparing original distances with
    distances reconstructed from both custom and sklearn MDS embeddings.

    Parameters:
    -----------
    original_distances : np.ndarray
        The original distance matrix
    custom_distances : np.ndarray
        The reconstructed distance matrix from custom MDS embedding
    sklearn_distances : np.ndarray
        The reconstructed distance matrix from sklearn MDS embedding
    figsize : Tuple[int, int]
        Figure size for the plots

    Returns:
    --------
    plt.Figure
        The matplotlib figure with scatter plots
    """
    # Extract the upper triangular part of the matrices
    n = original_distances.shape[0]
    orig_flat = []
    custom_flat = []
    sklearn_flat = []

    for i in range(n):
        for j in range(i + 1, n):
            orig_flat.append(original_distances[i, j])
            custom_flat.append(custom_distances[i, j])
            sklearn_flat.append(sklearn_distances[i, j])

    # Calculate RMSEs
    custom_rmse = calculate_rmse(original_distances, custom_distances)
    sklearn_rmse = calculate_rmse(original_distances, sklearn_distances)

    # Create figure and subplots
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Custom MDS scatter plot
    axes[0].scatter(orig_flat, custom_flat, alpha=0.6, s=15)
    min_val = min(min(orig_flat), min(custom_flat))
    max_val = max(max(orig_flat), max(custom_flat))
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--')

    axes[0].set_title("Custom MDS: Original vs Reconstructed Distances")
    axes[0].set_xlabel("Original Distances")
    axes[0].set_ylabel("Reconstructed Distances")
    axes[0].grid(True, alpha=0.3)

    # Add RMSE information
    axes[0].text(0.05, 0.95, f'RMSE: {custom_rmse:.4f}', transform=axes[0].transAxes,
                 bbox=dict(facecolor='white', alpha=0.8))

    # Sklearn MDS scatter plot
    axes[1].scatter(orig_flat, sklearn_flat, alpha=0.6, s=15)
    min_val = min(min(orig_flat), min(sklearn_flat))
    max_val = max(max(orig_flat), max(sklearn_flat))
    axes[1].plot([min_val, max_val], [min_val, max_val], 'r--')

    axes[1].set_title("Sklearn MDS: Original vs Reconstructed Distances")
    axes[1].set_xlabel("Original Distances")
    axes[1].set_ylabel("Reconstructed Distances")
    axes[1].grid(True, alpha=0.3)

    # Add RMSE information
    axes[1].text(0.05, 0.95, f'RMSE: {sklearn_rmse:.4f}', transform=axes[1].transAxes,
                 bbox=dict(facecolor='white', alpha=0.8))

    # Add a figure title
    fig.suptitle("MDS Embedding Evaluation: Distance Preservation",
                 fontsize=16, y=0.98)

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))  # Adjust for the suptitle

    return fig


def visualize_mds_evaluation(original_distances: np.ndarray,
                             custom_embedding: np.ndarray,
                             sklearn_embedding: np.ndarray,
                             show_scatter: bool = True) -> None:
    """
    Visualize the comparison of MDS embeddings with original distances using
    histograms and optionally scatter plots.

    Parameters:
    -----------
    original_distances : np.ndarray
        The original distance matrix
    custom_embedding : np.ndarray
        The coordinate embedding from custom MDS algorithm
    sklearn_embedding : np.ndarray
        The coordinate embedding from sklearn MDS algorithm
    show_scatter : bool
        Whether to also show scatter plots comparing distances
    """
    # Calculate reconstructed distances from embeddings
    custom_distances = calculate_reconstruction_distances(custom_embedding)
    sklearn_distances = calculate_reconstruction_distances(sklearn_embedding)

    # Create histogram visualization
    hist_fig = plot_distance_histograms(original_distances, custom_distances, sklearn_distances)

    # Create scatter visualization if requested
    if show_scatter:
        scatter_fig = plot_distance_scatter(original_distances, custom_distances, sklearn_distances)

    plt.show()
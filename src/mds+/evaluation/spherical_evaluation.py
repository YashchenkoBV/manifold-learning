"""
Evaluation for spherical embeddings.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple
from sklearn.metrics import mean_squared_error


def cosine_distances_vectorized(points: np.ndarray) -> np.ndarray:
    """
    Computes the matrix of cosine similarities between each pair of points
    via NumPy operations for speeding-up.

    Parameters:
    -----------
    points : np.ndarray
        Matrix of points, where each row is a point

    Returns:
    --------
    np.ndarray
        Matrix of cosine similarities
    """
    # Normalize points to ensure unit vectors
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    normalized_points = points / norms

    # Compute dot products (cosine similarities)
    dot_products = np.dot(normalized_points, normalized_points.T)

    # Bound values to ensure they're in [-1, 1]
    cosine_similarities = np.clip(dot_products, -1.0, 1.0)

    # Set distance to itself to 1 by force
    np.fill_diagonal(cosine_similarities, 1.0)

    return cosine_similarities


def calculate_rmse(original_cosines: np.ndarray, reconstructed_cosines: np.ndarray) -> float:
    """
    Calculate the Root Mean Square Error between original and reconstructed cosine similarities.

    Parameters:
    -----------
    original_cosines : np.ndarray
        The original cosine similarity matrix
    reconstructed_cosines : np.ndarray
        The reconstructed cosine similarity matrix from the embedding

    Returns:
    --------
    float
        The RMSE between the two cosine matrices
    """
    # Extract the upper triangular part of the matrices (excluding diagonal)
    n = original_cosines.shape[0]
    orig_flat = []
    recon_flat = []

    for i in range(n):
        for j in range(i + 1, n):  # Upper triangular only
            orig_flat.append(original_cosines[i, j])
            recon_flat.append(reconstructed_cosines[i, j])

    # Calculate RMSE
    rmse = np.sqrt(mean_squared_error(orig_flat, recon_flat))
    return rmse


def calculate_angular_rmse(original_cosines: np.ndarray, reconstructed_cosines: np.ndarray) -> float:
    """
    Calculate the Root Mean Square Error between original and reconstructed angular distances.

    Parameters:
    -----------
    original_cosines : np.ndarray
        The original cosine similarity matrix
    reconstructed_cosines : np.ndarray
        The reconstructed cosine similarity matrix from the embedding

    Returns:
    --------
    float
        The RMSE between angular distances (in radians)
    """
    # Extract the upper triangular part of the matrices and convert to angles
    n = original_cosines.shape[0]
    orig_angles = []
    recon_angles = []

    for i in range(n):
        for j in range(i + 1, n):  # Upper triangular only
            # Ensure values are in [-1, 1] range
            orig_cos = np.clip(original_cosines[i, j], -1.0, 1.0)
            recon_cos = np.clip(reconstructed_cosines[i, j], -1.0, 1.0)

            # Convert to angular distances (in radians)
            orig_angles.append(np.arccos(orig_cos))
            recon_angles.append(np.arccos(recon_cos))

    # Calculate RMSE of angular distances
    rmse = np.sqrt(mean_squared_error(orig_angles, recon_angles))
    return rmse


def calculate_reconstruction_cosines(embedding: np.ndarray) -> np.ndarray:
    """
    Calculate the cosine similarity matrix from a coordinate embedding.

    Parameters:
    -----------
    embedding : np.ndarray
        The coordinate embedding produced by the algorithm

    Returns:
    --------
    np.ndarray
        The reconstructed cosine similarity matrix
    """
    # Use the same function for consistency
    return cosine_distances_vectorized(embedding)


def plot_distance_histograms(original_cosines: np.ndarray,
                             custom_cosines: np.ndarray,
                             sklearn_cosines: np.ndarray,
                             figsize: Tuple[int, int] = (15, 10)) -> plt.Figure:
    """
    Create a figure with histograms comparing original and reconstructed distances.
    Shows both cosine similarities and angular distances.

    Parameters:
    -----------
    original_cosines : np.ndarray
        The original cosine similarity matrix
    custom_cosines : np.ndarray
        The reconstructed cosine similarity matrix from custom embedding
    sklearn_cosines : np.ndarray
        The reconstructed cosine similarity matrix from sklearn embedding
    figsize : Tuple[int, int]
        Figure size for the plots

    Returns:
    --------
    plt.Figure
        The matplotlib figure with histograms
    """
    # Extract the upper triangular part of the matrices
    n = original_cosines.shape[0]
    orig_cos_flat = []
    custom_cos_flat = []
    sklearn_cos_flat = []

    orig_angle_flat = []
    custom_angle_flat = []
    sklearn_angle_flat = []

    for i in range(n):
        for j in range(i + 1, n):
            # Store cosine similarities
            orig_cos_flat.append(original_cosines[i, j])
            custom_cos_flat.append(custom_cosines[i, j])
            sklearn_cos_flat.append(sklearn_cosines[i, j])

            # Calculate and store angular distances (in radians)
            orig_angle_flat.append(np.arccos(np.clip(original_cosines[i, j], -1.0, 1.0)))
            custom_angle_flat.append(np.arccos(np.clip(custom_cosines[i, j], -1.0, 1.0)))
            sklearn_angle_flat.append(np.arccos(np.clip(sklearn_cosines[i, j], -1.0, 1.0)))

    # Calculate RMSEs
    cosine_custom_rmse = calculate_rmse(original_cosines, custom_cosines)
    cosine_sklearn_rmse = calculate_rmse(original_cosines, sklearn_cosines)

    angular_custom_rmse = calculate_angular_rmse(original_cosines, custom_cosines)
    angular_sklearn_rmse = calculate_angular_rmse(original_cosines, sklearn_cosines)

    # Create figure and subplots (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    bins = 30
    alpha = 0.7

    # Custom embedding - Cosine similarities
    axes[0, 0].hist(orig_cos_flat, bins=bins, alpha=alpha, label='Original', color='blue')
    axes[0, 0].hist(custom_cos_flat, bins=bins, alpha=alpha, label='Custom Embedding', color='red')

    axes[0, 0].set_title("Custom Embedding: Cosine Similarities")
    axes[0, 0].set_xlabel('Cosine Similarity')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].text(0.05, 0.95, f'RMSE: {cosine_custom_rmse:.4f}', transform=axes[0, 0].transAxes,
                    bbox=dict(facecolor='white', alpha=0.8))

    # Sklearn embedding - Cosine similarities
    axes[0, 1].hist(orig_cos_flat, bins=bins, alpha=alpha, label='Original', color='blue')
    axes[0, 1].hist(sklearn_cos_flat, bins=bins, alpha=alpha, label='Sklearn MDS', color='green')

    axes[0, 1].set_title("Sklearn MDS: Cosine Similarities")
    axes[0, 1].set_xlabel('Cosine Similarity')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].text(0.05, 0.95, f'RMSE: {cosine_sklearn_rmse:.4f}', transform=axes[0, 1].transAxes,
                    bbox=dict(facecolor='white', alpha=0.8))

    # Custom embedding - Angular distances
    axes[1, 0].hist(orig_angle_flat, bins=bins, alpha=alpha, label='Original', color='blue')
    axes[1, 0].hist(custom_angle_flat, bins=bins, alpha=alpha, label='Custom Embedding', color='red')

    axes[1, 0].set_title("Custom Embedding: Angular Distances")
    axes[1, 0].set_xlabel('Angular Distance (radians)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].text(0.05, 0.95, f'RMSE: {angular_custom_rmse:.4f}', transform=axes[1, 0].transAxes,
                    bbox=dict(facecolor='white', alpha=0.8))

    # Sklearn embedding - Angular distances
    axes[1, 1].hist(orig_angle_flat, bins=bins, alpha=alpha, label='Original', color='blue')
    axes[1, 1].hist(sklearn_angle_flat, bins=bins, alpha=alpha, label='Sklearn MDS', color='green')

    axes[1, 1].set_title("Sklearn MDS: Angular Distances")
    axes[1, 1].set_xlabel('Angular Distance (radians)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].text(0.05, 0.95, f'RMSE: {angular_sklearn_rmse:.4f}', transform=axes[1, 1].transAxes,
                    bbox=dict(facecolor='white', alpha=0.8))

    # Add a figure title
    fig.suptitle("Spherical Embedding Evaluation: Cosine and Angular Distances",
                 fontsize=16, y=0.98)

    # Print metrics to console
    print(f"Custom Embedding Cosine RMSE: {cosine_custom_rmse:.6f}")
    print(f"Sklearn MDS Cosine RMSE: {cosine_sklearn_rmse:.6f}")
    print(f"Custom Embedding Angular RMSE: {angular_custom_rmse:.6f} rad")
    print(f"Sklearn MDS Angular RMSE: {angular_sklearn_rmse:.6f} rad")

    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust for the suptitle

    return fig


def plot_distance_scatter(original_cosines: np.ndarray,
                          custom_cosines: np.ndarray,
                          sklearn_cosines: np.ndarray,
                          figsize: Tuple[int, int] = (15, 10)) -> plt.Figure:
    """
    Create a figure with scatter plots comparing original and reconstructed distances.
    Shows both cosine similarities and angular distances.

    Parameters:
    -----------
    original_cosines : np.ndarray
        The original cosine similarity matrix
    custom_cosines : np.ndarray
        The reconstructed cosine similarity matrix from custom embedding
    sklearn_cosines : np.ndarray
        The reconstructed cosine similarity matrix from sklearn embedding
    figsize : Tuple[int, int]
        Figure size for the plots

    Returns:
    --------
    plt.Figure
        The matplotlib figure with scatter plots
    """
    # Extract the upper triangular part of the matrices
    n = original_cosines.shape[0]
    orig_cos_flat = []
    custom_cos_flat = []
    sklearn_cos_flat = []

    orig_angle_flat = []
    custom_angle_flat = []
    sklearn_angle_flat = []

    for i in range(n):
        for j in range(i + 1, n):
            # Store cosine similarities
            orig_cos_flat.append(original_cosines[i, j])
            custom_cos_flat.append(custom_cosines[i, j])
            sklearn_cos_flat.append(sklearn_cosines[i, j])

            # Calculate and store angular distances (in radians)
            orig_angle_flat.append(np.arccos(np.clip(original_cosines[i, j], -1.0, 1.0)))
            custom_angle_flat.append(np.arccos(np.clip(custom_cosines[i, j], -1.0, 1.0)))
            sklearn_angle_flat.append(np.arccos(np.clip(sklearn_cosines[i, j], -1.0, 1.0)))

    # Calculate RMSEs
    cosine_custom_rmse = calculate_rmse(original_cosines, custom_cosines)
    cosine_sklearn_rmse = calculate_rmse(original_cosines, sklearn_cosines)

    angular_custom_rmse = calculate_angular_rmse(original_cosines, custom_cosines)
    angular_sklearn_rmse = calculate_angular_rmse(original_cosines, sklearn_cosines)

    # Create figure and subplots (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # Custom embedding - Cosine similarities
    axes[0, 0].scatter(orig_cos_flat, custom_cos_flat, alpha=0.6, s=15)
    min_val = min(min(orig_cos_flat), min(custom_cos_flat))
    max_val = max(max(orig_cos_flat), max(custom_cos_flat))
    axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--')

    axes[0, 0].set_title("Custom Embedding: Original vs Reconstructed Cosines")
    axes[0, 0].set_xlabel("Original Cosine Similarity")
    axes[0, 0].set_ylabel("Reconstructed Cosine Similarity")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].text(0.05, 0.95, f'RMSE: {cosine_custom_rmse:.4f}', transform=axes[0, 0].transAxes,
                    bbox=dict(facecolor='white', alpha=0.8))

    # Sklearn embedding - Cosine similarities
    axes[0, 1].scatter(orig_cos_flat, sklearn_cos_flat, alpha=0.6, s=15)
    min_val = min(min(orig_cos_flat), min(sklearn_cos_flat))
    max_val = max(max(orig_cos_flat), max(sklearn_cos_flat))
    axes[0, 1].plot([min_val, max_val], [min_val, max_val], 'r--')

    axes[0, 1].set_title("Sklearn MDS: Original vs Reconstructed Cosines")
    axes[0, 1].set_xlabel("Original Cosine Similarity")
    axes[0, 1].set_ylabel("Reconstructed Cosine Similarity")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].text(0.05, 0.95, f'RMSE: {cosine_sklearn_rmse:.4f}', transform=axes[0, 1].transAxes,
                    bbox=dict(facecolor='white', alpha=0.8))

    # Custom embedding - Angular distances
    axes[1, 0].scatter(orig_angle_flat, custom_angle_flat, alpha=0.6, s=15)
    min_val = min(min(orig_angle_flat), min(custom_angle_flat))
    max_val = max(max(orig_angle_flat), max(custom_angle_flat))
    axes[1, 0].plot([min_val, max_val], [min_val, max_val], 'r--')

    axes[1, 0].set_title("Custom Embedding: Original vs Reconstructed Angular Distances")
    axes[1, 0].set_xlabel("Original Angular Distance (radians)")
    axes[1, 0].set_ylabel("Reconstructed Angular Distance (radians)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].text(0.05, 0.95, f'RMSE: {angular_custom_rmse:.4f}', transform=axes[1, 0].transAxes,
                    bbox=dict(facecolor='white', alpha=0.8))

    # Sklearn embedding - Angular distances
    axes[1, 1].scatter(orig_angle_flat, sklearn_angle_flat, alpha=0.6, s=15)
    min_val = min(min(orig_angle_flat), min(sklearn_angle_flat))
    max_val = max(max(orig_angle_flat), max(sklearn_angle_flat))
    axes[1, 1].plot([min_val, max_val], [min_val, max_val], 'r--')

    axes[1, 1].set_title("Sklearn MDS: Original vs Reconstructed Angular Distances")
    axes[1, 1].set_xlabel("Original Angular Distance (radians)")
    axes[1, 1].set_ylabel("Reconstructed Angular Distance (radians)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].text(0.05, 0.95, f'RMSE: {angular_sklearn_rmse:.4f}', transform=axes[1, 1].transAxes,
                    bbox=dict(facecolor='white', alpha=0.8))

    # Add a figure title
    fig.suptitle("Spherical Embedding Evaluation: Distance Preservation",
                 fontsize=16, y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust for the suptitle

    return fig


def visualize_spherical_evaluation(original_points: np.ndarray,
                                   custom_embedding: np.ndarray,
                                   sklearn_embedding: np.ndarray,
                                   show_scatter: bool = True) -> None:
    """
    Visualize the comparison of embeddings with original distances.
    Takes coordinate matrices as input, not distance matrices.

    Parameters:
    -----------
    original_points : np.ndarray
        The original coordinate points
    custom_embedding : np.ndarray
        The coordinate embedding from custom algorithm
    sklearn_embedding : np.ndarray
        The coordinate embedding from sklearn MDS algorithm
    show_scatter : bool
        Whether to also show scatter plots comparing distances
    """
    # Calculate cosine distances from original points
    original_cosines = cosine_distances_vectorized(original_points)

    # Calculate reconstructed cosine similarities from embeddings
    custom_cosines = calculate_reconstruction_cosines(custom_embedding)
    sklearn_cosines = calculate_reconstruction_cosines(sklearn_embedding)

    # Create histogram visualization
    hist_fig = plot_distance_histograms(original_cosines, custom_cosines, sklearn_cosines)

    # Create scatter visualization if requested
    if show_scatter:
        scatter_fig = plot_distance_scatter(original_cosines, custom_cosines, sklearn_cosines)

    plt.show()
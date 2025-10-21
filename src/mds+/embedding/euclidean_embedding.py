
__author__ = 'Bogdan Iashchenko, Petr Popov'

import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import MDS
import os, sys

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from evaluation.euclidean_evaluation import visualize_mds_evaluation


def generate_random_euclidian_points(dim: int, n: int) -> np.ndarray:
    """
    Generates n^dim uniformly distributed points in a dim-dimensional Euclidean space.
    """
    np.random.seed(23)
    points = np.random.uniform(low=0, high=n-1, size=(n**dim, dim))

    return points


def generate_euclidian_grid(dim: int, n: int) -> np.ndarray:
    """
    Generates n^dim points placed at lattice nodes with coordinates from 0 to n-1.
    """
    coords = np.linspace(0, n-1, num=n)

    grid_points = np.meshgrid(*[coords for _ in range(dim)])

    points = np.column_stack([grid.flatten() for grid in grid_points])

    return points


def squared_distances_vectorized(points: np.ndarray) -> np.ndarray:
    """
    Computes the matrix of squared distances between each pair of points
    via NumPy operations for speeding-up.
    """
    squared_norms = np.sum(points ** 2, axis=1)

    squared_distances = squared_norms[:, np.newaxis] + squared_norms - 2 * np.dot(points, points.T)

    squared_distances = np.maximum(squared_distances, 0) # Set negative distances to 0 by force

    np.fill_diagonal(squared_distances, 0.0) # Set distance to itself to 0 by force

    return squared_distances


def compute_coordinate_embedding(squared_distances: np.ndarray, dim: int,
                                 apply_cholesky: bool = 1, tol: float = 1e-10) -> np.ndarray:
    """
    Performs MDS by using:
    Cholesky decomposition in apply_cholesky = 1 (by default),
    eigendecomposition otherwise.
    """
    n = squared_distances.shape[0]

    H = np.eye(n) - (1 / n) * np.ones((n, n))
    B = -0.5 * H @ squared_distances @ H

    if apply_cholesky == 1:
        embedding = pivoted_cholesky(B)
    else:
        eigenvalues, eigenvectors = np.linalg.eigh(B)

        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        positive_idx = eigenvalues > tol
        eigenvalues_pos = eigenvalues[positive_idx]
        eigenvectors_pos = eigenvectors[:, positive_idx]

        dim = min(dim, len(eigenvalues_pos))

        embedding = eigenvectors_pos[:, :dim] @ np.diag(np.sqrt(eigenvalues_pos[:dim]))

    return embedding


def pivoted_cholesky(A, tol=1e-8):
    """
    Computes a pivoted Cholesky decomposition that handles positive semi-definite matrices.
    """
    n = A.shape[0]
    perm = np.arange(n)
    L = np.zeros_like(A)

    for k in range(n):
        # Find pivot
        diag_remaining = np.diag(A)[k:n]
        if np.max(diag_remaining) < tol:
            break

        pivot = np.argmax(diag_remaining) + k

        if pivot != k:
            A[[k, pivot], :] = A[[pivot, k], :]
            A[:, [k, pivot]] = A[:, [pivot, k]]
            perm[[k, pivot]] = perm[[pivot, k]]
            L[[k, pivot], :k] = L[[pivot, k], :k]

        L[k, k] = np.sqrt(max(A[k, k], 0))
        if L[k, k] > tol:
            L[k+1:n, k] = A[k+1:n, k] / L[k, k]
            A[k+1:n, k+1:n] -= np.outer(L[k+1:n, k], L[k+1:n, k])

    inv_perm = np.argsort(perm)
    L = L[inv_perm, :]

    return L


def visualize_results(X, Y, Z, color_param):
    """
    Creates visualizations of the original data, manual embedding, and sklearn MDS.
    X: Original data
    Y: Custom embedding
    Z: Sklearn MDS embedding
    """
    fig = plt.figure(figsize=(18, 6))

    # Original data
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.scatter(X[:, 0], X[:, 1], X[:, 2], c=color_param, cmap=plt.cm.Spectral, s=50)
    ax1.set_title("Original Data", pad=20)

    ax1.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax1.yaxis.set_major_locator(plt.MaxNLocator(3))
    ax1.zaxis.set_major_locator(plt.MaxNLocator(3))

    ax1.set_xlabel("X", labelpad=5)
    ax1.set_ylabel("Y", labelpad=5)
    ax1.set_zlabel("Z", labelpad=5)

    ax1.set_box_aspect([1, 1, 1])

    ax1.view_init(elev=30, azim=45)

    # Manual MDS
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.scatter(Y[:, 0], Y[:, 1], Y[:, 2], c=color_param, cmap=plt.cm.Spectral, s=50)
    ax2.set_title("Manual MDS Embedding", pad=20)

    ax2.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax2.yaxis.set_major_locator(plt.MaxNLocator(3))
    ax2.zaxis.set_major_locator(plt.MaxNLocator(3))

    ax2.set_xlabel("X", labelpad=5)
    ax2.set_ylabel("Y", labelpad=5)
    ax2.set_zlabel("Z", labelpad=5)

    ax2.set_box_aspect([1, 1, 1])

    ax2.view_init(elev=30, azim=45)

    plt.subplots_adjust(wspace=0.4, top=0.85, bottom=0.15, left=0.05, right=0.95)

    plt.show()


def main():
    dim = 3  # testing value
    n = 7  # testing value

    points = generate_random_euclidian_points(dim, n)
    print(f"Generating {points.shape[0]} points in a {dim}-Euclidian space...")

    color_param = np.sum(points, axis=1)

    print("Computing squared distances...")
    squared_distances = squared_distances_vectorized(points)

    print("Computing manual MDS embedding...")
    embedding = compute_coordinate_embedding(squared_distances, dim, apply_cholesky=0)

    print("Computing sklearn MDS embedding...")
    mds = MDS(n_components=dim, dissimilarity="precomputed", random_state=23)
    mds_embedding = mds.fit_transform(np.sqrt(squared_distances))

    if dim == 3:
        print("Visualizing results...")
        visualize_results(points, embedding, mds_embedding, color_param)

        plt.show()

        original_distances = np.sqrt(squared_distances)
        visualize_mds_evaluation(original_distances, embedding, mds_embedding)


if __name__ == '__main__':
    main()
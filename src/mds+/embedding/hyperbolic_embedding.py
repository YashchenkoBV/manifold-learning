
__author__ = 'Bogdan Iashchenko, Petr Popov'

import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import MDS
import os, sys

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from evaluation.hyperbolic_evaluation import visualize_hyperbolic_evaluation


def generate_random_hyperbolic_points(dim: int, n: int) -> np.ndarray:
    """
    Generates n^dim uniformly distributed points in a dim-dimensional hyperbolic space.
    """
    np.random.seed(23)

    directions = np.random.normal(0, 1, size=(n**dim, dim))
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = directions / norms

    u = np.random.random(size=(n**dim, 1))

    hyperbolic_distances = 2 * np.arctanh(u ** (1 / dim) * np.tanh(1/2))
    poincare_radii = np.tanh(hyperbolic_distances / 2)

    poincare_coords = directions * poincare_radii

    poincare_norm_squared = np.sum(poincare_coords ** 2, axis=1, keepdims=True)
    denominator = 1 - poincare_norm_squared

    time_coord = (1 + poincare_norm_squared) / denominator
    spatial_coords = 2 * poincare_coords / denominator

    points = np.column_stack([time_coord.flatten(), spatial_coords])

    return points


def generate_hyperbolic_grid(dim: int, n: int) -> np.ndarray:
    """
    Generates points in a dim-dimensional hyperbolic space with about n^dim points total.
    """
    coords = np.linspace(-1, 1, n)  # Reduced range for better visualization
    grid_points = np.meshgrid(*[coords for _ in range(dim)])
    spatial_coords = np.column_stack([grid.flatten() for grid in grid_points])

    spatial_norm_squared = np.sum(spatial_coords ** 2, axis=1)
    time_coord = np.sqrt(spatial_norm_squared + 1)

    hyperboloid_points = np.column_stack([time_coord, spatial_coords])

    return hyperboloid_points


def cosh_distances_vectorized(points: np.ndarray) -> np.ndarray:
    """
    Computes the matrix of distances between each pair of points
    via NumPy operations for speeding-up.
    """
    time_components = points[:, 0]
    spatial_components = points[:, 1:]

    spatial_dot_products = np.dot(spatial_components, spatial_components.T)

    time_outer_products = np.outer(time_components, time_components)

    cosh_distances = time_outer_products - spatial_dot_products

    cosh_distances = np.maximum(cosh_distances, 1.0) # Bound values by force

    np.fill_diagonal(cosh_distances, 1.0) # Set distance to itself to 0 by force

    return cosh_distances


def compute_coordinate_embedding(cosh_distances: np.ndarray, dim: int) -> np.ndarray:
    """
    Computes embedding coordinates in the hyperboloid model using SVD.
    """
    if np.allclose(np.diag(cosh_distances), 0):
        nonzero = cosh_distances[cosh_distances > 0]
        scale = np.median(nonzero) if nonzero.size else 1.0
        safe_arg = np.clip(cosh_distances / scale, -700.0, 700.0)
        cosh_distances = np.cosh(safe_arg)
        np.fill_diagonal(cosh_distances, 1.0)

    n = cosh_distances.shape[0]

    lorentzian_products = -cosh_distances

    np.fill_diagonal(lorentzian_products, -1)

    eigenvalues, eigenvectors = np.linalg.eigh(lorentzian_products)

    idx = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    embedding = np.zeros((n, dim + 1))

    embedding[:, 0] = np.sqrt(-eigenvalues[0]) * eigenvectors[:, 0]

    for i in range(1, dim + 1):
        if i < len(eigenvalues):
            spatial_idx = len(eigenvalues) - i
            if eigenvalues[spatial_idx] > 0:
                embedding[:, i] = np.sqrt(eigenvalues[spatial_idx]) * eigenvectors[:, spatial_idx]

    embedding[:, 0] = np.abs(embedding[:, 0])

    return embedding


def convert_to_poincare(hyperboloid_coords: np.ndarray) -> np.ndarray:
    """
    Converts coordinates from hyperboloid model to Poincaré model.
    """
    time_coords = hyperboloid_coords[:, 0:1]  # First column is time
    spatial_coords = hyperboloid_coords[:, 1:]  # Remaining columns are spatial

    poincare_coords = spatial_coords / (1 + time_coords + 1e-10)

    return poincare_coords


def visualize_results(X, Y, Z, color_param):
    """
    Creates visualizations of the original data, manual embedding, and sklearn MDS using Poincaré balls.
    X: Original data
    Y: Hyperbole embedding
    Z: Sklearn MDS embedding - it is not appropriate application, just for comparison
    """
    fig = plt.figure(figsize=(18, 6))

    # Convert to Poincaré models
    X_poincare = convert_to_poincare(X)
    Y_poincare = convert_to_poincare(Y)

    # Scale MDS result to fit in unit ball
    Z_norms = np.sqrt(np.sum(Z ** 2, axis=1))
    max_norm = np.max(Z_norms)
    # Handle case where max_norm might be zero
    if max_norm > 0:
        Z_poincare = Z / (max_norm * 1.1)
    else:
        Z_poincare = Z  # No scaling if all norms are zero

    # Create unit sphere wireframe
    u = np.linspace(0, 2 * np.pi, 20)
    v = np.linspace(0, np.pi, 10)
    sphere_x = np.outer(np.cos(u), np.sin(v))
    sphere_y = np.outer(np.sin(u), np.sin(v))
    sphere_z = np.outer(np.ones(np.size(u)), np.cos(v))

    # Original data in Poincaré ball
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.scatter(X_poincare[:, 0], X_poincare[:, 1], X_poincare[:, 2],
                c=color_param, cmap=plt.cm.Spectral, s=50)
    ax1.plot_wireframe(sphere_x, sphere_y, sphere_z, color='gray', alpha=0.2)
    ax1.set_title("Original Data (Poincaré Ball)", pad=20)

    ax1.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax1.yaxis.set_major_locator(plt.MaxNLocator(3))
    ax1.zaxis.set_major_locator(plt.MaxNLocator(3))

    ax1.set_xlabel("D1", labelpad=5)
    ax1.set_ylabel("D2", labelpad=5)
    ax1.set_zlabel("D3", labelpad=5)

    ax1.set_box_aspect([1, 1, 1])
    ax1.set_xlim(-1, 1)
    ax1.set_ylim(-1, 1)
    ax1.set_zlim(-1, 1)
    ax1.view_init(elev=30, azim=45)

    # Manual embedding in Poincaré ball
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.scatter(Y_poincare[:, 0], Y_poincare[:, 1], Y_poincare[:, 2],
                c=color_param, cmap=plt.cm.Spectral, s=50)
    ax2.plot_wireframe(sphere_x, sphere_y, sphere_z, color='gray', alpha=0.2)
    ax2.set_title("Manual Embedding (Poincaré Ball)", pad=20)

    ax2.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax2.yaxis.set_major_locator(plt.MaxNLocator(3))
    ax2.zaxis.set_major_locator(plt.MaxNLocator(3))

    ax2.set_xlabel("D1", labelpad=5)
    ax2.set_ylabel("D2", labelpad=5)
    ax2.set_zlabel("D3", labelpad=5)

    ax2.set_box_aspect([1, 1, 1])
    ax2.set_xlim(-1, 1)
    ax2.set_ylim(-1, 1)
    ax2.set_zlim(-1, 1)
    ax2.view_init(elev=30, azim=45)

    plt.subplots_adjust(wspace=0.4, top=0.85, bottom=0.15, left=0.05, right=0.95)
    plt.show()


def main():
    # Actual dimensionality of the hyperbolic space
    dim = 3  # testing value
    n = 7  # testing value

    points = generate_random_hyperbolic_points(dim, n)
    print(f"Generating {points.shape[0]} points in a {dim}-hyperbolic space...")

    color_param = np.sum(points, axis=1)

    print("Computing hyperbolic cosines of distances...")
    hyperbolic_cosine_distances = cosh_distances_vectorized(points)

    print("Computing manual embedding...")
    embedding = compute_coordinate_embedding(hyperbolic_cosine_distances, dim)

    print("Computing sklearn MDS embedding...")
    mds = MDS(n_components=dim, dissimilarity="precomputed", random_state=23)
    mds_embedding = mds.fit_transform(np.arccosh(hyperbolic_cosine_distances))

    if dim == 3:
        print("Visualizing results...")
        visualize_results(points, embedding, mds_embedding, color_param)

        plt.show()

        visualize_hyperbolic_evaluation(points, embedding, mds_embedding)


if __name__ == "__main__":
    main()
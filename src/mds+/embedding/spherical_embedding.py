
__author__ = 'Bogdan Iashchenko, Petr Popov'

import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import MDS
import os, sys

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from evaluation.spherical_evaluation import visualize_spherical_evaluation


def generate_random_spherical_points(dim: int, n: int) -> np.ndarray:
    """
    Generates n^dim uniformly distributed points in a dim-dimensional spherical space.
    """
    np.random.seed(23)
    points = np.random.normal(0, 1, size=(n**dim, dim))

    # Normalize points to the unit sphere
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    points = points / norms

    return points


def generate_spherical_grid(dim: int, n: int) -> np.ndarray:
    """
    Generates points on a (dim-1)-dimensional unit sphere using hyperspherical coordinates.
    """
    if dim == 1:
        return np.array([[-1], [1]])

    angles = [np.linspace(0, np.pi, n) for _ in range(dim - 2)]
    angles.append(np.linspace(0, 2 * np.pi, n, endpoint=False))

    mesh_angles = np.meshgrid(*angles)
    theta = [angle.flatten() for angle in mesh_angles]
    num_points = n ** (dim - 1)

    points = np.zeros((num_points, dim))

    for i in range(dim):
        sin_product = np.ones(num_points)
        for j in range(min(i, dim - 1)):
            sin_product *= np.sin(theta[j])

        if i < dim - 1:
            points[:, i] = sin_product * np.cos(theta[i])
        else:
            points[:, i] = sin_product

    return points


def cosine_distances_vectorized(points: np.ndarray) -> np.ndarray:
    """
    Computes the matrix of distances between each pair of points
    via NumPy operations for speeding-up.
    """
    dot_products = np.dot(points, points.T)

    cosine_distances = np.clip(dot_products, -1.0, 1.0) # Bound values by force

    np.fill_diagonal(cosine_distances, 1.0) # Set distance to itself to 1 by force

    return cosine_distances


def compute_coordinate_embedding(cosine_distances: np.ndarray, dim: int) -> np.ndarray:
    """
    Computes embedding coordinates in the spherical model using the Cholesky decomposition.
    """
    L = pivoted_cholesky(cosine_distances)
    return L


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
    Y: Sphere embedding
    Z: Sklearn MDS embedding - it is not appropriate application, just for comparison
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

    # Manual embedding
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.scatter(Y[:, 0], Y[:, 1], Y[:, 2], c=color_param, cmap=plt.cm.Spectral, s=50)
    ax2.set_title("Manual Embedding", pad=20)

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
    # Dimensionality of spanning Euclidian space
    dim = 3  # testing value
    n = 7  # testing value

    points = generate_random_spherical_points(dim, n)
    print(f"Generating {points.shape[0]} points in a {dim}-spherical space...")

    color_param = np.sum(points, axis=1)

    print("Computing cosines of distances...")
    cosine_distances = cosine_distances_vectorized(points)

    print("Computing manual embedding...")
    embedding = compute_coordinate_embedding(cosine_distances, dim)

    print("Computing sklearn MDS embedding...")
    mds = MDS(n_components=dim, dissimilarity="precomputed", random_state=23)
    mds_embedding = mds.fit_transform(np.arccos(cosine_distances))

    if dim == 3:
        print("Visualizing results...")
        visualize_results(points, embedding, mds_embedding, color_param)

        plt.show()

        visualize_spherical_evaluation(points, embedding, mds_embedding)


if __name__ == '__main__':
    main()

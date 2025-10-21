#!/usr/bin/env python3
"""Test datasets for manifold reconstruction."""

__author__ = "Gaik Tamazian"

import mpl_toolkits.mplot3d  # pylint: disable=unused-import # noqa: F401
import matplotlib.pyplot as plt
import numpy as np


def segment(dim, num_points):
    """Produce a series of points uniformly distributed on a unit segment."""
    if num_points < 2:
        return []

    return [np.array([k] * dim) for k in np.linspace(0, 1, num_points)]


def sphere(num_r, num_phi):
    """Produce a series of points distributed on a unit sphere."""
    if num_r == 2:
        return [np.array([0, 0, -1]), np.array([0, 0, 1])]

    if num_r < 2 or num_phi < 2:
        return []

    def circle(radius, num_phi, coord_z):
        """Produce a series of points distributed on a unit circle."""
        return [
            np.array([radius * np.cos(phi), radius * np.sin(phi), coord_z])
            for phi in np.linspace(0, 2 * np.pi, num_phi, endpoint=False)
        ]

    points = [np.array([0, 0, -1])]
    for coord_z in np.linspace(-1, 1, num_r)[1:-1]:
        radius = np.sqrt(1 - np.square(coord_z))
        points += circle(radius, num_phi, coord_z)
    list.append(points, np.array([0, 0, 1]))

    return points


def swiss_roll(n_samples, noise=0.0):
    from sklearn.datasets import make_swiss_roll
    X, t = make_swiss_roll(n_samples, noise)
    return X, t


def eucledian_distance(point_x, point_y):
    """Compute the Eucledian distance between two points."""
    return np.sqrt(np.sum(np.square(point_x - point_y)))


def spherical_distance(point_x, point_y):
    """Compute the spherical distance between two points on a unit sphere."""
    dp = np.dot(point_x, point_y)
    dp = np.clip(dp, -1, 1)  # Ensure numerical stability
    return np.arccos(dp)


def geodesic_distances(points, *, k: int = 20):
    """Approximate intrinsic (geodesic) distances via a mutual k-NN graph + Dijkstra."""
    import numpy as np
    from scipy.spatial import cKDTree
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path

    X = np.asarray(points)
    n = len(X)

    # build k-NN graph
    tree = cKDTree(X)
    dists, nbrs = tree.query(X, k=k+1)  # includes self as first neighbor

    rows, cols, vals = [], [], []
    for i in range(n):
        for j, d in zip(nbrs[i, 1:], dists[i, 1:]):
            # enforce mutual k-NN: only keep edge if i is also in j's neighbors
            if i not in nbrs[j, 1:]:
                continue
            rows.append(i); cols.append(j); vals.append(d)

    A = csr_matrix((vals, (rows, cols)), shape=(n, n))
    A = 0.5 * (A + A.T)  # make symmetric

    # compute all-pairs shortest paths
    G = shortest_path(A, method='D', directed=False)
    return G



def pairwise_distances(points, dist_fn):
    """Return the matrix of pairwise distances."""
    num_points = len(points)
    distances = np.empty((num_points, num_points))

    for k in range(num_points):
        distances[k, k] = 0

    for j in range(num_points):
        for k in range(j + 1, num_points):
            distances[j, k] = distances[k, j] = dist_fn(points[j], points[k])

    return distances


def visualize_3d_points(points, colors=None, cmap='viridis'):
    """Visualize 3D points using Matplotlib, optionally colored by an array."""
    points = np.array(points)
    assert points.ndim == 2 and points.shape[1] == 3, \
        'only 3D points can be visualized'
    fig = plt.figure()
    axes = fig.add_subplot(111, projection='3d')
    if colors is None:
        axes.scatter(points[:, 0], points[:, 1], points[:, 2])
    else:
        axes.scatter(points[:, 0], points[:, 1], points[:, 2],
                     c=np.array(colors), cmap=cmap)
    plt.show()
    plt.close()


if __name__ == '__main__':
    visualize_3d_points(sphere(10, 10))

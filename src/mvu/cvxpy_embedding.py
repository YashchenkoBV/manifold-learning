import cvxpy as cvx
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_swiss_roll
from sklearn.linear_model import LinearRegression
from scipy.spatial.distance import pdist, squareform
import time


def generate_swiss_roll(n_samples=100, noise=0):
    """
    Generate Swiss Roll dataset.
    """
    X, color_param = make_swiss_roll(n_samples=n_samples, noise=noise, random_state=1)
    print(f"Data shape: {X.shape}")
    return X, color_param


def compute_distance_matrix(X):
    """
    Compute pairwise Euclidean distance matrix.
    """
    D = squareform(pdist(X))
    sD = D ** 2  # Squared distances
    return D, sD


def setup_and_solve_mvu(D, sD, eps=1, C=2 / np.pi):
    """
    Set up and solve the MVU (Maximum Variance Unfolding) optimization problem.
    """
    n = D.shape[0]

    # Variables
    K = cvx.Variable((n, n), symmetric=True)
    t_var = cvx.Variable(1)

    # Objective
    obj = cvx.Minimize(t_var)

    # Constraints
    constraints = [K >> 1e-8 * np.eye(n)]

    # Set up constraints more efficiently
    num_close_points = 0
    constraint_count = 0
    eps_mask = D < eps

    for i in range(n):
        for j in range(i + 1, n):
            # Always add the lower bound constraint
            constraints.append(K[i, i] + K[j, j] - 2 * K[i, j] >= C ** 2 * sD[i, j])
            constraint_count += 1

            if eps_mask[i, j]:
                constraints.append(K[i, i] + K[j, j] - 2 * K[i, j] - sD[i, j] <= t_var * sD[i, j])
                constraints.append(K[i, i] + K[j, j] - 2 * K[i, j] - sD[i, j] >= -t_var * sD[i, j])
                num_close_points += 1
                constraint_count += 2

    print(f"Total number of constraints: {len(constraints)}")
    print(f"Number of close point pairs: {num_close_points}")

    # Set up and solve problem
    prob = cvx.Problem(obj, constraints)

    print("Solving optimization problem...")
    solve_start = time.time()
    result = prob.solve(verbose=True)
    solve_time = time.time() - solve_start
    print(f"Problem solved in {solve_time:.2f} seconds with result: {result}")

    # Get the optimal t value
    optimal_t = float(t_var.value.item())
    print(f"Optimal t value: {optimal_t}")

    return K.value


def process_kernel_matrix(K_opt):
    """
    Process the kernel matrix to ensure it's symmetric and positive semidefinite.
    """
    # Ensure symmetry
    K_opt = (K_opt + K_opt.T) / 2

    # Ensure positive semidefiniteness
    min_eig = np.min(np.linalg.eigvals(K_opt))
    if min_eig < 0:
        print(f"Warning: Minimum eigenvalue is negative ({min_eig}). Adjusting matrix.")
        K_opt = K_opt - 1.1 * min_eig * np.eye(K_opt.shape[0])

    return K_opt


def recover_embedding(K_opt, d=3):
    """
    Recover the embedding using SVD.
    """
    u, sigma, v = np.linalg.svd(K_opt, full_matrices=False)

    print(f"Top 10 singular values: {sigma[:10]}")
    print(f"Ratio of first 2 eigenvalues: {sum(sigma[:2]) / sum(sigma):.4f}")
    print(f"Ratio of first 3 eigenvalues: {sum(sigma[:3]) / sum(sigma):.4f}")

    # Recover embedding
    Y = u[:, :d] @ np.diag(sigma[:d] ** 0.5)
    return Y


def calculate_unfolding_projection(Y, color_param):
    """
    Calculate projection that best shows the unfolded roll.
    The first direction is parallel to color gradient.
    The second direction maximizes variance within each color group.
    """
    linreg_start = time.time()

    X_reg = Y
    y_reg = color_param

    reg = LinearRegression().fit(X_reg, y_reg)
    dir1 = reg.coef_
    dir1 = dir1 / np.linalg.norm(dir1)
    print(f"R² score (color correlation): {reg.score(X_reg, y_reg):.4f}")

    # Remove the component along dir1
    Y_residual = Y - (Y @ dir1.reshape(-1, 1)) @ dir1.reshape(1, -1)

    # Group points by similar color
    color_bins = np.linspace(min(color_param), max(color_param), 10)
    color_groups = []
    for i in range(len(color_bins) - 1):
        mask = (color_param >= color_bins[i]) & (color_param < color_bins[i + 1])
        if np.sum(mask) > 0:
            color_groups.append(Y_residual[mask])

    # Find the principal direction of variation for each color group
    var_dirs = []
    for i, group in enumerate(color_groups):
        if len(group) > 1:
            cov = np.cov(group, rowvar=False)
            eigvals, eigvecs = np.linalg.eigh(cov)
            var_dirs.append(eigvecs[:, -1])

    # Combine directions, weighting by group size
    dir2 = np.zeros(3)
    for i, d in enumerate(var_dirs):
        dir2 += d * len(color_groups[i])

    # Normalize and make orthogonal to dir1
    dir2 = dir2 / np.linalg.norm(dir2)
    dir2 = dir2 - (dir2 @ dir1) * dir1
    dir2 = dir2 / np.linalg.norm(dir2)

    print(f"Dot product of directions (should be ~0): {np.dot(dir1, dir2):.10f}")

    # Project the data onto our custom directions
    proj1 = Y @ dir1
    proj2 = Y @ dir2

    linreg_time = time.time() - linreg_start
    print(f"Linear regression time: {linreg_time:.2f} seconds")

    return proj1, proj2


def visualize_results(X, Y, color_param, proj1, proj2):
    """
    Create visualizations of the original data, reconstructed data, and unfolded projection.
    """
    fig = plt.figure(figsize=(15, 5))

    # Original data
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.scatter(X[:, 0], X[:, 1], X[:, 2], c=color_param, cmap=plt.cm.Spectral)
    ax1.set_title("Original Data")
    ax1.axis('off')

    # Reconstructed data
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.scatter(Y[:, 0], Y[:, 1], Y[:, 2], c=color_param, cmap=plt.cm.Spectral)
    ax2.set_title("Reconstructed Data")
    ax2.axis('off')

    # 2D projection with best direction
    ax3 = fig.add_subplot(133)
    ax3.scatter(proj1, proj2, c=color_param, cmap=plt.cm.Spectral)
    ax3.set_title("Unfolded Roll Projection")
    ax3.set_xlabel("Unfolding direction")
    ax3.set_ylabel("Vertical spread")

    plt.tight_layout()
    plt.show()


def main():
    all_start = time.time()

    # Parameters
    n_samples = 100
    noise_level = 0

    # Generate data
    X, color_param = generate_swiss_roll(n_samples=n_samples, noise=noise_level)

    # Compute distance matrix
    D, sD = compute_distance_matrix(X)

    # Set up and solve MVU
    K_opt_raw = setup_and_solve_mvu(D, sD)

    # Process kernel matrix
    K_opt = process_kernel_matrix(K_opt_raw)

    # Recover embedding
    Y = recover_embedding(K_opt)

    # Calculate unfolding projection
    proj1, proj2 = calculate_unfolding_projection(Y, color_param)

    all_time = time.time() - all_start
    print(f"Total time: {all_time:.2f} seconds")

    # Visualize results
    visualize_results(X, Y, color_param, proj1, proj2)


if __name__ == "__main__":
    main()
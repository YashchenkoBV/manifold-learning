#!/usr/bin/env python3

import itertools
import sys
import mosek
import numpy as np

import utils.datasets as ds


def get_num_constraints(points, epsilon):
    """Get the number of constraints involving pairwise distances."""
    G = ds.geodesic_distances(points)
    num_points = len(points)
    return sum(3 if G[j, k] < epsilon else 1
               for j, k in itertools.combinations(range(num_points), 2))


def get_index(j, k, num_points):
    """Get an index for a pair."""
    return j * num_points + k


def iterate_lower_triangle(n):
    """Iterate over indices of lower triangular part of a matrix (including diagonal)."""
    for j in range(n):
        for i in range(j, n):
            yield (i, j)


def problem(points, epsilon, coeff_c2):
    """Build and solve the MOSEK optimization problem."""
    num_points = len(points)
    inf = float('inf')  # Use actual infinity

    G = ds.geodesic_distances(points)  # precompute all geodesic distances once

    with mosek.Env() as env:
        with env.Task(0, 0) as task:
            task.set_Stream(mosek.streamtype.log, sys.stderr.write)

            # Define the optimization variables
            num_var = 1  # For the scalar t
            num_con = get_num_constraints(points, epsilon)
            bar_var_dim = [num_points]  # Dimension of the PSD matrix K

            # Set up variables
            task.appendvars(num_var)
            task.putcj(0, 1.0)  # Objective coefficient for t
            # *** Correction: Set t to be nonnegative instead of free ***
            task.putvarbound(0, mosek.boundkey.lo, 0.0, inf)

            # Set up PSD matrix variable
            task.appendbarvars(bar_var_dim)

            # Set up constraints
            task.appendcons(num_con)

            # Build the constraints
            syma_list = []
            cons_counter = 0

            # Loop through all pairs of points
            for j, k in itertools.combinations(range(num_points), 2):
                # Create the matrix A_jk that corresponds to K_jj + K_kk - 2K_jk
                # We use sparse representation with entries at positions (j,j), (j,k), (k,k)
                new_mat = task.appendsparsesymmat(
                    bar_var_dim[0],
                    [j, k, k],  # Row indices (ensuring lower triangular storage)
                    [j, j, k],  # Column indices (ensuring lower triangular storage)
                    [1.0, -2.0, 1.0]  # Coefficients: gives K_jj + K_kk - 2K_jk
                )
                syma_list.append(new_mat)

                # Calculate distance
                dist = G[j, k]
                dist_sq = dist ** 2

                if dist < epsilon:
                    # First constraint:
                    # We want: <A_jk, K> - t*d_{jk}^2 <= d_{jk}^2
                    # So the t coefficient must be -d_{jk}^2 (changed sign)
                    task.putarow(cons_counter, [0], [-dist_sq])  # Changed: coefficient now -dist_sq
                    task.putbaraij(cons_counter, 0, [new_mat], [1.0])  # <A_jk, K>
                    task.putconbound(cons_counter, mosek.boundkey.up, -inf, dist_sq)
                    cons_counter += 1

                    # Second constraint:
                    # We want: <A_jk, K> + t*d_{jk}^2 >= d_{jk}^2,
                    # i.e., t*d_{jk}^2 + <A_jk, K> >= d_{jk}^2.
                    # Hence, the t coefficient is +d_{jk}^2 and we use a lower bound.
                    task.putarow(cons_counter, [0], [dist_sq])  # Changed: coefficient now +dist_sq
                    task.putbaraij(cons_counter, 0, [new_mat], [1.0])  # <A_jk, K>
                    task.putconbound(cons_counter, mosek.boundkey.lo, dist_sq, inf)  # Lower-bound constraint
                    cons_counter += 1

                # Third constraint (for all pairs): C_2^2 * d_{jk}^2 <= K_jj + K_kk - 2K_jk
                # That is: <A_jk, K> >= C_2^2 * d_{jk}^2.
                task.putbaraij(cons_counter, 0, [new_mat], [1.0])  # <A_jk, K>
                task.putconbound(cons_counter, mosek.boundkey.lo, (coeff_c2 ** 2) * dist_sq, inf)
                cons_counter += 1

                assert cons_counter <= num_con

            assert cons_counter == num_con

            # Set the objective sense (minimize)
            task.putobjsense(mosek.objsense.minimize)

            # Optimize
            task.optimize()
            task.solutionsummary(mosek.streamtype.msg)

            # Check if solution is available
            solsta = task.getsolsta(mosek.soltype.itr)
            if solsta in [mosek.solsta.optimal]:
                # Get the solution for the PSD variable in packed format
                len_bar_var = bar_var_dim[0] * (bar_var_dim[0] + 1) // 2
                barx = [0.0] * len_bar_var
                task.getbarxj(mosek.soltype.itr, 0, barx)

                # Get the t value
                t_val = [0.0]
                task.getxx(mosek.soltype.itr, t_val)
                print(f"Optimal t value: {t_val[0]}")

                return barx
            else:
                print(f"Solution status: {solsta}")
                return None


def get_gramian(points):
    """Calculate the Gram matrix from points."""
    num_points = len(points)
    mat_g = np.empty((num_points, num_points))
    for i in range(num_points):
        for j in range(num_points):
            mat_g[i, j] = np.dot(points[i], points[j])
    return mat_g


def to_matrix(vector, matrix_size):
    """Convert a vector in packed lower triangular format to a symmetric matrix.

    MOSEK returns the matrix in packed lower triangular format.
    """
    mat = np.zeros((matrix_size, matrix_size))
    idx = 0

    for j in range(matrix_size):
        for i in range(j, matrix_size):
            mat[i, j] = vector[idx]
            if i != j:
                mat[j, i] = vector[idx]  # Mirror for symmetry
            idx += 1

    return mat


def restore_vectors(gramian, dim):
    """
    Restore vectors of the specified dimensionality from a Gram matrix using eigenvalue decomposition.
    """
    # Compute the eigen-decomposition
    eigenvalues, eigenvectors = np.linalg.eigh(gramian)
    # Sort eigenvalues (and corresponding eigenvectors) in descending order
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    # Set any small negative eigenvalues to zero (to ensure PSD)
    eigenvalues = np.maximum(eigenvalues, 0)
    # Use the top 'dim' eigenvalues and eigenvectors to reconstruct the points
    sqrt_eigenvalues = np.sqrt(eigenvalues[:dim])
    return eigenvectors[:, :dim] @ np.diag(sqrt_eigenvalues)


if __name__ == "__main__":
    pass

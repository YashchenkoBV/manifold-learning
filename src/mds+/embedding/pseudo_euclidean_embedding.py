
__author__ = 'Bogdan Iashchenko, Petr Popov'

import numpy as np


def generate_random_hyperbolic_points(dim_time: int, dim_spatial: int, n: int) -> np.ndarray:
    """
    Generates n points on a pseudo-hyperbolic manifold with dim_time time-like dimensions
    and dim_spatial space-like dimensions.

    The points satisfy the hyperboloid constraint:
    x₁² + x₂² + ... + x_p² - y₁² - y₂² - ... - y_k² = 1
    where p = dim_time and k = dim_spatial.
    """
    np.random.seed(42)  # For reproducibility
    total_dim = dim_time + dim_spatial
    points = np.zeros((n, total_dim))

    for i in range(n):
        remaining_coords = np.zeros(total_dim - 1)

        # Extra time‑like
        if dim_time > 1:
            remaining_coords[:dim_time - 1] = np.random.uniform(-0.5, 0.5, dim_time - 1)

        # Space‑like
        if dim_spatial > 0:
            remaining_coords[dim_time - 1:] = np.random.normal(0, 1.0, dim_spatial)

        points[i, 1:] = remaining_coords

        time_sum_sq = np.sum(points[i, 1:dim_time] ** 2) if dim_time > 1 else 0.0
        space_sum_sq = np.sum(points[i, dim_time:] ** 2) if dim_spatial > 0 else 0.0
        points[i, 0] = np.sqrt(1 + space_sum_sq - time_sum_sq)

    errors = verify_hyperboloid_constraint(points, dim_time, dim_spatial)
    print(f"Point generation complete. Max constraint error: {np.max(errors):.10f}")
    return points


def verify_hyperboloid_constraint(points: np.ndarray, dim_time: int, dim_spatial: int) -> np.ndarray:
    """
    Checks hyperboloid constraint and returns absolute error per point.
    """
    time_part = np.sum(points[:, :dim_time] ** 2, axis=1)
    space_part = np.sum(points[:, dim_time:] ** 2, axis=1) if dim_spatial > 0 else 0.0
    return np.abs((time_part - space_part) - 1)


def generate_random_12_metric(n: int, p_two: float = 0.5) -> np.ndarray:
    """
    Generates an n x n symmetric distance matrix with:
      - zeros on the diagonal,
      - off-diagonal entries from {1, 2}, i.i.d.
    """
    # Non-deterministic RNG (no fixed seed)
    rng = np.random.default_rng()
    distances = np.zeros((n, n), dtype=float)

    iu = np.triu_indices(n, 1)
    upper = rng.choice([1.0, 2.0], size=iu[0].shape[0], p=[1 - p_two, p_two])
    distances[iu] = upper
    distances[(iu[1], iu[0])] = upper
    return distances


def compute_coordinate_embedding(distances: np.ndarray,
                                 rmse_threshold: float = 0.03,
                                 cumsum_threshold: float = 0.95) -> tuple:
    """
    Computes an embedding from a matrix of pairwise geodesic distances.

    If d_centering=True:
        1) Build the matrix of hyperbolic "distances" as cosh(d_ij) (with scaling for stability).
        2) Apply classical double-centering to that matrix (using its elementwise square):
               B = -1/2 * J @ (C ⊙ C) @ J,  where C = cosh(D_scaled) and J = I - 11ᵀ/n
        3) Eigendecompose B and select time-/space-like dimensions from eigenvalues.
        4) Construct coordinates by scaling eigenvectors with sqrt(|λ|).

    If d_centering=False:
        * Use the Lorentzian-gram approach:
            L = -cosh(D_scaled) with diag(L) = -1, small diagonal regularization,
          then eigendecompose L and proceed likewise.

    Returns:
        (embedding, eigenvalues, dim_time)
    """
    n = distances.shape[0]
    epsilon = 1e-8

    # --------- Numerically stable cosh(D) computation (shared) --------------
    max_dist = np.max(distances)
    if max_dist > 20.0:
        scale_factor = 20.0 / max_dist
        distances_scaled = distances * scale_factor
        print(f"[scale] distances scaled by {scale_factor:.6f} (max={max_dist:.3f})")
    else:
        scale_factor = 1.0
        distances_scaled = distances

    mask_large = distances_scaled > 15.0
    cosh_distances = np.zeros_like(distances_scaled)
    cosh_distances[~mask_large] = np.cosh(distances_scaled[~mask_large])
    if np.any(mask_large):
        cosh_distances[mask_large] = np.exp(distances_scaled[mask_large]) / 2.0
        print(f"[cosh] used exp approximation for {np.sum(mask_large)} entries")

    # ------------- Build the matrix to diagonalize (branch) -----------------
    print("[branch] d_centering=False → Lorentzian Gram from -cosh(D)")
    M = -cosh_distances
    np.fill_diagonal(M, -1.0)
    # Small diagonal regularization
    M = M - np.eye(n) * epsilon

    # -------------------- Eigendecomposition --------------------------------
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(M)
    except np.linalg.LinAlgError:
        print("[eigh] failed → SVD fallback")
        U, s, Vt = np.linalg.svd(M, full_matrices=False)
        # With SVD, treat U as eigenvectors and reconstruct signed eigenvalues by Rayleigh quotient
        eigenvalues = np.array([U[:, i].T @ M @ U[:, i] for i in range(len(s))])
        eigenvectors = U

    # Sort (ascending) for consistency
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # Guard against NaN/Inf
    if np.any(~np.isfinite(eigenvalues)):
        print("[warn] NaN/Inf eigenvalues → replacing")
        eigenvalues = np.nan_to_num(eigenvalues, nan=0.0, posinf=1.0, neginf=-1.0)

    # -------------------- Signature & dimension selection -------------------
    neg_mask = eigenvalues < -epsilon
    pos_mask = eigenvalues >  epsilon
    neg_vals = eigenvalues[neg_mask]
    pos_vals = eigenvalues[pos_mask]

    print(f"[spec] negatives={len(neg_vals)}, positives={len(pos_vals)}")

    # Time-like (from negative eigenvalues, by |λ|)
    if len(neg_vals) > 0:
        sorted_neg = np.sort(np.abs(neg_vals))[::-1]
        neg_cum = np.cumsum(sorted_neg)
        neg_cum /= (neg_cum[-1] if neg_cum[-1] > 0 else 1.0)
        dim_time = int(np.sum(neg_cum <= cumsum_threshold) + 1)
        dim_time = min(dim_time, len(neg_vals))
    else:
        dim_time = 0

    # Space-like (from positive eigenvalues)
    if len(pos_vals) > 0:
        sorted_pos = np.sort(pos_vals)[::-1]
        pos_cum = np.cumsum(sorted_pos)
        pos_cum /= (pos_cum[-1] if pos_cum[-1] > 0 else 1.0)
        dim_spatial = int(np.sum(pos_cum <= cumsum_threshold) + 1)
        dim_spatial = min(dim_spatial, len(pos_vals))
    else:
        dim_spatial = 0

    print(f"[dims] time={dim_time}, spatial={dim_spatial}")

    # ------------------------- Build embedding ------------------------------
    embedding = np.zeros((n, dim_time + dim_spatial))

    if dim_time > 0:
        neg_idx_all = np.where(neg_mask)[0]
        # pick dim_time most negative by magnitude
        sel_neg = neg_idx_all[np.argsort(np.abs(eigenvalues[neg_idx_all]))[::-1][:dim_time]]
        for i, ev_idx in enumerate(sel_neg):
            embedding[:, i] = np.sqrt(np.abs(eigenvalues[ev_idx])) * eigenvectors[:, ev_idx]

    if dim_spatial > 0:
        pos_idx_all = np.where(pos_mask)[0]
        sel_pos = pos_idx_all[np.argsort(eigenvalues[pos_idx_all])[::-1][:dim_spatial]]
        for j, ev_idx in enumerate(sel_pos):
            embedding[:, dim_time + j] = np.sqrt(eigenvalues[ev_idx]) * eigenvectors[:, ev_idx]

    # Keep first time coordinate non-negative (convention) when time exists
    if dim_time > 0:
        embedding[:, 0] = np.abs(embedding[:, 0])

    print(f"[done] embedding shape={embedding.shape}")

    return embedding, eigenvalues, dim_time


def compute_pseudoeuclidean_squared_distances(points: np.ndarray, dim_time: int) -> np.ndarray:
    """
    Computes the matrix Δ = [δ_ij^2] of *signed squared* pseudo-Euclidean separations
    for a set of points with an (p,q) signature, where p = dim_time and q = d - p.

        δ_ij^2 = (x_i - x_j)^T H (x_i - x_j),
    with H = diag(+1,...,+1, -1,...,-1) (time-like coords first).

    This is suitable as input to `pseudoeuclidean_embedding`. It works with points
    produced by `generate_random_hyperbolic_points` (or any array shaped n×d) as long
    as the first `dim_time` columns correspond to time-like coordinates.

    Args:
        points   : (n × d) array of coordinates.
        dim_time : number of time-like dimensions (p), 0 ≤ p ≤ d.

    Returns:
        Δ : (n × n) symmetric matrix of signed squared separations with zero diagonal.
    """
    if points.ndim != 2:
        raise ValueError("points must be a 2D array of shape (n, d).")
    n, d = points.shape
    if not (0 <= dim_time <= d):
        raise ValueError("dim_time must satisfy 0 ≤ dim_time ≤ points.shape[1].")

    # Signature vector: +1 for time-like (first dim_time), -1 for space-like (rest)
    sig = np.empty(d, dtype=points.dtype)
    if dim_time > 0:
        sig[:dim_time] =  +1.0
    if d - dim_time > 0:
        sig[dim_time:] = -1.0

    # Helper: Gram under H, G_ij = <x_i, x_j>_H
    XH = points * sig  # elementwise column scaling implements right-multiplication by H
    G = XH @ points.T  # (n×d) @ (d×n) → (n×n)

    # Pseudo-Euclidean squared "norms": n_i = <x_i, x_i>_H
    norms = np.sum(points * XH, axis=1)  # (n,)

    # Signed squared separations: δ_ij^2 = n_i + n_j - 2 G_ij
    Delta = norms[:, None] + norms[None, :] - 2.0 * G

    # Symmetrize & enforce zero diagonal (guarding against fp drift)
    Delta = 0.5 * (Delta + Delta.T)
    np.fill_diagonal(Delta, 0.0)

    return Delta


def pseudoeuclidean_embedding(distances: np.ndarray) -> tuple:
    """
    Constructs a pseudo-Euclidean (Krein) embedding from a matrix of *signed squared*
    pairwise separations Δ = [δ_ij^2] where
        δ_ij^2 = (x_i - x_j)^T H (x_i - x_j),
    for some diagonal signature matrix H = diag(+1,...,+1, -1,...,-1).

    Pipeline (Torgerson–Gower in an indefinite setting):
        1) Symmetrize Δ and zero its diagonal.
        2) T = -1/2 * J @ Δ @ J,  J = I - 11^T / n  (double-centering).
        3) Eigendecompose T (symmetric).
        4) Coordinates: for positive eigenvalues (time-like) use sqrt(λ),
           for negative (space-like) use sqrt(|λ|), and concatenate with
           time-like columns first. The returned dim_time equals the number of
           strictly positive eigenvalues (above a small epsilon threshold).

    Returns:
        (embedding, eigenvalues, dim_time)
            embedding : (n × d) array with time-like dims first, then space-like.
            eigenvalues : full spectrum of T (ascending).
            dim_time : number of time-like dimensions inferred (count of λ > +eps).
    """
    if distances.ndim != 2 or distances.shape[0] != distances.shape[1]:
        raise ValueError("distances must be a square (n×n) matrix of signed squared separations.")

    n = distances.shape[0]
    epsilon = 1e-8

    # 1) Sanitize Δ: enforce symmetry and zero diagonal
    Delta = 0.5 * (distances + distances.T)
    np.fill_diagonal(Delta, 0.0)

    # 2) Double-centering: T = -1/2 J Δ J
    J = np.eye(n) - np.ones((n, n)) / n
    T = -0.5 * (J @ Delta @ J)

    # Numerical symmetrization (guard against fp drift)
    T = 0.5 * (T + T.T)

    # 3) Eigendecompose (symmetric)
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(T)
    except np.linalg.LinAlgError:
        # Fallback: SVD + Rayleigh quotient to recover signed eigvals
        U, s, _ = np.linalg.svd(T, full_matrices=False)
        eigenvectors = U
        eigenvalues = np.array([U[:, i].T @ T @ U[:, i] for i in range(len(s))])

    # Sort ascending for consistency
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # Guard against NaN/Inf
    if np.any(~np.isfinite(eigenvalues)):
        print("[warn] NaN/Inf eigenvalues → replacing")
        eigenvalues = np.nan_to_num(eigenvalues, nan=0.0, posinf=1.0, neginf=-1.0)

    # 4) Build coordinates by inertia split:
    pos_mask = eigenvalues >  epsilon   # time-like (H has +1)
    neg_mask = eigenvalues < -epsilon   # space-like (H has -1)

    lam_pos = eigenvalues[pos_mask]
    lam_neg = eigenvalues[neg_mask]

    V_pos = eigenvectors[:, pos_mask]
    V_neg = eigenvectors[:, neg_mask]

    # Coordinates: X_time (n×p), X_space (n×q)
    X_time  = V_pos * np.sqrt(lam_pos) if lam_pos.size else np.zeros((n, 0))
    X_space = V_neg * np.sqrt(-lam_neg) if lam_neg.size else np.zeros((n, 0))

    # Concatenate with time-like first, then space-like
    embedding = np.hstack([X_time, X_space]) if (X_time.size or X_space.size) else np.zeros((n, 0))

    dim_time = lam_pos.size
    return embedding, eigenvalues, dim_time


def calculate_rmse(original_matrix: np.ndarray, reconstructed_matrix: np.ndarray) -> float:
    """
    Calculates the Root Mean Square Error (RMSE) between two matrices.
    """
    # Calculate squared differences
    squared_diff = (original_matrix - reconstructed_matrix) ** 2

    # Calculate mean of squared differences
    mean_squared_diff = np.mean(squared_diff)

    # Calculate root of mean squared difference
    rmse = np.sqrt(mean_squared_diff)

    return rmse


def distance_matrix(points: np.ndarray, dim_time: int) -> np.ndarray:
    """
    Computes the matrix of distances between each pair of points
    in a pseudo-hyperbolic space with dim_time time-like dimensions.
    """
    n = points.shape[0]
    distances = np.zeros((n, n))

    # Split points into time and space components
    time_components = points[:, :dim_time]  # Positive metric components
    spatial_components = points[:, dim_time:]  # Negative metric components

    # Compute pairwise distances using generalized Minkowski inner product
    for i in range(n):
        for j in range(i + 1, n):
            # Calculate inner product with appropriate signature
            inner_product = 0
            # Positive components (time-like)
            for k in range(dim_time):
                inner_product += time_components[i, k] * time_components[j, k]
            # Negative components (space-like)
            for k in range(spatial_components.shape[1]):
                inner_product -= spatial_components[i, k] * spatial_components[j, k]

            # Distance is arccosh of the inner product (which should be ≥ 1)
            # Apply clamping for numerical stability
            cosh_distance = max(abs(inner_product), 1.0 + 1e-8)  # For numerical stability
            distance = np.arccosh(cosh_distance)

            # Store symmetric distances
            distances[i, j] = distances[j, i] = distance

    return distances


def visualize_embedding_projections(embedding: np.ndarray,
                                    dim_time: int,
                                    dim_spatial: int,
                                    max_plots: int = 4) -> None:
    """
    Draws up to four variance‑ranked 3‑D projections: (3,0), (2,1), (1,2), (0,3).

    * Axis labels show both index **and** causal type, e.g. “axis 4 (space)”.
    * Tick labels + axis line are coloured
         – blue  → time‑like axes
         – red   → space‑like axes
    * Point colour maps time magnitude (blue channel) and spatial radius (red channel).
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D   # noqa: F401

    n, d = embedding.shape
    eps = 1e-9

    t_idx = np.arange(dim_time)
    s_idx = np.arange(dim_time, d)

    var = embedding.var(axis=0)
    best_t = t_idx[np.argsort(-var[t_idx])] if dim_time else np.array([], dtype=int)
    best_s = s_idx[np.argsort(-var[s_idx])] if dim_spatial else np.array([], dtype=int)

    targets = [(3, 0), (2, 1), (1, 2), (0, 3)]
    plotted = 0

    for t_need, s_need in targets:
        if dim_time < t_need or dim_spatial < s_need:
            continue

        axes = np.concatenate([best_t[:t_need], best_s[:s_need]])
        pts = embedding[:, axes]

        # -------- point colours --------------------------------------------
        time_val  = pts[:, 0] if t_need else np.zeros(n)
        space_rad = np.linalg.norm(pts[:, t_need:], axis=1) if s_need else np.zeros(n)

        col = np.zeros((n, 3))
        if t_need:
            rng = np.ptp(time_val) or 1.0
            col[:, 2] = (time_val - time_val.min()) / (rng + eps)          # blue
        if s_need:
            rng = np.ptp(space_rad) or 1.0
            col[:, 0] = (space_rad - space_rad.min()) / (rng + eps)        # red
        # -------------------------------------------------------------------

        fig = plt.figure()
        ax  = fig.add_subplot(111, projection='3d')
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=col, s=12, alpha=.85)

        # ---------- axis labelling / colouring -----------------------------
        def colour_axis(axis_obj, label, is_time):
            """Colour ticks + label + 3‑D axis line."""
            axis_color = 'blue' if is_time else 'red'
            axis_obj.set_label_text(label, color=axis_color)
            axis_obj.set_tick_params(colors=axis_color)

            # The Axis3D object keeps line style info inside _axinfo
            info = getattr(axis_obj, '_axinfo', None)
            if isinstance(info, dict) and 'axisline' in info:
                info['axisline']['color'] = axis_color
            # For Matplotlib ≥ 3.8 the 3‑D axis line is a normal Line2D
            if hasattr(axis_obj, 'line'):
                axis_obj.line.set_color(axis_color)

        axis_objs = [ax.xaxis, ax.yaxis, ax.zaxis]
        for i, ao in enumerate(axis_objs):
            global_idx = axes[i]
            is_time = global_idx < dim_time
            label   = f'axis {global_idx} ({"time" if is_time else "space"})'
            colour_axis(ao, label, is_time)
        # -------------------------------------------------------------------

        ax.set_title(f'Projection {t_need}T + {s_need}S')
        plt.tight_layout()
        plt.show()

        plotted += 1
        if plotted >= max_plots:
            break


def main():
    print("Choose embedding method:")
    print("  [1] Hyperbolic (geodesic) embedding via cosh-link")
    print("  [2] Pseudo-Euclidean embedding via double-centering on signed squared separations")
    method_choice = input("Enter 1 or 2 [default: 1]: ").strip()
    use_pseudo = (method_choice == "2")

    print("\nChoose data generator:")
    print("  [1] Random hyperboloid points")
    print("  [2] Random {1,2}-valued matrix")
    gen_choice = input("Enter 1 or 2 [default: 1]: ").strip()
    use_12 = (gen_choice == "2")

    # --- Common inputs ---
    try:
        if use_12:
            # Only need n for the {1,2} generator
            n = int(input("Enter number of points n [default: 200]: ").strip() or "200")
            points = None
        else:
            # Need (p,q) and n to generate hyperboloid points
            dim_time = int(input("Enter number of time-like dims p [default: 1]: ").strip() or "1")
            dim_spatial = int(input("Enter number of space-like dims q [default: 2]: ").strip() or "2")
            n = int(input("Enter number of points n [default: 200]: ").strip() or "200")
    except ValueError:
        raise ValueError("Invalid integer provided for p, q, or n.")

    # --- Data generation ---
    if use_12:
        print("\n[gen] Random {1,2}-valued matrix")
        distances12 = generate_random_12_metric(n)
        if not use_pseudo:
            # Method 1 expects a geodesic D
            original_observable = distances12
            points = None
        else:
            # Method 2 expects Δ of *signed* squares; we have only nonnegative d.
            # We will *assume* Δ = d^2 with all-positive signature, which cannot
            # reveal time-like dimensions (purely a stress-test of the algebra).
            print("[note] For pseudo-Euclidean method with {1,2} input: treating Δ = d^2 (unsigned).")
            Delta = distances12 ** 2
            original_observable = Delta
            points = None
    else:
        print("\n[gen] Random hyperboloid points")
        points = generate_random_hyperbolic_points(dim_time=dim_time, dim_spatial=dim_spatial, n=n)
        constraint_err = verify_hyperboloid_constraint(points, dim_time, dim_spatial)
        print(f"Hyperboloid constraint |x_time|^2 - |x_space|^2 = 1 (mean abs error): {np.mean(constraint_err):.3e}")

        if not use_pseudo:
            # Method 1: build geodesic distance matrix D from points
            original_observable = distance_matrix(points, dim_time=dim_time)
        else:
            # Method 2: build Δ = signed squared separations from points (requires true p)
            original_observable = compute_pseudoeuclidean_squared_distances(points, dim_time=dim_time)

    # --- Run selected pipeline ---
    if not use_pseudo:
        print("\n[Method 1] Hyperbolic (geodesic) embedding via cosh-link")
        embedding, eigenvalues, new_dim_time = compute_coordinate_embedding(original_observable)
        print(f"Inferred signature: time-like dims = {new_dim_time}, space-like dims = {embedding.shape[1] - new_dim_time}")

        # Reconstruct geodesic distances from the embedding and score
        reconstructed = distance_matrix(embedding, dim_time=new_dim_time)
        rmse = calculate_rmse(original_observable, reconstructed)
        print(f"RMSE between original and reconstructed geodesic distances: {rmse:.6f}")

        visualize_embedding_projections(
            embedding,
            dim_time=new_dim_time,
            dim_spatial=embedding.shape[1] - new_dim_time
        )
        return points, original_observable, embedding

    else:
        print("\n[Method 2] Pseudo-Euclidean embedding via double-centering on signed squared separations")
        embedding, eigenvalues, new_dim_time = pseudoeuclidean_embedding(original_observable)
        print(f"Inferred signature (from inertia of T): time-like dims = {new_dim_time}, space-like dims = {embedding.shape[1] - new_dim_time}")

        # Rebuild Δ from the recovered embedding to score fidelity in the same observable
        Delta_hat = compute_pseudoeuclidean_squared_distances(embedding, dim_time=new_dim_time)
        rmse = calculate_rmse(original_observable, Delta_hat)
        print(f"RMSE between original and reconstructed signed squared separations: {rmse:.6f}")

        visualize_embedding_projections(
            embedding,
            dim_time=new_dim_time,
            dim_spatial=embedding.shape[1] - new_dim_time
        )
        return points, original_observable, embedding


if __name__ == "__main__":
    points, distances, embedding = main()
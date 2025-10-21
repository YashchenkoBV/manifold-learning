# pseuc_benchmark.py  (updated: only hyperboloid generator; top-left indexing; NaN-safe)
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

from ..embedding.pseudo_euclidean_embedding import (
    generate_random_hyperbolic_points,
    verify_hyperboloid_constraint,
    compute_pseudoeuclidean_squared_distances,
    pseudoeuclidean_embedding,
)

# ----------------------------- utilities ------------------------------------

def _triangle_centroid(pts):
    x = sum(p[0] for p in pts) / 3.0
    y = sum(p[1] for p in pts) / 3.0
    return x, y

def repair_hyperboloid_points_inplace(points: np.ndarray, p: int) -> None:
    """
    Make the generated points NaN-safe for large p with small q.
    Scales the time-like coordinates (except the first) so that the
    first coordinate's radicand is positive, then re-computes x0
    to exactly satisfy |x_time|^2 - |x_space|^2 = 1.
    """
    n, d = points.shape
    q = d - p
    if p <= 0:
        raise ValueError("p must be >= 1")

    # Split (first coordinate is time-like index 0)
    time_rest = points[:, 1:p] if p > 1 else np.zeros((n, 0), dtype=points.dtype)
    space = points[:, p:] if q > 0 else np.zeros((n, 0), dtype=points.dtype)

    # Current radicand r = 1 + ||space||^2 - ||time_rest||^2
    s2 = np.sum(space * space, axis=1)
    t2 = np.sum(time_rest * time_rest, axis=1)
    r = 1.0 + s2 - t2

    bad = ~np.isfinite(r) | (r <= 0)
    if np.any(bad) and p > 1:
        # Scale time_rest for the "bad" rows so that t2_new < 1 + s2
        idx = np.where(bad)[0]
        tnorm = np.sqrt(np.sum(time_rest[idx] * time_rest[idx], axis=1))
        # Avoid division by zero; if norm is zero, nothing to scale
        scale = np.ones_like(tnorm)
        nonzero = tnorm > 0
        # target_t2 = (1 + s2) * 0.95  → margin so r > 0
        target_t2 = (1.0 + s2[idx]) * 0.95
        scale[nonzero] = np.minimum(1.0, np.sqrt(target_t2[nonzero]) / tnorm[nonzero])
        time_rest[idx] *= scale[:, None]
        points[:, 1:p] = time_rest

        # Recompute after scaling
        t2 = np.sum(time_rest * time_rest, axis=1)
        r = 1.0 + s2 - t2

    # Now recompute x0 from r (clamp tiny negatives due to fp)
    r = np.maximum(r, 1e-12)
    points[:, 0] = np.sqrt(r)

def plot_signature_grid(guess_time, guess_space, title="Pseudo-Euclidean Dimension Estimation (Δ)"):
    """
    Draws a 10×10 grid (or PxQ) of small squares. Indexing starts at the
    UPPER LEFT corner:
      - Columns (left→right) are spatial dims q = 1..Q
      - Rows    (top→down)   are time    dims p = 1..P
    Each small square is split by the top-left→bottom-right diagonal:
      - UPPER triangle : space-like guess (q̂), painted green if q̂ == column index
      - LOWER triangle : time-like  guess (p̂), painted green if p̂ == row index
    """
    P, Q = guess_time.shape
    fig, ax = plt.subplots(figsize=(10, 10))

    # We place row 0 at the TOP by inverting y after drawing
    for i in range(P):           # row index → true p = i+1 (top → down)
        for j in range(Q):       # col index → true q = j+1 (left → right)
            x0, y0 = j, i
            x1, y1 = j + 1, i + 1

            # UPPER triangle (above main diagonal): space-like guess
            tri_space = [(x0, y0), (x1, y0), (x1, y1)]
            color_space = (0.25, 0.68, 0.36, 1.0) if guess_space[i, j] == (j + 1) else (0.85, 0.2, 0.2, 1.0)
            ax.add_patch(Polygon(tri_space, closed=True, facecolor=color_space, edgecolor='black', linewidth=0.6))
            cx, cy = _triangle_centroid(tri_space)
            ax.text(cx, cy, str(int(guess_space[i, j])), ha='center', va='center', fontsize=9, color='white', weight='bold')

            # LOWER triangle (below main diagonal): time-like guess
            tri_time = [(x0, y0), (x0, y1), (x1, y1)]
            color_time = (0.25, 0.68, 0.36, 1.0) if guess_time[i, j] == (i + 1) else (0.85, 0.2, 0.2, 1.0)
            ax.add_patch(Polygon(tri_time, closed=True, facecolor=color_time, edgecolor='black', linewidth=0.6))
            cx, cy = _triangle_centroid(tri_time)
            ax.text(cx, cy, str(int(guess_time[i, j])), ha='center', va='center', fontsize=9, color='white', weight='bold')

            # Cell border
            ax.add_patch(Rectangle((x0, y0), 1, 1, fill=False, edgecolor='black', linewidth=0.7))

    # Axes, ticks, labels
    ax.set_xlim(0, Q)
    ax.set_ylim(0, P)
    ax.invert_yaxis()  # put (0,0) at upper-left
    ax.set_aspect('equal')
    ax.set_xticks(np.arange(Q) + 0.5)
    ax.set_yticks(np.arange(P) + 0.5)
    ax.set_xticklabels([str(j) for j in range(1, Q + 1)])
    ax.set_yticklabels([str(i) for i in range(1, P + 1)])
    ax.set_xlabel("Spatial Dimensions (q)  —  left → right")
    ax.set_ylabel("Time Dimensions (p)  —  up → down")
    ax.set_title(title)

    # Legend
    good = Rectangle((0, 0), 1, 1, facecolor=(0.25, 0.68, 0.36, 1.0), edgecolor='black')
    bad  = Rectangle((0, 0), 1, 1, facecolor=(0.85, 0.2, 0.2, 1.0), edgecolor='black')
    ax.legend([good, bad], ["Correct Dimension", "Incorrect Dimension"], loc='upper right', frameon=True)

    plt.tight_layout()
    plt.show()

# ------------------------------ core benchmark ------------------------------

def benchmark_pseudoeuclidean_only(p_max=10, q_max=10, n_points=1000, seed=0):
    """
    Suite: True points from hyperboloid with (p,q) for p,q in 1..10.
      - Generates points.
      - Repairs any NaNs / invalid radicands and re-enforces the constraint.
      - Builds Δ (signed squared separations), embeds, and reads off (p̂,q̂).
      - Plots the 10×10 triangular grid with the requested indexing.

    Returns:
        dict with arrays 'guess_time', 'guess_space'.
    """
    rng = np.random.default_rng(seed)
    guess_time  = np.zeros((p_max, q_max), dtype=int)
    guess_space = np.zeros((p_max, q_max), dtype=int)

    print("\n[Suite] Random hyperboloid points → Δ (signed squares) → embedding")
    for p in range(1, p_max + 1):
        for q in range(1, q_max + 1):
            print(f"  (p={p}, q={q}) ...", end="", flush=True)

            # Generate and repair if necessary
            points = generate_random_hyperbolic_points(dim_time=p, dim_spatial=q, n=n_points)
            # Repair NaNs / invalid radicands, then recompute x0 to enforce the constraint
            repair_hyperboloid_points_inplace(points, p)

            # Constraint diagnostics
            cons_err = verify_hyperboloid_constraint(points, dim_time=p, dim_spatial=q)
            max_err = float(np.nanmax(np.abs(cons_err))) if cons_err.size else 0.0
            if not np.isfinite(max_err):
                max_err = np.nan
            print(f"Point generation complete. Max constraint error: {max_err:.10f}")

            # Build Δ and embed
            Delta = compute_pseudoeuclidean_squared_distances(points, dim_time=p)
            embedding, eigenvalues, p_hat = pseudoeuclidean_embedding(Delta)
            q_hat = embedding.shape[1] - p_hat

            guess_time[p - 1, q - 1]  = p_hat
            guess_space[p - 1, q - 1] = q_hat
            print(f" inferred (p̂={p_hat}, q̂={q_hat})")

    plot_signature_grid(
        guess_time, guess_space,
        title="Pseudo-Euclidean Dimension Estimation from Hyperboloid Points (Δ signed)"
    )

    return {"guess_time": guess_time, "guess_space": guess_space}

# ---------------------------------- script ----------------------------------

if __name__ == "__main__":
    # p,q in 1..10, n=1000 as requested
    benchmark_pseudoeuclidean_only(p_max=10, q_max=10, n_points=1000, seed=0)

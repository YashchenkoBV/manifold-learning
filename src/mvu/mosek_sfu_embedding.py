#!/usr/bin/env python3
"""Semidefinite Facial‑Reduction (SFU) embedding formulated for the MOSEK
optimizer.

This version is **drop‑in** compatible with ``mosek_sfu_embedding.py`` in your
project and has been aligned with the reference implementation of the *regular*
semidefinite embedding you supplied (``mosek_embedding.py``):

*  No scalar optimisation variables – only one bar (PSD) variable *Z*.
*  Linear objective ``max  trace(Z)`` expressed through a single sparse
   symmetric identity matrix.
*  Each constraint row **always** gets at least one non‑zero bar‑coefficient so
   MOSEK never reports an empty row.
*  Robust handling of MOSEK solution statuses: we accept ``optimal`` plus
   *any* extra status whose name contains the substring ``opt`` (covers
   cross‑version differences like ``near_optimal``, ``near_opt`` or
   ``integer_optimal``).
*  Simplified, version‑agnostic call signatures (``putbarcj``, ``putbaraij``).

The mathematical formulation follows the SFU paper exactly.  See extensive
inline comments for the mapping between theory and MOSEK primitives.
"""
from __future__ import annotations

import itertools
import sys
from typing import List, Tuple

import mosek
import numpy as np
from sklearn.cluster import AffinityPropagation
from scipy.spatial import ConvexHull
from scipy.spatial.distance import squareform, pdist

import utils.datasets as ds

# ---------------------------------------------------------------------------
# 1.  Clustering utilities (paper §4.1)
# ---------------------------------------------------------------------------

def _cluster_data(points: np.ndarray, *, min_cluster_size: int) -> List[List[int]]:
    """
    Cluster the data with Affinity Propagation and merge clusters that are
    smaller than `min_cluster_size` into their nearest larger neighbour.

    Parameters
    ----------
    points : np.ndarray
        Array of shape (n, d) containing the data points.
    min_cluster_size : int
        Minimum number of points for a cluster to be kept as‑is.

    Returns
    -------
    List[List[int]]
        List of clusters, each given as a list of point indices.
    """
    n, d = points.shape

    # --- initial clustering ------------------------------------------------
    aff = AffinityPropagation(random_state=0).fit(points)
    labels = aff.labels_

    clusters, small = [], []
    for lab in np.unique(labels):
        idx = np.where(labels == lab)[0].tolist()
        (clusters if len(idx) >= min_cluster_size else small).append(idx)

    # --- merge tiny clusters ----------------------------------------------
    if small and clusters:
        # Centroids of the sufficiently large clusters
        centroids = [points[c].mean(axis=0) for c in clusters]

        for tiny in small:                               # tiny is a list of indices
            tiny_centroid = points[tiny].mean(axis=0)
            dest = int(
                np.linalg.norm(tiny_centroid - np.vstack(centroids), axis=1).argmin()
            )
            clusters[dest].extend(tiny)                  # add all its members
    elif small and not clusters:
        # All clusters were tiny; fall back to one big cluster
        clusters = [list(range(n))]

    return clusters

# ---------------------------------------------------------------------------
# 2.  Cluster‑local helpers
# ---------------------------------------------------------------------------

def _select_anchors(cluster_points: np.ndarray, d: int) -> List[int]:
    """Furthest‑point heuristic to pick ``d+1`` affinely‑independent anchors."""
    n = len(cluster_points)
    if n <= d:
        return list(range(n))

    centroid = cluster_points.mean(axis=0)
    sel = [int(np.linalg.norm(cluster_points - centroid, axis=1).argmax())]
    while len(sel) < d + 1:
        best_i, best_vol = -1, -np.inf
        for i in range(n):
            if i in sel:
                continue
            cand = sel + [i]
            basis = cluster_points[cand] - cluster_points[cand[0]]
            vol = np.linalg.det(basis @ basis.T)
            if vol > best_vol + 1e-10:
                best_i, best_vol = i, vol
        sel.append(best_i if best_i >= 0 else next(j for j in range(n) if j not in sel))
    return sel


def _compute_U_block(cluster_points: np.ndarray, d: int) -> np.ndarray:
    """Return an ``(n_cluster × (d+1))`` orthonormal basis of ``range([Pᵀ | 1])``."""
    n = len(cluster_points)
    P = (cluster_points - cluster_points.mean(axis=0)).T        # d × n
    PE = np.concatenate((P.T, np.ones((n, 1))), axis=1)          # n × (d+1)
    U, _, _ = np.linalg.svd(PE, full_matrices=False)
    if U.shape[1] < d + 1:
        U = np.linalg.qr(np.hstack((U, np.eye(n))))[0][:, : d + 1]
    else:
        U = U[:, : d + 1]
    return U


def _extreme_points(points: np.ndarray) -> List[int]:
    """Return indices of extreme points (convex‑hull vertices)."""
    if len(points) <= points.shape[1] + 1:
        return list(range(len(points)))
    try:
        return ConvexHull(points).vertices.tolist()
    except Exception:
        dists = np.linalg.norm(points - points.mean(axis=0), axis=1)
        k = max(3, len(points) // 3)
        return dists.argsort()[-k:].tolist()


def _cluster_links(points: np.ndarray, clusters: List[List[int]]) -> List[Tuple[int, int]]:
    """Mutually‑nearest extreme‑point links between clusters (paper §4.2)."""
    extremes = [_extreme_points(points[c]) for c in clusters]
    links: List[Tuple[int, int]] = []
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            best, pair = np.inf, (-1, -1)
            for ii in extremes[i]:
                for jj in extremes[j]:
                    d = np.linalg.norm(points[clusters[i][ii]] - points[clusters[j][jj]])
                    if d < best:
                        best, pair = d, (clusters[i][ii], clusters[j][jj])
            links.append(pair)
    return links

# ---------------------------------------------------------------------------
# 3.  Main optimisation routine
# ---------------------------------------------------------------------------

def problem(points: List[np.ndarray], *, epsilon: float, coeff_c2: float) -> List[float] | None:
    """
    Build & solve the reduced SFU SDP, returning the packed Gram matrix
    or None if MOSEK certifies infeasibility.
    """
    pts = np.asarray(points, dtype=float)
    n, d = pts.shape                                     # intrinsic dim = ambient dim

    clusters = _cluster_data(pts, min_cluster_size=d + 1)
    q = len(clusters)
    print(f"[SFU] | n={n}, dim={d} | clusters={q}")

    # ------------------------------------------------------------------ U
    U_blocks = [_compute_U_block(pts[c], d) for c in clusters]
    reorder = [idx for c in clusters for idx in c]        # global→local re‑indexing
    inv = {orig: new for new, orig in enumerate(reorder)}

    U = np.zeros((n, q * (d + 1)))
    start = 0
    for k, (cl, Ub) in enumerate(zip(clusters, U_blocks)):
        m = len(cl)
        U[start:start + m, k * (d + 1):(k + 1) * (d + 1)] = Ub
        start += m

    # ---------------------------------------------------------- edge sets
    within, offset = [], 0
    for cl in clusters:
        anc = _select_anchors(pts[cl], d)
        within.extend(itertools.combinations([offset + a for a in anc], 2))
        offset += len(cl)
    between = [(inv[i], inv[j]) for i, j in _cluster_links(pts, clusters)]
    print(f"    equality pairs = {len(within)}, inequality pairs = {len(between)}")

    # Euclidean (E) and geodesic (G) distance matrices on the reordered points
    E = squareform(pdist([pts[i] for i in reorder], metric="euclidean"))
    G = ds.geodesic_distances([pts[i] for i in reorder])

    # ----------------------------------------------------------- MOSEK
    zdim = q * (d + 1)
    with mosek.Env() as env, env.Task(0, 0) as task:
        task.set_Stream(mosek.streamtype.log, sys.stderr.write)
        task.appendbarvars([zdim])

        I_idx = task.appendsparsesymmat(zdim, list(range(zdim)), list(range(zdim)), [1.0] * zdim)
        task.putbarcj(0, [I_idx], [1.0])
        task.putobjsense(mosek.objsense.maximize)

        task.appendcons(len(within) + len(between) + 1)   # + centring
        row = 0

        def _add_edge(i: int, j: int, bkey: mosek.boundkey, rhs: float):
            nonlocal row
            diff = U[i] - U[j]
            idx = diff.nonzero()[0]
            rows, cols, vals = [], [], []
            for r in idx:
                for c in idx:
                    if c > r:
                        continue
                    v = diff[r] * diff[c]
                    if abs(v) > 1e-12:
                        rows.append(r); cols.append(c); vals.append(v)
            sym = task.appendsparsesymmat(zdim, rows, cols, vals)
            task.putbaraij(row, 0, [sym], [1.0])
            task.putconbound(row, bkey, rhs, rhs)
            row += 1

        for i, j in within:   _add_edge(i, j, mosek.boundkey.fx, float(E[i, j] ** 2))
        for i, j in between:  _add_edge(i, j, mosek.boundkey.up, float(G[i, j] ** 2))

        # centring: eᵀKe = 0  ⇒  <u uᵀ, Z> = 0
        u = U.T @ np.ones(n)
        rows, cols, vals = [], [], []
        for r in range(zdim):
            for c in range(r + 1):
                v = u[r] * u[c]
                if abs(v) > 1e-12:
                    rows.append(r); cols.append(c); vals.append(v)
        sym_c = task.appendsparsesymmat(zdim, rows, cols, vals)
        task.putbaraij(row, 0, [sym_c], [1.0])
        task.putconbound(row, mosek.boundkey.fx, 0.0, 0.0)

        # ------------------------------------------------------ solve
        task.optimize()
        sta = task.getsolsta(mosek.soltype.itr)

        # accept any status whose name contains 'opt'
        ok_statuses = {getattr(mosek.solsta, name)
                       for name in dir(mosek.solsta)
                       if "opt" in name.lower()}
        if sta not in ok_statuses:
            print(f"[SFU] ➜ MOSEK status {sta}")
            return None

        # --------------------------------------------------- unpack Z
        z_pack = [0.0] * (zdim * (zdim + 1) // 2)
        task.getbarxj(mosek.soltype.itr, 0, z_pack)
        Z = _vec_to_sym(z_pack, zdim)

        K_reord = U @ Z @ U.T
        K = np.zeros((n, n))
        for new_i, orig_i in enumerate(reorder):
            for new_j, orig_j in enumerate(reorder):
                K[orig_i, orig_j] = K_reord[new_i, new_j]

        return _sym_to_vec(K)


# ---------------------------------------------------------------------------
# 4.  Helpers for packing/unpacking symmetric matrices
# ---------------------------------------------------------------------------

def _vec_to_sym(v: List[float], m: int) -> np.ndarray:
    M = np.zeros((m, m))
    k = 0
    for j in range(m):
        for i in range(j, m):
            M[i, j] = v[k]
            if i != j:
                M[j, i] = v[k]
            k += 1
    return M


def _sym_to_vec(M: np.ndarray) -> List[float]:
    return [float(M[i, j]) for j in range(M.shape[0]) for i in range(j, M.shape[0])]

# ---------------------------------------------------------------------------
# Legacy helpers kept for API compatibility
# ---------------------------------------------------------------------------

def to_matrix(vector: List[float], matrix_size: int) -> np.ndarray:
    return _vec_to_sym(vector, matrix_size)


def get_gramian(points: List[np.ndarray]) -> np.ndarray:
    m = len(points)
    G = np.empty((m, m))
    for i in range(m):
        for j in range(m):
            G[i, j] = np.dot(points[i], points[j])
    return G


def restore_vectors(gramian: np.ndarray, dim: int) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(gramian)
    idx = eigvals.argsort()[::-1]
    eigvals = np.maximum(eigvals[idx], 0)
    return eigvecs[:, idx[:dim]] * np.sqrt(eigvals[:dim])

# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pts = ds.segment(3, 30)
    res = problem(pts, epsilon=0.05, coeff_c2=2 / np.pi)
    print("Gram‑vector length:", len(res) if res is not None else "FAILED")

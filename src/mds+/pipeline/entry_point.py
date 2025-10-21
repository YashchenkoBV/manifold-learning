"""Process .fasta file with genomic sequences and visualize the result in chosen space"""

import sys
import os
import argparse
import itertools
import mplcursors
from pathlib import Path
import time

import numpy as np
import matplotlib.pyplot as plt
from demo_distances import iterate_sequences, calculate_pairwise_distances

# Switch working dir to script directory
current_dir = Path(__file__).resolve().parent
os.chdir(current_dir)

# Make mds+ folder importable so embedding modules can import evaluation
mds_root = current_dir.parent
sys.path.insert(0, str(mds_root))

# Dynamically load embedding modules from ../embedding
import importlib.util


def load_module(name, filepath):
    spec = importlib.util.spec_from_file_location(name, str(filepath))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


embed_dir = mds_root / 'embedding'

# Load embedding implementations
eu = load_module('euclidean_embedding', embed_dir / 'euclidean_embedding.py')
he = load_module('hyperbolic_embedding', embed_dir / 'hyperbolic_embedding.py')
se = load_module('spherical_embedding', embed_dir / 'spherical_embedding.py')


def calculate_hamming_matrix(sequences):
    """Compute Hamming distance matrix, padding sequences to equal length with gaps."""
    n = len(sequences)
    max_len = max(len(seq) for seq in sequences)
    padded = [seq.ljust(max_len, '-') for seq in sequences]
    matrix = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            dist = sum(a != b for a, b in zip(padded[i], padded[j]))
            matrix[i, j] = matrix[j, i] = dist
    return matrix


def parse_args():
    parser = argparse.ArgumentParser(description='DNA Sequence Embedding Pipeline')
    parser.add_argument('fasta_file', help='Path to gzipped FASTA file (.fa.gz)')
    parser.add_argument('-n', '--num-sequences', type=int, default=None,
                        help='Read only the first N sequences (default: all)')
    parser.add_argument('-o', '--output', help='Prefix for output files')
    parser.add_argument('--distance', choices=['levenshtein', 'hamming'], default='levenshtein',
                        help='Distance metric to use (default: levenshtein)')
    parser.add_argument('--embedding', choices=['euclidean', 'spherical', 'hyperbolic'], default='hyperbolic',
                        help='Embedding model to use (default: hyperbolic)')
    parser.add_argument('--dim', type=int, default=3,
                        help='Target dimensionality for embedding (default: 3)')
    parser.add_argument('--no-visualization', action='store_true',
                        help='Disable plotting of results')
    parser.add_argument('--precalc', metavar='FILE',
                        help='Path to precomputed distance matrix CSV')

    return parser.parse_args()


def compute_distance_matrix(sequences, method):
    """Compute full distance matrix given list of sequences and method."""
    n = len(sequences)
    matrix = np.zeros((n, n), dtype=int)
    if method == 'levenshtein':
        flat = list(calculate_pairwise_distances(sequences))
        idx = 0
        for i in range(n):
            for j in range(i + 1, n):
                matrix[i, j] = matrix[j, i] = flat[idx]
                idx += 1
    else:  # hamming
        matrix = calculate_hamming_matrix(sequences)
    return matrix


def embed_distances(matrix: np.ndarray, model: str, dim: int) -> np.ndarray:
    """
    Embed a distance matrix into dim dimensions under the given model.
      - euclidean: MDS via eigen-decomposition on squared distances
      - hyperbolic: SVD on raw distances (internally scaled & cosh’d), then Poincaré projection
      - spherical: pivoted Cholesky on cos(distances) → slice to dim
    """
    if model == 'euclidean':
        # Tell MDS to use eigendecomposition, not cholesky
        embedding = eu.compute_coordinate_embedding(
            squared_distances=matrix ** 2,
            dim=dim,
            apply_cholesky=0
        )  # :contentReference[oaicite:0]{index=0}:contentReference[oaicite:1]{index=1}

    elif model == 'hyperbolic':
        # Hand off raw distances; compute_coordinate_embedding will scale & cosh safely
        coords = he.compute_coordinate_embedding(matrix, dim)
        embedding = he.convert_to_poincare(
            coords)  # :contentReference[oaicite:2]{index=2}:contentReference[oaicite:3]{index=3}

    elif model == 'spherical':
        # Compute on cos(θ) and take first dim columns
        L = se.compute_coordinate_embedding(np.cos(matrix), dim)
        embedding = L[:, :dim]  # :contentReference[oaicite:4]{index=4}:contentReference[oaicite:5]{index=5}

    else:
        raise ValueError(f"Unknown embedding model: {model!r}")

    return embedding


def plot_embedding(embedding: np.ndarray, names: list[str], model: str, dim: int,
                   output_prefix: str | None = None) -> None:
    """
    3D scatter of embeddings with hover‐labels showing sequence names/indices.
    Models supported: 'euclidean', 'hyperbolic', 'spherical'.
    """
    if dim != 3:
        raise ValueError("plot_embedding only supports 3D plotting.")

    # Prepare output directory if needed
    def ensure_outdir():
        if output_prefix:
            outdir = (
                    Path(__file__).parent
                    / '..' / '..' / '..'
                    / 'pipeline_results'
                    / f"{output_prefix}_results"
            )
            outdir.mkdir(parents=True, exist_ok=True)
            return outdir
        return None

    # Figure setup
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection='3d')

    X = embedding.copy()
    norms = np.linalg.norm(X, axis=1)

    if model == 'euclidean':
        # Normalize into unit ball
        max_n = norms.max()
        if max_n > 0:
            X /= (max_n * 1.01)
            norms = np.linalg.norm(X, axis=1)
        sc = ax.scatter(
            X[:, 0], X[:, 1], X[:, 2],
            c=norms, cmap=plt.cm.Spectral,
            s=50, alpha=0.7
        )
        ax.set_title('Euclidean Embedding (3D, normalized)')
        plt.colorbar(sc, ax=ax, pad=0.1, label='Normalized norm')

    elif model == 'hyperbolic':
        # Clamp to Poincaré ball
        max_n = norms.max()
        if max_n >= 1.0:
            X /= (max_n * 1.01)
            norms = np.linalg.norm(X, axis=1)
        # Draw unit ball wireframe
        u = np.linspace(0, 2 * np.pi, 40)
        v = np.linspace(0, np.pi, 20)
        sx = np.outer(np.cos(u), np.sin(v))
        sy = np.outer(np.sin(u), np.sin(v))
        sz = np.outer(np.ones_like(u), np.cos(v))
        ax.plot_wireframe(sx, sy, sz, color='gray', alpha=0.2)
        sc = ax.scatter(
            X[:, 0], X[:, 1], X[:, 2],
            c=norms, cmap=plt.cm.Spectral,
            s=50, alpha=0.7
        )
        ax.set_title('Hyperbolic Embedding (Poincaré Ball)')
        plt.colorbar(sc, ax=ax, pad=0.1, label='Poincaré radius')

    else:  # spherical
        # Project onto unit sphere
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        # Draw unit sphere wireframe
        u = np.linspace(0, 2 * np.pi, 40)
        v = np.linspace(0, np.pi, 20)
        sx = np.outer(np.cos(u), np.sin(v))
        sy = np.outer(np.sin(u), np.sin(v))
        sz = np.outer(np.ones_like(u), np.cos(v))
        ax.plot_wireframe(sx, sy, sz, color='gray', alpha=0.2)
        # Compute spherical coordinates
        theta = np.arccos(X[:, 2])  # colatitude
        phi = np.arctan2(X[:, 1], X[:, 0])  # longitude
        # Color by longitude φ
        sc = ax.scatter(
            X[:, 0], X[:, 1], X[:, 2],
            c=phi, cmap=plt.cm.Spectral,
            s=50, alpha=0.8
        )
        ax.set_title('Spherical Embedding (Unit Sphere)')
        plt.colorbar(sc, ax=ax, pad=0.1, label='Longitude φ (radians)')

    # Common 3D formatting
    ax.set_box_aspect([1, 1, 1])
    if model != 'euclidean':
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)

    # Add hover labels with mplcursors
    cursor = mplcursors.cursor(sc, hover=True)

    @cursor.connect("add")
    def on_add(sel):
        idx = sel.index
        sel.annotation.set_text(f"{names[idx]}")

    plt.show()

    # Save figure if requested
    outdir = ensure_outdir()
    if outdir:
        out_path = outdir / f"{output_prefix}_{model}_3d.png"
        fig.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved plot: {out_path}")


def main():
    args = parse_args()
    fasta_path = Path(args.fasta_file)
    if not fasta_path.exists():
        print(f"Error: {args.fasta_file} not found", file=sys.stderr)
        return 1

    records = list(itertools.islice(
        iterate_sequences(args.fasta_file),
        args.num_sequences or None
    ))
    names = [rid for (rid, _) in records]
    seqs = [seq for (_, seq) in records]
    if len(seqs) < 2:
        print("Error: At least two sequences are required.", file=sys.stderr)
        return 1

    if args.precalc:
        print(f"Loading precomputed distance list from {args.precalc}...")
        flat = np.loadtxt(args.precalc, delimiter=" ", dtype=int)
        n = args.num_sequences
        expected = n * (n - 1) // 2
        if flat.size != expected:
            raise ValueError(f"Expected {expected} distances, got {flat.size}")
        matrix = np.zeros((n, n), dtype=int)
        idx = 0
        for i in range(n):
            for j in range(i + 1, n):
                matrix[i, j] = matrix[j, i] = flat[idx]
                idx += 1
    else:
        print(f"Computing {args.distance} distances for {args.num_sequences} sequences...")
        start = time.time()
        matrix = compute_distance_matrix(seqs, args.distance)
        elapsed = time.time() - start
        print(f"Wrote {args.num_sequences}×{args.num_sequences} upper-triangular distances in {elapsed:.2f}s")

    print(f"Embedding using {args.embedding} model into {args.dim} dimensions...")
    embedding = embed_distances(matrix, args.embedding, args.dim)

    if not args.no_visualization:
        plot_embedding(embedding, names, args.embedding, args.dim, args.output)

    if args.output:
        # build results directory: ../../../pipeline_results/[output]_results/
        results_dir = (Path(__file__).parent
                       / '..' / '..' / '..'
                       / 'pipeline_results'
                       / f"{args.output}_results")
        results_dir.mkdir(parents=True, exist_ok=True)

        # save CSVs into that folder
        np.savetxt(results_dir / f"{args.output}_distance_matrix.csv",
                   matrix, delimiter=",", fmt="%d")
        np.savetxt(results_dir / f"{args.output}_embedding.csv",
                   embedding, delimiter=",")
        print(f"Saved distance matrix and embedding in {results_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

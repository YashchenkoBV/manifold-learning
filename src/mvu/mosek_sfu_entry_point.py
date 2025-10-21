#!/usr/bin/env python3

from __future__ import annotations

import sys
import time
import importlib
import pathlib
from typing import Tuple, List

import numpy as np
import json
from sklearn.datasets import make_swiss_roll
import mosek_sfu_embedding as optim_test  # Use the SFU implementation
import utils.datasets as ds

_THIS_DIR = pathlib.Path(__file__).resolve().parent
_SRC_ROOT = _THIS_DIR.parent / "src"
sys.path.insert(0, str(_SRC_ROOT))


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def rmse(a: np.ndarray, b: np.ndarray) -> float:
    """Root-mean-square error between two arrays of identical shape."""
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _solve_and_evaluate(points: List[np.ndarray], *, epsilon: float, colors=None) -> Tuple[float, float]:
    """Run the optimisation, visualize original vs restored, and return (rmse, solve_time_seconds)."""
    reference_gram = optim_test.get_gramian(points)

    t0 = time.perf_counter()
    barx = optim_test.problem(points, epsilon=epsilon, coeff_c2=2 / np.pi)
    t1 = time.perf_counter()

    if barx is None:
        raise RuntimeError("Solver failed to produce a solution.")

    gram = optim_test.to_matrix(barx, len(points))
    err = rmse(reference_gram, gram)

    # assign one color per point (by index) for consistent coloring
    if colors is None:
        colors = list(range(len(points)))

    print("Original points:")
    ds.visualize_3d_points(points, colors=colors)

    restored = optim_test.restore_vectors(gram, len(points[0]))
    print("Restored points:")
    ds.visualize_3d_points(restored, colors=colors)

    return err, t1 - t0


# ---------------------------------------------------------------------------
# Generating figures
# ---------------------------------------------------------------------------

def demo_segment(num_points: int = 100):
    """Benchmark a 1D segment embedded in ℝ³."""
    points = ds.segment(3, num_points)
    err, elapsed = _solve_and_evaluate(points, epsilon=0.05)
    print(f"Segment | n={num_points:3d} | RMSE={err:.6f} | solve time={elapsed:.3f} s")
    return err, elapsed


def demo_sphere(num_r: int = 11, num_phi: int = 11):
    """Benchmark points distributed on the unit sphere."""
    points = ds.sphere(num_r, num_phi)
    err, elapsed = _solve_and_evaluate(points, epsilon=0.5)
    print(f"Sphere  | n={len(points):3d} | RMSE={err:.6f} | solve time={elapsed:.3f} s")
    return err, elapsed


def demo_swissroll(num_points: int = 100):
    """Benchmark the Swiss-roll manifold returned by *scikit-learn*."""
    data, _ = make_swiss_roll(n_samples=num_points, noise=0.0)
    points = [np.asarray(p) for p in data]
    err, elapsed = _solve_and_evaluate(points, epsilon=0.05)
    print(f"SwissRL | n={num_points:3d} | RMSE={err:.6f} | solve time={elapsed:.3f} s")
    return err, elapsed


# ---------------------------------------------------------------------------
# Script entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Test with different dataset sizes to show scalability
    print("Testing SFU (Semidefinite Facial Reduction) Implementation")
    print("=" * 60)

    # Small datasets (original code can handle)
    print("\nSmall datasets:")
    res_seg_100 = demo_segment(100)
    res_sph_100 = demo_sphere(10, 10)
    res_swiss_100 = demo_swissroll(100)

    # Larger datasets (to show SFU advantage)
    print("\nLarger datasets (demonstrating SFU scalability):")
    res_seg_500 = demo_segment(500)
    res_swiss_500 = demo_swissroll(500)

    benchmark_results = {
        "small_datasets": {
            "segment_100": {"n": 100, "rmse": res_seg_100[0], "time": res_seg_100[1]},
            "sphere_100": {"num_r": 10, "num_phi": 10, "rmse": res_sph_100[0], "time": res_sph_100[1]},
            "swissroll_100": {"n": 100, "rmse": res_swiss_100[0], "time": res_swiss_100[1]},
        },
        "large_datasets": {
            "segment_500": {"n": 500, "rmse": res_seg_500[0], "time": res_seg_500[1]},
            "swissroll_500": {"n": 500, "rmse": res_swiss_500[0], "time": res_swiss_500[1]},
        }
    }

    with open(_THIS_DIR / "sfu_benchmark.json", "w") as f:
        json.dump(benchmark_results, f, indent=2)

    print("\n" + "=" * 60)
    print("Benchmark complete. Results saved to sfu_benchmark.json")
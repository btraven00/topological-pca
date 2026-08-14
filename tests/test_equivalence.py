#!/usr/bin/env python3
"""Dense (upstream) vs sparse (rewrite): do they agree, and how much faster?

    python tests/test_equivalence.py            # agreement, small synthetic
    python tests/test_equivalence.py <h5> [n..] # + timing on real data

Agreement is measured as principal angles between the two k-dimensional
embeddings -- the two paths use different eigensolvers (LAPACK `eigh` vs
Lanczos) and, above DIAMETER_SAMPLE cells, a sampled kernel width, so bitwise
equality is not the bar. Spanning the same subspace is.
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import tpca_sparse  # noqa: E402
import tpca_upstream as up  # noqa: E402
from pca import read_tenx_h5, standardize  # noqa: E402

ZETAS = np.array([0, 1, 0, 4, 0, 5, 1, 0], dtype=float)
BETA, GAMMA, K = 60.0, 1000.0, 8


def embed(U, X):
    U = np.asarray(U, dtype=np.float64)
    return X @ (np.linalg.inv(U.T @ U) @ U.T).T


def angles(A, B):
    qa, _ = np.linalg.qr(A)
    qb, _ = np.linalg.qr(B)
    return np.linalg.svd(qa.T @ qb, compute_uv=False)


def dense(X, solver):
    if solver == "tpca":
        return up.RpLSPCA_cal_projections(X, BETA, GAMMA, K, ZETAS)
    return up.RpLSPCA_cal_projections_KNN(X, BETA, GAMMA, K, 15, ZETAS)


def sparse(X, solver, exact):
    if solver == "tpca":
        return tpca_sparse.cal_projections(X, BETA, GAMMA, K, ZETAS, exact=exact)
    return tpca_sparse.cal_projections_knn(X, BETA, GAMMA, K, 15, ZETAS, exact=exact)


def compare(X, solver, label, min_cos=0.99):
    """Exact-kNN sparse must reproduce dense; approximate-kNN is reported only.

    The approximate path is NOT asserted: NN-descent misses a few percent of
    edges, and tPCA's filtration thresholds on exact edge weights, so the k-th
    direction moves. That is a real property of the method, worth measuring
    rather than asserting away -- it is why exact kNN stays the default up to
    EXACT_KNN_MAX.
    """
    t0 = time.perf_counter()
    d = embed(dense(X, solver), X)
    t_dense = time.perf_counter() - t0

    out = {}
    for mode, exact in (("exact", True), ("approx", False)):
        t0 = time.perf_counter()
        s = embed(sparse(X, solver, exact), X)
        out[mode] = (time.perf_counter() - t0, angles(d, s).min())

    print(f"{label:>14} {solver:<9} dense {t_dense:7.2f}s │ "
          + " │ ".join(f"{m} {t:6.2f}s ({t_dense / t:4.1f}x) cos {c:.4f}"
                       for m, (t, c) in out.items()))
    cos_exact = out["exact"][1]
    assert cos_exact > min_cos, f"{label}/{solver}: exact-kNN sparse diverges, cos {cos_exact}"
    return t_dense, out


def planted(n, g=200, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(1.0, 0.2, size=(n, g))
    X[: n // 2, : g // 2] += 6.0
    X[n // 2:, g // 2:] += 6.0
    return standardize(X)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        X_full, _, _ = read_tenx_h5(sys.argv[1])
        X_full = standardize(X_full)
        sizes = [int(a) for a in sys.argv[2:]] or [X_full.shape[0]]
        rng = np.random.default_rng(0)
        for n in sizes:
            idx = rng.integers(0, X_full.shape[0], size=n)
            X = X_full[idx] + rng.normal(0, 1e-6, size=(n, X_full.shape[1]))
            for solver in ("tpca", "knn-tpca"):
                compare(X, solver, f"be1 n={n}")
    else:
        for n in (300, 800):
            for solver in ("tpca", "knn-tpca"):
                compare(planted(n), solver, f"planted n={n}")
    print("all ok")

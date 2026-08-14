#!/usr/bin/env python3
"""
Topological PCA (tPCA) module for omnibenchmark, PCA stage.

Method
------
tPCA regularises PCA with a *persistent* graph Laplacian over cells: instead of
one neighbourhood graph it builds a stack of them at increasing scales and
collapses the stack with the per-scale weights `--zetas`. Two filtrations:

  --solver tpca      thresholds the weighted kNN Laplacian at 7 cutoffs spanning
                     [min, max] of its off-diagonal values -> 7 zetas.
  --solver knn-tpca  rebuilds the unweighted graph at 1,3,...,--n_filtrations
                     neighbours -> ceil(n_filtrations/2) zetas (8 by default).

Published per-dataset values live in upstream's Tests/paramvals_*.csv.

Outputs
-------
{output_dir}/{name}_pcas.tsv      cell_id  PC1..PCk   (cells x k projection)
{output_dir}/{name}_loadings.tsv  gene_id  PC1..PCk   (genes x k principal directions)

Same layout as the sibling scanpy/scrapper PCA modules: unnamed-first-column
TSV that R's read.table(header=TRUE) promotes to row names.

Scale ceiling
-------------
The filtration is dense in cells: Eu_dis alone is n_cells^2, and the solver runs
30 eigendecompositions of an n_cells x n_cells matrix. This is a small-dataset
method -- fine on the be1 fixture (~1.7k cells), impossible on full pbmc (157k
cells => 197GB for a single one of those matrices). --max_cells fails fast
instead of letting the scheduler discover that with the OOM killer.

Determinism
-----------
There is no RNG anywhere in tPCA -- initialisation is np.eye/np.ones and the
solver is deterministic. Hence no --random_seed: wiring this module to the
benchmark's seed sweep would just run the same job five times.
"""

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).parent / "src"))
from tpca_upstream import (  # noqa: E402
    RpLSPCA_cal_projections,
    RpLSPCA_cal_projections_KNN,
)


def parse_args():
    p = argparse.ArgumentParser(description="Topological PCA (tPCA) module")
    # base args (--output_dir, --name) + the PCA stage contract. Hand-written
    # rather than pulled from src/common/schema: this module consumes only the
    # normalized matrix, and the shared schema also declares rawdata_h5ad /
    # filtered_cellids, which benchmark_pca_conda.yaml's PCA stage does not pass.
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--normalized_selected_h5", type=str, required=True,
                   help="TENx-format HDF5 of normalized, selected expression (genes x cells)")

    p.add_argument("--solver", choices=["tpca", "knn-tpca"], required=True,
                   help="which filtration builds the persistent Laplacian")
    p.add_argument("--n_components", type=int, required=True,
                   help="reduced dimensions (k). Upstream tunes params at k = n true clusters")
    p.add_argument("--beta", type=float, required=True,
                   help="weight of the L2,1 sparsity term")
    p.add_argument("--gamma", type=float, required=True,
                   help="weight of the persistent Laplacian term")
    p.add_argument("--zetas", type=str, required=True,
                   help="comma-separated per-filtration weights, e.g. '1,0,0,0,0,1,1,1'")
    # ponytail: not required, because it is meaningless for --solver tpca.
    # 15 is the value upstream's own tests pass.
    p.add_argument("--n_filtrations", type=int, default=15,
                   help="knn-tpca only: neighbours 1,3,..,n_filtrations")
    p.add_argument("--max_cells", type=int, default=5000,
                   help="refuse inputs above this; the filtration is dense in cells")
    return p.parse_args()


def read_tenx_h5(path):
    """Load a TENx genes x cells CSC matrix as dense cells x genes + ids."""
    with h5py.File(path, "r") as h5:
        g = h5["matrix"]
        X = sp.csc_matrix(
            (g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g["shape"][:])
        )
        gene_ids = g["genes"][:].astype(str)
        cell_ids = g["barcodes"][:].astype(str)
    return np.asarray(X.T.todense(), dtype=np.float64), list(cell_ids), list(gene_ids)


def standardize(X):
    """z-score each cell across genes, as upstream's Test_Clustering.py does.

    Upstream fits StandardScaler on a genes x cells matrix, so the features it
    standardises are the *cells*, not the genes. Reproduced deliberately -- the
    Gaussian kernel width is derived from these distances, so switching to
    per-gene scaling changes the graph, not just the units.
    """
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    std[std == 0] = 1.0  # sklearn's zero-variance convention
    return (X - mean) / std


def parse_zetas(raw, solver, n_filtrations):
    zetas = np.array([float(z) for z in raw.split(",")], dtype=np.float64)

    if solver == "tpca":
        # cal_persistent_laplace indexes an 8-deep stack whose level 0 is all
        # zeros, so only 7 weights are free -- which is exactly what
        # paramvals_tPCA.csv publishes. Accept those 7 and pad the dead level.
        if len(zetas) == 7:
            zetas = np.concatenate([[0.0], zetas])
        if len(zetas) != 8:
            sys.exit(f"error: --solver tpca needs 7 (or 8) zetas, got {len(zetas)}")
    else:
        expected = len(range(1, n_filtrations + 1, 2))
        if len(zetas) != expected:
            sys.exit(
                f"error: --solver knn-tpca with --n_filtrations {n_filtrations} "
                f"needs {expected} zetas, got {len(zetas)}"
            )
    return zetas


def principal_directions(X, args, zetas):
    """Upstream dense backend. pca-fast.py swaps in the sparse one."""
    if args.solver == "tpca":
        return RpLSPCA_cal_projections(X, args.beta, args.gamma, args.n_components, zetas)
    return RpLSPCA_cal_projections_KNN(
        X, args.beta, args.gamma, args.n_components, args.n_filtrations, zetas
    )


def project(X, args, zetas, backend=principal_directions):
    """Return (embedding cells x k, loadings genes x k)."""
    U = np.asarray(backend(X, args, zetas), dtype=np.float64)  # genes x k
    # Upstream's projection step: X @ pinv(U)^T. U is not orthonormal (it comes
    # out of an ADMM error term), so U.T is not the right projector here.
    TM = (np.linalg.inv(U.T @ U) @ U.T).T
    return X @ TM, U


def write_tsv(path, matrix, row_ids, col_names, row_label):
    with open(path, "w") as f:
        f.write(row_label + "\t" + "\t".join(col_names) + "\n")
        for rid, row in zip(row_ids, matrix):
            f.write(rid + "\t" + "\t".join(f"{v:.10g}" for v in row) + "\n")


def main(backend=principal_directions):
    args = parse_args()
    print(f"Full command: {' '.join(sys.argv)}")

    zetas = parse_zetas(args.zetas, args.solver, args.n_filtrations)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    X, cell_ids, gene_ids = read_tenx_h5(args.normalized_selected_h5)
    print(f"  matrix (cells x genes): {X.shape}")
    if X.shape[0] > args.max_cells:
        sys.exit(
            f"error: {X.shape[0]} cells exceeds --max_cells {args.max_cells}. "
            "tPCA's filtration is dense in cells (n^2 memory, 30 n^3 solves); "
            "raise the cap only if you have the RAM for it."
        )
    if args.n_components > min(X.shape):
        sys.exit(f"error: --n_components {args.n_components} exceeds matrix rank bound {min(X.shape)}")

    embedding, loadings = project(standardize(X), args, zetas, backend)
    print(f"  embedding: {embedding.shape}, loadings: {loadings.shape}")

    cols = [f"PC{i + 1}" for i in range(embedding.shape[1])]
    emb_out = Path(args.output_dir) / f"{args.name}_pcas.tsv"
    load_out = Path(args.output_dir) / f"{args.name}_loadings.tsv"
    write_tsv(emb_out, embedding, cell_ids, cols, "cell_id")
    write_tsv(load_out, loadings, gene_ids, cols, "gene_id")
    print(f"  wrote: {emb_out}")
    print(f"  wrote: {load_out}")


if __name__ == "__main__":
    main()

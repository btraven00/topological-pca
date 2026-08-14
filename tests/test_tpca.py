#!/usr/bin/env python3
"""Self-check: `python tests/test_tpca.py`. No pytest, no fixtures.

Covers the parts that can silently go wrong: the zetas length contract, the
TENx reader's orientation, and that both filtrations produce a finite,
deterministic embedding that still separates two planted clusters.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from pca import parse_zetas, project, read_tenx_h5, standardize  # noqa: E402


class Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def planted(n_cells=40, n_genes=30, seed=0):
    """Two cell groups, each with its own block of high-expression genes."""
    rng = np.random.default_rng(seed)
    X = rng.normal(1.0, 0.2, size=(n_cells, n_genes))
    half_c, half_g = n_cells // 2, n_genes // 2
    X[:half_c, :half_g] += 6.0
    X[half_c:, half_g:] += 6.0
    labels = np.array([0] * half_c + [1] * (n_cells - half_c))
    return X, labels


def write_tenx(path, X, cell_ids, gene_ids):
    """Inverse of read_tenx_h5: store cells x genes as a genes x cells CSC."""
    csc = sp.csc_matrix(X.T)
    with h5py.File(path, "w") as h5:
        g = h5.create_group("matrix")
        g.create_dataset("data", data=csc.data)
        g.create_dataset("indices", data=csc.indices)
        g.create_dataset("indptr", data=csc.indptr)
        g.create_dataset("shape", data=np.array(csc.shape))
        g.create_dataset("genes", data=np.array(gene_ids, dtype="S"))
        g.create_dataset("barcodes", data=np.array(cell_ids, dtype="S"))


def test_zetas():
    # 7 published weights get the dead level-0 slot padded in.
    assert list(parse_zetas("1,0,0,0,0,1,1", "tpca", 15)) == [0, 1, 0, 0, 0, 0, 1, 1]
    assert len(parse_zetas("1,0,0,0,0,1,1,1", "tpca", 15)) == 8
    # knn needs exactly one weight per filtration: 1,3,..,15 -> 8
    assert len(parse_zetas("1,1,1,1,1,1,1,1", "knn-tpca", 15)) == 8
    for bad, solver, nf in [("1,2,3", "tpca", 15), ("1,1,1", "knn-tpca", 15),
                            ("1,1,1,1,1,1,1,1", "knn-tpca", 5)]:
        try:
            parse_zetas(bad, solver, nf)
        except SystemExit:
            continue
        raise AssertionError(f"expected a length error for {solver} / {bad}")
    print("ok  zetas contract")


def test_reader_roundtrip():
    X, _ = planted()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "m.h5"
        cells = [f"cell{i}" for i in range(X.shape[0])]
        genes = [f"gene{j}" for j in range(X.shape[1])]
        write_tenx(path, X, cells, genes)
        got, got_cells, got_genes = read_tenx_h5(path)
    assert got.shape == X.shape, f"orientation flipped: {got.shape} vs {X.shape}"
    assert np.allclose(got, X)
    assert got_cells == cells and got_genes == genes
    print("ok  reader keeps cells x genes")


def test_projection(solver, zetas_raw):
    X, labels = planted()
    k = 3
    args = Args(solver=solver, beta=60.0, gamma=1000.0, n_components=k, n_filtrations=15)
    zetas = parse_zetas(zetas_raw, solver, 15)
    Xs = standardize(X)

    emb, load = project(Xs, args, zetas)
    assert emb.shape == (X.shape[0], k), emb.shape
    assert load.shape == (X.shape[1], k), load.shape
    assert np.isfinite(emb).all() and np.isfinite(load).all(), "non-finite output"
    assert not np.iscomplexobj(emb), "complex embedding -- eigh delta regressed?"

    # deterministic: no RNG in the method, so a rerun must be bit-identical
    emb2, _ = project(Xs, args, zetas)
    assert np.array_equal(emb, emb2), "not reproducible"

    # the planted split must survive the reduction: between-group distance in
    # the embedding beats within-group. This is what fails if the Laplacian,
    # the projector or the standardisation is wired up wrong.
    a, b = emb[labels == 0], emb[labels == 1]
    between = np.linalg.norm(a.mean(0) - b.mean(0))
    within = max(np.linalg.norm(a - a.mean(0), axis=1).mean(),
                 np.linalg.norm(b - b.mean(0), axis=1).mean())
    assert between > within, f"{solver}: clusters not separated ({between:.3f} <= {within:.3f})"
    print(f"ok  {solver} separates planted clusters (between {between:.2f} > within {within:.2f})")


def test_cli_end_to_end():
    X, _ = planted()
    with tempfile.TemporaryDirectory() as d:
        h5_path = Path(d) / "in.h5"
        write_tenx(h5_path, X, [f"cell{i}" for i in range(X.shape[0])],
                   [f"gene{j}" for j in range(X.shape[1])])
        subprocess.run(
            [sys.executable, str(ROOT / "pca.py"),
             "--output_dir", d, "--name", "fix",
             "--normalized_selected_h5", str(h5_path),
             "--solver", "tpca", "--n_components", "3",
             "--beta", "60", "--gamma", "1000", "--zetas", "1,0,0,0,0,1,1"],
            check=True, capture_output=True, text=True)
        emb = (Path(d) / "fix_pcas.tsv").read_text().splitlines()
        load = (Path(d) / "fix_loadings.tsv").read_text().splitlines()
    assert emb[0] == "cell_id\tPC1\tPC2\tPC3", emb[0]
    assert load[0] == "gene_id\tPC1\tPC2\tPC3", load[0]
    assert len(emb) == X.shape[0] + 1 and len(load) == X.shape[1] + 1
    print("ok  cli writes both stage outputs")


if __name__ == "__main__":
    test_zetas()
    test_reader_roundtrip()
    test_projection("tpca", "1,0,0,0,0,1,1")
    test_projection("knn-tpca", "1,0.5,0.33,0.25,0.2,0.17,0.14,0.125")
    test_cli_end_to_end()
    print("all ok")

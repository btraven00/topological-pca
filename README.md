# topological-pca

Topological PCA (tPCA) as an omnibenchmark module for the `PCA` stage of
[omni-scrna](https://github.com/omni-scrna/split-stages-plan).

tPCA regularises PCA with a *persistent* graph Laplacian over cells: a stack of
neighbourhood graphs at increasing scales, collapsed with the per-scale weights
`--zetas`. Two filtrations are exposed as `--solver`:

| `--solver` | filtration | `--zetas` length |
|---|---|---|
| `tpca` | weighted-kNN Laplacian thresholded at 7 cutoffs | 7 (published) or 8 |
| `knn-tpca` | unweighted graph at 1,3,…,`--n_filtrations` neighbours | 8 at the default 15 |

Published per-dataset `beta` / `gamma` / `zetas` are in upstream's
`Tests/paramvals_tPCA.csv` and `Tests/paramvals_kNNtPCA.csv`.

```bash
python pca.py --output_dir out --name be1-fixture \
  --normalized_selected_h5 be1-fixture_normalized_selected.h5 \
  --solver tpca --n_components 50 --beta 60 --gamma 1000 --zetas 0,1,0,4,0,5,1
```

Writes `{name}_pcas.tsv` (cells × k) and `{name}_loadings.tsv` (genes × k), same
layout as the sibling scanpy/scrapper PCA modules.

## Three things to know before wiring it in

**`--n_components` is structural, not a budget.** The solver keeps the k
*smallest* eigenvectors, so every extra component is a worse direction, not a
weaker one. Measured on the be1 fixture (1715 cells, 8 truth labels),
silhouette against the truth labels, plain PCA at the same k in brackets:

| k | tpca | knn-tpca | PCA |
|---|---|---|---|
| 8 | 0.407 | 0.412 | 0.413 |
| 20 | 0.127 | 0.155 | 0.327 |
| 50 | -0.012 | | 0.265 |

At k = the number of clusters it ties PCA; at k=50 the embedding does not
separate the labels at all. Upstream's tests set `k = n unique truth labels`,
which a PCA-stage module cannot do — the truth is not a stage input. So a
benchmark that fixes k=50 for comparability is measuring tPCA outside its
definition, and the number should be read that way.


**It does not scale, as-is** The filtration is dense in cells — `n_cells²` memory, 30
eigendecompositions of an `n_cells × n_cells` matrix per fit. The be1 fixture
(1715 cells × 2000 genes) runs in ~2s at ~600MB. Full pbmc at 157k cells would
need ~197GB for a single one of those matrices. `--max_cells` (default 5000)
fails fast rather than letting the scheduler find that out with the OOM killer.

**It has no seed.** There is no RNG anywhere in tPCA. Do not wire it to the
benchmark's `*seeds` anchor — that just runs the identical job five times.

## Two backends

| entrypoint | file | arithmetic |
|---|---|---|
| `pca` | `pca.py` + `src/tpca_upstream.py` | upstream, dense at n_cells × n_cells |
| `pca-fast` | `pca-fast.py` + `src/tpca_sparse.py` | same algorithm, nothing materialised at n² |

They are kept separate so they can be benchmarked against each other. The
sparse path reproduces the dense one **exactly** — principal angles 1.0000 on
be1 at n=1715/4000/8000, both solvers — so running both in principle comparses cost,
not quality:

| n cells | dense wall / peak | sparse wall / peak |
|---|---|---|
| 4000 | 12 s / 2.6 GB | 36 s / 0.6 GB |
| 8000 | 126 s / 9.8 GB | 62 s / 1.0 GB |
| 16000 | ~37 GB (extrapolated) | 395 s / 2.0 GB |

Memory should be fixed in this variant: we can measure linear growth
(0.28 / 0.54 / 1.09 GB of working set at n=4k/8k/16k) against the dense path's
n². For ~150k cells that should be ~10 GB against ~3.6 TB.

**Time is not fixed, only improved.** Unpreconditioned Lanczos needs more
iterations as n grows (2143 / 2645 / 6831 matvecs at n=2k/4k/8k), so wall time
scales ~n^2.5–2.7 and extrapolates to roughly two days at 157k. That fits in
RAM but not in an afternoon; see the `ponytail:` note in `src/tpca_sparse.py`
for the upgrade path (preconditioned LOBPCG, or shift-invert).

What the rewrite changes, and why none of it alters the method: the dense
pairwise-distance matrix becomes a kNN query (exact below `EXACT_KNN_MAX`,
approximate above); the (8, n, n) filtration stack becomes a sum of sparse
Laplacians (it was always a subgraph of the 15-NN graph — measured 1.6% dense);
and the full `eigh` of Z becomes `eigsh` on a `LinearOperator`, since Z is
dense-low-rank + diagonal + sparse and only its k smallest eigenvectors are
used. `python tests/test_equivalence.py [h5] [n...]` measures the agreement and
the speedup; it asserts on the exact-kNN path and only reports the approximate
one.

## Upstream

The algorithm is vendored: `src/tpca_upstream.py` is
`Model/tPCA.py` from [seanfcottrell/Topological-PCA](https://github.com/seanfcottrell/Topological-PCA)
@ `20d6a23`. Upstream ships no packaging, no LICENSE and no CLI, and its own
`Tests/` import symbols it doesn't define, so it can't be pinned as a
dependency. Every edit is marked `# DELTA:` in that file — `eig`→`eigh` (Z is
symmetric; same answer, real, ~10-30× faster) and a zero-norm guard. One
upstream bug is deliberately **kept**: `np.max(scalar, 0)` in the soft-threshold
is `axis=0`, so the clamp never fires — the published numbers were produced
that way.

**Open question (ideally, contact original author if we use this in the
benchmark): the ADMM never converges, it stops.** The loop
reads `for m in range(0, 30)`, but its exit test compares `||Q||_F` between
iterations and Q is a matrix of orthonormal eigenvectors — that norm is
`sqrt(k)` every time, the difference is exactly 0, and `0 < 1e-50` holds. It
always breaks at the second iteration; verified by counting eigendecompositions
(2, never more). So the published method is two ADMM steps. Both backends
reproduce this exactly, and it is flagged at both code sites. Whether real
convergence improves tPCA is untested and would need a third backend to answer.

**TBD: License?**: upstream has no LICENSE file. Sort that out with the authors
before this repo is used in a published benchmark.

## Test

```bash
python tests/test_tpca.py
```

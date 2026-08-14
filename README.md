# topological-pca

Topological PCA (tPCA) as an omnibenchmark module for the `PCA` stage of
[split-stages-plan](https://github.com/omni-scrna/split-stages-plan).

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


**It does not scale.** The filtration is dense in cells — `n_cells²` memory, 30
eigendecompositions of an `n_cells × n_cells` matrix per fit. The be1 fixture
(1715 cells × 2000 genes) runs in ~2s at ~600MB. Full pbmc at 157k cells would
need ~197GB for a single one of those matrices. `--max_cells` (default 5000)
fails fast rather than letting the scheduler find that out with the OOM killer.

**It has no seed.** There is no RNG anywhere in tPCA. Do not wire it to the
benchmark's `*seeds` anchor — that just runs the identical job five times.

## Upstream

The algorithm is vendored, not depended on: `src/tpca_upstream.py` is
`Model/tPCA.py` from [seanfcottrell/Topological-PCA](https://github.com/seanfcottrell/Topological-PCA)
@ `20d6a23`. Upstream ships no packaging, no LICENSE and no CLI, and its own
`Tests/` import symbols it doesn't define, so it can't be pinned as a
dependency. Every edit is marked `# DELTA:` in that file — `eig`→`eigh` (Z is
symmetric; same answer, real, ~10-30× faster) and a zero-norm guard. One
upstream bug is deliberately **kept**: `np.max(scalar, 0)` in the soft-threshold
is `axis=0`, so the clamp never fires — the published numbers were produced
that way.

**Licensing is unresolved**: upstream has no LICENSE file. Sort that out with
the authors before this repo goes public.

## Test

```bash
python tests/test_tpca.py
```

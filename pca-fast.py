#!/usr/bin/env python3
"""tPCA with the sparse/matvec backend -- same CLI, same outputs as pca.py.

Kept as a separate entrypoint precisely so the two can be benchmarked head to
head: `pca.py` is upstream's dense arithmetic, this is the same algorithm with
nothing materialised at n_cells x n_cells. See src/tpca_sparse.py for what
changes and what is deliberately preserved, and tests/test_equivalence.py for
the agreement measurement.

    ob run ... -m pc-tpca        # dense, entrypoint pca
    ob run ... -m pc-tpca-fast   # sparse, entrypoint pca-fast

--max_cells still applies but should be raised well past the dense path's
ceiling: peak memory here is O(n_cells * n_genes), not O(n_cells^2).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "src"))

from pca import main  # noqa: E402
from tpca_sparse import cal_projections, cal_projections_knn  # noqa: E402


def sparse_backend(X, args, zetas):
    if args.solver == "tpca":
        return cal_projections(X, args.beta, args.gamma, args.n_components, zetas)
    return cal_projections_knn(
        X, args.beta, args.gamma, args.n_components, args.n_filtrations, zetas
    )


if __name__ == "__main__":
    main(sparse_backend)

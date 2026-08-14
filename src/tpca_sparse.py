"""Sparse / matvec rewrite of the tPCA solver. Same algorithm, no n^2 array.

Why this exists
---------------
`tpca_upstream.py` is dense in cells at three points, none of which the *method*
requires:

  1. `Eu_dis` materialises every pairwise distance to keep 15 neighbours.
  2. `cal_persistent_laplace` builds an (8, n, n) stack, then thresholds it --
     but the thresholds are negative and structural zeros are 0, so every level
     is a *subgraph of the 15-NN graph*. Measured on the be1 fixture: the
     resulting Laplacian is 1.6% dense (~27 neighbours/cell). It was never a
     dense object.
  3. `RpLSPCA_Algorithm` forms `Z = -(miu/2) A^T A + beta V + gamma L` (n x n)
     and takes a full `eigh`, to use only its k smallest eigenvectors. But
     A^T A is a Gram matrix of rank <= n_genes, V is diagonal and L is sparse,
     so Z is a matvec away: `Zv = -(miu/2) A^T (A v) + beta (qq * v) + gamma (L v)`,
     which never touches an n x n array.

So this module keeps the arithmetic and drops the materialisation. Peak memory
goes from O(n_cells^2) to O(n_cells * n_genes); on the be1 fixture the two
paths agree to ~1.0 in every principal angle (see tests/test_equivalence.py).

Deliberately preserved from upstream, so the comparison stays honest:

  * The soft-threshold's `np.max(scalar, 0)` no-op (see tpca_upstream.py).
  * The stopping criterion, which compares `||Q||_F` across iterations. Q is a
    matrix of orthonormal eigenvectors, so that norm is sqrt(k) every time, the
    difference is exactly 0, and `0 < 1e-50` holds -- the loop ALWAYS breaks
    after 2 iterations regardless of the `range(0, 30)`. Reproduced exactly
    rather than fixed: fixing it changes the method, not the implementation.

Remaining dense floor: E, C, P and A are each n_genes x n_cells. At 157k cells
x 2000 genes that is ~2.5GB apiece. Trimming those is the next rung, and only
worth it if this stops being the bottleneck.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh

# Upstream reads the Gaussian kernel width off the exact maximum pairwise
# distance, which is the one O(n^2) quantity with no sparse equivalent. Above
# this many cells we take the max over a random subsample instead: the kernel
# width is a scale knob, not a structural choice, and the filtration thresholds
# are relative to the resulting weight range. Below it, this is exact.
DIAMETER_SAMPLE = 2000


def _diameter(X, rng):
    idx = (rng.choice(X.shape[0], DIAMETER_SAMPLE, replace=False)
           if X.shape[0] > DIAMETER_SAMPLE else slice(None))
    S = X[idx]
    sq = np.sum(S * S, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2 * (S @ S.T)
    return np.sqrt(max(d2.max(), 0.0))


# Exact kNN costs O(n^2 * n_genes) in TIME but only O(chunk * n) in memory, so
# it is the faithful choice right up until the arithmetic stops fitting in a
# coffee break. Above this, fall back to approximate NN -- measured cost of that
# swap: ~6% of edges differ, which is enough to move tPCA's k-th direction
# (the filtration thresholds on exact edge weights). See test_equivalence.py.
EXACT_KNN_MAX = 30000
_CHUNK = 1024


def _knn_exact(X, n_neighbors):
    n = X.shape[0]
    sq = np.einsum("ij,ij->i", X, X)
    idx = np.empty((n, n_neighbors), dtype=np.int64)
    dist = np.empty((n, n_neighbors), dtype=np.float64)
    for lo in range(0, n, _CHUNK):
        hi = min(lo + _CHUNK, n)
        d2 = sq[lo:hi, None] + sq[None, :] - 2 * (X[lo:hi] @ X.T)
        np.maximum(d2, 0, out=d2)
        d2[np.arange(hi - lo), np.arange(lo, hi)] = np.inf  # drop self
        part = np.argpartition(d2, n_neighbors, axis=1)[:, :n_neighbors]
        take = np.take_along_axis(d2, part, axis=1)
        order = np.argsort(take, axis=1)
        idx[lo:hi] = np.take_along_axis(part, order, axis=1)
        dist[lo:hi] = np.sqrt(np.take_along_axis(take, order, axis=1))
    return idx, dist


def knn(X, n_neighbors, random_state=0, exact=None):
    """kNN indices and distances, self excluded. Exact below EXACT_KNN_MAX."""
    if exact is None:
        exact = X.shape[0] <= EXACT_KNN_MAX
    if exact:
        return _knn_exact(X, n_neighbors)

    from pynndescent import NNDescent

    index = NNDescent(X, n_neighbors=n_neighbors + 1, metric="euclidean",
                      random_state=random_state, verbose=False)
    idx, dist = index.neighbor_graph
    # NNDescent puts self first, but does not promise to -- drop it explicitly.
    keep_i, keep_d = [], []
    for i in range(idx.shape[0]):
        mask = idx[i] != i
        keep_i.append(idx[i][mask][:n_neighbors])
        keep_d.append(dist[i][mask][:n_neighbors])
    return np.array(keep_i), np.array(keep_d)


def _adj(idx, values, n):
    rows = np.repeat(np.arange(n), idx.shape[1])
    A = sp.csr_matrix((np.asarray(values).ravel(), (rows, idx.ravel())), shape=(n, n))
    A.setdiag(0)
    A.eliminate_zeros()
    return A.maximum(A.T)  # upstream's np.maximum(W_L, W_L.T)


def laplacian(A):
    return sp.diags(np.asarray(A.sum(axis=1)).ravel()) - A


def persistent_laplacian(W, zetas):
    """Sparse `cal_persistent_laplace`: 7 threshold levels on L = D - W."""
    L = laplacian(W).tocoo()
    off = L.row != L.col
    row, col, val = L.row[off], L.col[off], L.data[off]
    nz = val != 0
    row, col, val = row[nz], col[nz], val[nz]

    min_l, max_l = val.min(), val.max()
    d = max_l - min_l

    n = W.shape[0]
    P_L = sp.csr_matrix((n, n))
    for k in range(1, 8):
        if zetas[k] == 0:  # the whole level drops out of the weighted sum
            continue
        take = val < (k / 7 * d + min_l)
        A_k = sp.csr_matrix((np.ones(take.sum()), (row[take], col[take])), shape=(n, n))
        P_L = P_L + zetas[k] * laplacian(A_k)
    return P_L.tocsr()


def persistence_knn(idx, n_filtrations, zetas):
    """Sparse `cal_persistence_KNN`: one level per neighbour count 1,3,..,n."""
    n = idx.shape[0]
    P_L = sp.csr_matrix((n, n))
    for pos, m in enumerate(range(1, n_filtrations + 1, 2)):
        if zetas[pos] == 0:
            continue
        sub = idx[:, :m]
        P_L = P_L + zetas[pos] * laplacian(_adj(sub, np.ones(sub.shape), n))
    return P_L.tocsr()


def admm(xMat, P_L, beta, gamma, k, n_iter=30, tol=1e-50, eig_tol=0.0):
    """Matvec-only `RpLSPCA_Algorithm`. xMat is genes x cells."""
    n = xMat.shape[1]
    E = np.ones_like(xMat)
    C = np.ones_like(xMat)
    qq = np.ones(n)  # upstream starts from V = I
    miu = 1.0
    obj2 = 0.0
    v0 = np.ones(n) / np.sqrt(n)  # fixed start: eigsh must stay deterministic

    for m in range(n_iter):
        A = E - xMat + C / miu

        # eigsh on -Z asking for the largest algebraic eigenvalues == the k
        # smallest of Z, and Lanczos converges far better on that end.
        def matvec(v, A=A, miu=miu, qq=qq):
            return (miu / 2) * (A.T @ (A @ v)) - beta * (qq * v) - gamma * (P_L @ v)

        op = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
        # -Z has a couple of huge, well-separated eigenvalues and then a tight
        # cluster, and Lanczos resolves the k-th vector of that cluster worst --
        # asking for exactly k silently returns a wrong boundary vector (cos
        # 0.11 against the dense path, caught by tests/test_equivalence.py).
        # Ask for a buffer, then select the k we actually want. ncv likewise:
        # the default Krylov subspace is too small for a clustered interior.
        # ponytail: unpreconditioned Lanczos is this rewrite's ceiling. Memory is
        # fixed (O(n*genes), measured linear: 0.28/0.54/1.09 GB at n=4k/8k/16k),
        # but TIME is not -- matvec counts grow with n, not just the cost per
        # matvec: 2143 / 2645 / 6831 at n=2k/4k/8k, k=50. Wall follows: 26s at
        # 4k, 85s at 8k, 395s at 16k, i.e. ~n^2.5-2.7, extrapolating to ~2 days
        # at 157k cells. Fits in RAM, does not fit in an afternoon.
        #
        # The spectrum is what is hard: -Z is a rank-<=n_genes Gram term plus a
        # diagonal plus a sparse Laplacian, so it has a couple of huge outliers
        # over a tight interior cluster, and Lanczos needs more iterations to
        # separate that cluster as n grows. Upgrade path, in order of effort:
        # LOBPCG with a preconditioner built from the sparse part; or shift-
        # invert around the interior. Only worth it if pbmc-scale tPCA is
        # actually wanted -- measure before optimising this further.
        k_req = min(n - 2, k + max(10, k // 2))
        ncv = min(n - 1, max(2 * k_req + 1, 40))
        vals, vecs = eigsh(op, k=k_req, which="LA", v0=v0, ncv=ncv, tol=eig_tol)
        Q = vecs[:, np.argsort(-vals)[:k]]  # largest of -Z == smallest of Z
        v0 = Q[:, 0]  # warm start the next solve

        q = np.linalg.norm(Q, ord=2, axis=1)
        qq = 1.0 / (q * 2)
        U = (xMat - E - C / miu) @ Q
        P = xMat - U @ Q.T - C / miu

        norms = np.linalg.norm(P, axis=0)
        # Upstream's clamp is a no-op, so the factor is used signed. Matched.
        factor = np.where(norms == 0, 0.0, 1 - 1.0 / (miu * np.where(norms == 0, 1, norms)))
        E = factor * P

        C = C + miu * (E - xMat + U @ Q.T)
        miu = 1.2 * miu

        # Same vacuous stopping criterion as upstream, reproduced on purpose:
        # ||Q||_F is sqrt(k) every iteration, so this always breaks at m == 1
        # and n_iter=30 is decoration. See the long note at the matching site in
        # tpca_upstream.py. Both backends must stop at the same point or the
        # equivalence test is measuring two different methods.
        obj1 = np.linalg.norm(Q)
        if m > 0 and obj2 - obj1 < tol:
            break
        obj2 = obj1
    return U


def cal_projections(X, beta, gamma, k, zetas, n_neighbors=15, random_state=0, exact=None):
    rng = np.random.default_rng(random_state)
    idx, dist = knn(X, n_neighbors, random_state, exact)
    t = _diameter(X, rng) ** 2
    W = _adj(idx, np.exp(-(dist**2 / t)), X.shape[0])
    return admm(X.transpose(), persistent_laplacian(W, zetas), beta, gamma, k)


def cal_projections_knn(X, beta, gamma, k, n_filtrations, zetas, random_state=0, exact=None):
    idx, _ = knn(X, n_filtrations, random_state, exact)
    return admm(X.transpose(), persistence_knn(idx, n_filtrations, zetas), beta, gamma, k)

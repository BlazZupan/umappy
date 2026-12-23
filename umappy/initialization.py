"""Initial layouts (as in umap-learn's legacy pipeline)."""
import warnings

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.csgraph
import scipy.sparse.linalg
from sklearn.metrics import pairwise_distances
from sklearn.utils import check_random_state

from . import _core
from .utils import Timer, n_threads

MULTILEVEL_MIN = 8000  # below, plain Lanczos is as fast


def noisy_scale(x, random_state=None, max_coord=10.0, noise=0.0001):
    """Scale so that max |x| = max_coord and add a little Gaussian noise."""
    rs = check_random_state(random_state)
    x = np.asarray(x, dtype=np.float32)
    x = x * np.float32(max_coord / np.abs(x).max())
    return x + rs.normal(scale=noise, size=x.shape).astype(np.float32)


def rescale(x):
    """Min-max scale every axis to [0, 10] (what umap-learn does before SGD)."""
    x = np.asarray(x, dtype=np.float64)
    lo, hi = x.min(axis=0), x.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    return np.ascontiguousarray(10.0 * (x - lo) / span, dtype=np.float32)


def random(n_samples, n_components=2, random_state=None, verbose=False):
    rs = check_random_state(random_state)
    return rs.uniform(-10.0, 10.0, size=(n_samples, n_components)).astype(np.float32)


def pca(X, n_components=2, random_state=None, verbose=False):
    from sklearn.decomposition import PCA, TruncatedSVD
    with Timer("Calculating PCA-based initialization...", verbose):
        if sp.issparse(X):
            emb = TruncatedSVD(n_components=n_components, random_state=random_state).fit_transform(X)
        else:
            emb = PCA(n_components=n_components, random_state=random_state).fit_transform(X)
        return noisy_scale(emb, random_state)


def _normalized(indptr, indices, data):
    """D^-1/2 W D^-1/2 (its values) and its top eigenvector sqrt(deg) / norm."""
    counts = np.diff(indptr)
    # row sums (= column sums) in double precision; a connected graph has no empty rows
    deg = np.add.reduceat(data, indptr[:-1], dtype=np.float64)
    isd = (1.0 / np.sqrt(deg)).astype(np.float32)
    values = data * isd[indices]
    values *= np.repeat(isd, counts)
    u = np.sqrt(deg)
    return values, (u / np.linalg.norm(u)).astype(np.float32), isd


def _lanczos(indptr, indices, values, u, k, tol, maxiter, nt):
    """The k largest eigenpairs after deflating u (ARPACK), sorted descending."""
    n = u.shape[0]

    def matvec(x):  # threaded CSR product with the top eigenvector deflated
        x = np.ascontiguousarray(x, dtype=np.float32).ravel()
        return _core.spmv(indptr, indices, values, x, u, nt)

    op = scipy.sparse.linalg.LinearOperator((n, n), matvec=matvec, dtype=np.float32)
    vals, vecs = scipy.sparse.linalg.eigsh(op, k, which="LA", ncv=min(n - 1, max(2 * k + 1, 32)), tol=tol,
                                           v0=np.ones(n, dtype=np.float32), maxiter=maxiter or n * 5)
    return vecs[:, np.argsort(-vals)]


def _rayleigh_ritz(indptr, indices, values, u, V, work, nt):
    """Orthonormalize V against u and itself and rotate it to Ritz vectors.
    Returns (ritz values descending, V, residual norms)."""
    V -= np.outer(u, u @ V)
    V /= np.linalg.norm(V, axis=0)
    # orthonormal basis from the Gram matrix; drop directions lost to rounding
    g, Q = np.linalg.eigh((V.T @ V).astype(np.float64))
    Q = Q / np.sqrt(np.maximum(g, 1e-6 * g[-1]))
    V = np.ascontiguousarray(V @ Q.astype(np.float32))
    AV = _core.chebyshev(indptr, indices, values, V.copy(), work, 0.0, 1.0, 1, nt)
    B = (V.T @ V).astype(np.float64)
    H = (V.T @ AV).astype(np.float64)
    theta, S = scipy.linalg.eigh((H + H.T) / 2, (B + B.T) / 2)
    order = np.argsort(-theta)
    theta, S = theta[order], S[:, order].astype(np.float32)
    V, AV = np.ascontiguousarray(V @ S), AV @ S
    return theta, V, np.linalg.norm(AV - V * theta.astype(np.float32), axis=0)


def _multilevel(indptr, indices, data, dim, tol, nt, coarsest=2000, max_filters=20):
    """Eigenvectors 2 .. BLOCK + 1 of the normalized graph, largest first; the
    first ``dim`` have residual norms below ``tol``.  What is left of the error is
    smooth, so tol = 1e-3 is as accurate here as 1e-4 with ARPACK.

    The graph is coarsened by aggregation, the problem is solved on the coarsest
    level by ARPACK, and on the way back the interpolated vectors are refined by
    Chebyshev-filtered subspace iteration.  Returns None without convergence."""
    n = indptr.shape[0] - 1
    values, u, isd = _normalized(indptr, indices, data)
    block = _core.BLOCK
    if n <= coarsest:
        return _lanczos(indptr, indices, values, u, block, 1e-3, None, nt)
    agg, cptr, cidx, cdata = _core.coarsen(indptr, indices, data)
    nc = cptr.shape[0] - 1
    if nc > 0.7 * n or nc < 8 * block:
        return _lanczos(indptr, indices, values, u, block, 1e-3, None, nt)
    C = _multilevel(cptr, cidx, cdata, dim, tol, nt, coarsest, 4)
    if C is None:
        return None
    # interpolate the random-walk eigenvectors D^-1/2 v, which are smooth on the graph
    cisd = 1.0 / np.sqrt(np.add.reduceat(cdata, cptr[:-1], dtype=np.float64))
    V = np.ascontiguousarray((C * cisd[:, None].astype(np.float32))[agg] / isd[:, None], dtype=np.float32)
    work = np.empty_like(V)
    last = max_filters == 4  # coarse levels need not converge
    for it in range(max_filters + 1):
        if it:  # damp [-1, theta_min], amplify what is above
            lo, hi = -1.0, float(theta[-1])
            # degree that amplifies the wanted vectors by ~20 over the damped ones
            grow = np.arccosh(1.0 + 2.0 * max(float(theta[dim - 1]) - hi, 1e-6) / (hi - lo))
            degree = int(np.clip(np.ceil(3.7 / grow), 8, 60))
            V = _core.chebyshev(indptr, indices, values, V, work, (lo + hi) / 2, 2.0 / (hi - lo), degree, nt)
            work = np.empty_like(V)
        theta, V, res = _rayleigh_ritz(indptr, indices, values, u, V, work, nt)
        if res[:dim].max() <= tol:
            return V
    return V if last else None


def _spectral_connected(graph, dim, random_state, tol=1e-4, maxiter=None, n_jobs=-1):
    """Smallest non-trivial eigenvectors of the normalized Laplacian
    I - D^-1/2 W D^-1/2 of a connected graph.

    umap-learn calls ARPACK for the smallest eigenvalues of L.  Equivalently we
    take the largest eigenvectors of A = D^-1/2 W D^-1/2 after deflating its
    known top eigenvector sqrt(deg) -- same subspace, ~10-30x faster.  Large
    graphs are solved coarse to fine (``_multilevel``)."""
    graph = sp.csr_matrix(graph)
    n = graph.shape[0]
    k = dim + 1
    if n <= k:
        return check_random_state(random_state).uniform(-10, 10, size=(n, dim))
    if n <= max(64, 4 * k):
        isd = 1.0 / np.sqrt(np.asarray(graph.sum(axis=0)).ravel())
        L = np.eye(n) - isd[:, None] * graph.toarray() * isd[None, :]
        vals, vecs = np.linalg.eigh(L)
        return vecs[:, np.argsort(vals)[1:k]]
    indptr = graph.indptr.astype(np.int64, copy=False)
    indices = graph.indices.astype(np.int32, copy=False)
    data = graph.data.astype(np.float32, copy=False)
    nt = n_threads(n_jobs)
    vecs = None
    if n >= MULTILEVEL_MIN and dim <= _core.BLOCK // 2:
        vecs = _multilevel(indptr, indices, data, dim, 10 * tol, nt)
    if vecs is None:
        values, u, _ = _normalized(indptr, indices, data)
        vecs = _lanczos(indptr, indices, values, u, dim, tol, maxiter, nt)
    return vecs[:, :dim].astype(np.float64)


def _component_meta_layout(data, n_comp, labels, dim, random_state, metric="euclidean", metric_params=None):
    if data is None or metric == "precomputed" or sp.issparse(data):
        return check_random_state(random_state).random_sample((n_comp, dim)) * 10.0
    centroids = np.vstack([np.asarray(data[labels == c].mean(axis=0)).ravel() for c in range(n_comp)])
    dmat = pairwise_distances(centroids, metric=metric, **(metric_params or {}))
    from sklearn.manifold import SpectralEmbedding
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # far-apart components: same as umap-learn
        emb = SpectralEmbedding(n_components=dim, affinity="precomputed",
                                random_state=random_state).fit_transform(np.exp(-dmat ** 2))
    return emb / emb.max()


def spectral(graph, n_components=2, data=None, metric="euclidean", metric_params=None,
             random_state=None, tol=1e-4, n_jobs=-1, verbose=False):
    """Laplacian eigenmap of the UMAP graph, handling disconnected graphs like
    umap-learn (components placed by a meta-layout of their centroids).
    Returns coordinates scaled to max |x| = 10 plus N(0, 1e-4) noise."""
    rs = check_random_state(random_state)
    graph = sp.csr_matrix(graph, dtype=np.float32)
    with Timer("Calculating spectral initialization...", verbose):
        n_comp, labels = scipy.sparse.csgraph.connected_components(graph)
        try:
            if n_comp == 1:
                emb = _spectral_connected(graph, n_components, rs, tol, n_jobs=n_jobs)
            else:
                if verbose:
                    print(f"   Graph has {n_comp} connected components")
                if n_comp > 2 * n_components:
                    meta = _component_meta_layout(data, n_comp, labels, n_components, rs, metric, metric_params)
                else:
                    kk = int(np.ceil(n_comp / 2.0))
                    base = np.hstack([np.eye(kk), np.zeros((kk, n_components - kk))])
                    meta = np.vstack([base, -base])[:n_comp]
                emb = np.empty((graph.shape[0], n_components))
                for c in range(n_comp):
                    mask = labels == c
                    dd = pairwise_distances(meta[c:c + 1], meta)
                    data_range = dd[dd > 0].min() / 2.0
                    sub = graph[mask][:, mask]
                    if sub.shape[0] < 2 * n_components or sub.shape[0] <= n_components + 1:
                        emb[mask] = rs.uniform(-data_range, data_range, size=(sub.shape[0], n_components)) + meta[c]
                    else:
                        ce = _spectral_connected(sub, n_components, rs, tol, n_jobs=n_jobs)
                        emb[mask] = ce * (data_range / np.abs(ce).max()) + meta[c]
        except (scipy.sparse.linalg.ArpackError, np.linalg.LinAlgError, ValueError):
            warnings.warn("Spectral initialisation failed; falling back to random initialisation.")
            emb = rs.uniform(-10.0, 10.0, size=(graph.shape[0], n_components))
        return noisy_scale(emb, rs)


def weighted_mean(P_new, embedding):
    """Initial positions of new points: membership-weighted mean of their
    neighbours' positions (``umap.umap_.init_graph_transform``)."""
    P_new = sp.csr_matrix(P_new)
    n_new = P_new.shape[0]
    result = np.zeros((n_new, embedding.shape[1]), dtype=np.float32)
    nnz = np.diff(P_new.indptr)
    result[nnz == 0] = np.nan
    has_exact = np.zeros(n_new, dtype=bool)
    exact = np.nonzero(P_new.data == 1.0)[0]
    if exact.size:
        rows = np.searchsorted(P_new.indptr, exact, side="right") - 1
        _, first = np.unique(rows, return_index=True)
        urows = rows[first]
        has_exact[urows] = True
        result[urows] = embedding[P_new.indices[exact[first]]]
    avg = (nnz > 0) & ~has_exact
    if avg.any():
        G = P_new[avg]
        G = sp.diags(1.0 / np.asarray(G.sum(axis=1)).ravel()) @ G
        result[avg] = np.asarray(G @ embedding, dtype=np.float32)
    return result

"""k-nearest-neighbour indices.

Every index follows the same small interface (as in openTSNE)::

    index = NNDescent(data, k=15, metric="euclidean")
    indices, distances = index.build()   # (n, k): column 0 is the point itself
    indices, distances = index.query(Y, k=15)  # neighbours of new points

UMAP counts the point itself among its ``n_neighbors`` neighbours, so
``build`` returns ``k`` columns including self (as umap-learn does).
"""
import warnings

import numpy as np
import scipy.sparse as sp
from sklearn.metrics import pairwise_distances
from sklearn.utils import check_random_state

from . import _core
from .utils import Timer, n_threads


# metric name -> (internal C metric, preprocessing, postprocessing)
_ALIASES = {
    "euclidean": "euclidean", "l2": "euclidean",
    "sqeuclidean": "sqeuclidean",
    "cosine": "cosine",
    "correlation": "correlation",
    "manhattan": "manhattan", "l1": "manhattan", "cityblock": "manhattan", "taxicab": "manhattan",
    "chebyshev": "chebyshev", "linfinity": "chebyshev", "linf": "chebyshev", "infinity": "chebyshev",
}


def _canonical(metric):
    return _ALIASES.get(metric, metric) if isinstance(metric, str) else metric


def _prepare(X, metric):
    """Transform data so that the C core can use one of its three kernels."""
    if metric in ("cosine", "correlation"):
        X = np.array(X, dtype=np.float32, order="C", copy=True)
        if metric == "correlation":
            X -= X.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        X /= norms
    else:
        X = np.ascontiguousarray(X, dtype=np.float32)
    internal = {"manhattan": "manhattan", "chebyshev": "chebyshev"}.get(metric, "sqeuclidean")
    return X, _core.METRICS[internal]


def _finalize(dist, metric):
    dist = np.maximum(dist, 0, out=dist)
    if metric == "euclidean":
        np.sqrt(dist, out=dist)
    elif metric in ("cosine", "correlation"):
        dist *= 0.5
    return dist


class KNNIndex:
    VALID_METRICS = []

    def __init__(self, data, k, metric="euclidean", metric_params=None, n_jobs=1,
                 random_state=None, verbose=False):
        self.data = data
        self.k = k
        self.metric = self.check_metric(metric)
        self.metric_params = metric_params or {}
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose
        self.n_samples = data.shape[0] if data is not None else None

    def build(self):
        """Return ``(indices, distances)`` of the ``k`` nearest neighbours of
        every indexed point, the point itself in column 0."""

    def query(self, query, k):
        """Return ``(indices, distances)`` of the ``k`` nearest indexed points
        to each row of ``query``."""

    def check_metric(self, metric):
        metric = _canonical(metric)
        if self.VALID_METRICS and not callable(metric) and metric not in self.VALID_METRICS:
            raise ValueError(f"{self.__class__.__name__} does not support metric `{metric}`; "
                             f"supported: {sorted(self.VALID_METRICS)}")
        return metric


def _self_first(indices, distances):
    """Make sure each row lists the point itself first (ties with duplicates)."""
    n = indices.shape[0]
    rows = np.arange(n)
    pos = np.argmax(indices == rows[:, None], axis=1)
    has = indices[rows, pos] == rows
    if not has.all():  # self not found: overwrite the farthest neighbour
        pos[~has] = indices.shape[1] - 1
    for r in np.nonzero(pos)[0]:
        p = pos[r]
        indices[r, 1:p + 1] = indices[r, :p].copy()
        distances[r, 1:p + 1] = distances[r, :p].copy()
    indices[:, 0] = rows
    distances[:, 0] = 0
    return indices, distances


class BruteForce(KNNIndex):
    """Exact neighbours from blocked distance computations (BLAS for euclidean
    and cosine, scikit-learn ``pairwise_distances`` for any other metric)."""

    def __init__(self, *args, block_size=1024, **kwargs):
        super().__init__(*args, **kwargs)
        self.block_size = block_size
        self._fast = self.metric in ("euclidean", "sqeuclidean", "cosine", "correlation") and not sp.issparse(self.data)
        self._prepared = None

    def check_metric(self, metric):
        return _canonical(metric)

    def _knn(self, query, k, exclude_self):
        n = self.data.shape[0]
        k = min(k, n)
        nq = query.shape[0]
        indices = np.empty((nq, k), dtype=np.int32)
        distances = np.empty((nq, k), dtype=np.float32)
        if self._fast:
            if self._prepared is None:
                X, _ = _prepare(self.data, self.metric)
                self._prepared = (X, np.einsum("ij,ij->i", X, X))
            X, sqn = self._prepared
            Q, _ = _prepare(query, self.metric) if query is not self.data else (X, None)
            qsqn = np.einsum("ij,ij->i", Q, Q)
        for s in range(0, nq, self.block_size):
            e = min(s + self.block_size, nq)
            if self._fast:
                D = Q[s:e] @ X.T
                D *= -2
                D += qsqn[s:e, None]
                D += sqn[None, :]
            else:
                D = pairwise_distances(query[s:e], self.data, metric=self.metric,
                                       n_jobs=self.n_jobs, **self.metric_params).astype(np.float32)
            if exclude_self:
                D[np.arange(e - s), np.arange(s, e)] = -np.inf
            part = np.argpartition(D, k - 1, axis=1)[:, :k] if k < n else np.tile(np.arange(n), (e - s, 1))
            rows = np.arange(e - s)[:, None]
            if self._fast:  # recompute selected distances exactly (no cancellation)
                diff = Q[s:e, None, :] - X[part]
                dd = np.einsum("ijk,ijk->ij", diff, diff)
                if exclude_self:
                    dd[part == np.arange(s, e)[:, None]] = -1
            else:
                dd = D[rows, part]
            order = np.argsort(dd, axis=1, kind="stable")
            indices[s:e] = part[rows, order]
            distances[s:e] = dd[rows, order]
        if self._fast:
            distances = _finalize(distances, self.metric)
        return indices, distances

    def build(self):
        with Timer(f"Finding {self.k} exact nearest neighbors...", self.verbose):
            idx, dist = self._knn(self.data, self.k, exclude_self=True)
            dist[:, 0] = np.maximum(dist[:, 0], 0)
            return _self_first(idx, dist)

    def query(self, query, k):
        with Timer(f"Finding {k} exact nearest neighbors of new points...", self.verbose):
            return self._knn(query, k, exclude_self=False)


class NNDescent(KNNIndex):
    """Approximate neighbours by random-projection forests + NN-descent
    (Dong et al. 2011), implemented in C.  Queries use forest descent followed
    by a best-first search on the neighbour graph (as in PyNNDescent)."""

    VALID_METRICS = ["euclidean", "sqeuclidean", "cosine", "correlation", "manhattan", "chebyshev"]

    def __init__(self, *args, n_trees=None, leaf_size=None, n_iters=None, max_candidates=None,
                 delta=0.001, epsilon=0.12, quantize="auto", approx_width=1.5, **kwargs):
        super().__init__(*args, **kwargs)
        n = self.n_samples
        self.n_trees = n_trees or int(min(12, max(4, 4 + round(np.sqrt(n) / 100.0))))
        self.leaf_size = leaf_size or int(min(256, max(60, 4 * self.k)))
        self.n_iters = n_iters or max(5, int(round(np.log2(max(n, 2)))))
        self.max_candidates = max_candidates or int(min(60, max(20, 2.5 * self.k)))
        self.delta = delta
        self.epsilon = epsilon
        self.quantize = quantize
        self.approx_width = approx_width

    def _codes(self, X, rs):
        """8-bit codes with one global (clipped) scale, used for the forest and
        the early NN-descent iterations.  ``auto`` enables them for wide data
        when a sampled check shows they preserve neighbour rankings."""
        if self.quantize is False or self._cmetric != _core.METRICS["sqeuclidean"]:
            return None, 1.0
        n, d = X.shape
        if self.quantize == "auto" and (d < 32 or n < 4096 or d > 16384):
            return None, 1.0
        sample = X[rs.choice(n, min(n, 4096), replace=False)]
        values = sample.ravel()
        if values.size > 400_000:  # random entries, not a stride: columns differ
            values = values[rs.randint(values.size, size=400_000)]
        lo, hi = np.quantile(values, [0.0005, 0.9995])
        if not hi > lo:
            return None, 1.0
        scale = (hi - lo) / 255.0

        def encode(A):
            return _core.quantize(np.ascontiguousarray(A, dtype=np.float32), lo, scale, n_threads(self.n_jobs))

        if self.quantize == "auto":  # neighbour-ranking check on a sample
            q, ref = sample[:256], sample
            qc, rc = encode(q).astype(np.float32), encode(ref).astype(np.float32)
            de = ((q * q).sum(1)[:, None] - 2 * q @ ref.T + (ref * ref).sum(1)[None, :])
            dq = ((qc * qc).sum(1)[:, None] - 2 * qc @ rc.T + (rc * rc).sum(1)[None, :])
            de[np.arange(256), np.arange(256)] = np.inf
            dq[np.arange(256), np.arange(256)] = np.inf
            kk = 10
            top_e = np.argpartition(de, kk, axis=1)[:, :kk]
            top_q = np.argpartition(dq, int(kk * self.approx_width), axis=1)[:, :int(kk * self.approx_width)]
            recall = (top_e[:, :, None] == top_q[:, None, :]).any(axis=2).mean()
            if recall < 0.98:
                return None, 1.0
        return encode(X), float(scale * scale)

    def build(self):
        if sp.issparse(self.data):
            raise TypeError("NNDescent requires dense data")
        rs = check_random_state(self.random_state)
        seed = int(rs.randint(np.iinfo(np.int32).max))
        nt = n_threads(self.n_jobs)
        X, cmetric = _prepare(self.data, self.metric)
        self._X, self._cmetric = X, cmetric
        codes, qscale2 = self._codes(X, rs)
        self.quantized_ = codes is not None
        with Timer(f"Building RP forest ({self.n_trees} trees{', 8-bit' if self.quantized_ else ''})...", self.verbose):
            self.perm, self.nodes, self.offsets = _core.build_forest(X, self.n_trees, self.leaf_size, seed, nt,
                                                                     codes=codes)
        with Timer(f"NN-descent for {self.k} nearest neighbors...", self.verbose):
            idx, dist, it = _core.nndescent(X, cmetric, self.k - 1, self.perm, self.nodes, self.offsets,
                                            self.max_candidates, self.n_iters, self.delta, seed + 1, nt,
                                            bool(self.verbose), codes=codes, qscale2=qscale2,
                                            approx_width=self.approx_width)
        del codes
        dist = _finalize(dist, self.metric)
        n = X.shape[0]
        indices = np.empty((n, self.k), dtype=np.int32)
        distances = np.empty((n, self.k), dtype=np.float32)
        indices[:, 0] = np.arange(n)
        distances[:, 0] = 0
        indices[:, 1:] = idx
        distances[:, 1:] = dist
        self._knn_idx = idx
        self.graph_indptr = self.graph_indices = None  # search graph is built on first query
        self._seed = seed
        return indices, distances

    def _search_graph(self):
        """Forward + reverse neighbours (CSR) for best-first search."""
        if self.graph_indptr is None:
            idx = self._knn_idx
            n = idx.shape[0]
            rows = np.repeat(np.arange(n, dtype=np.int32), idx.shape[1])
            cols = idx.ravel()
            ok = cols >= 0
            G = sp.csr_matrix((np.ones(ok.sum(), dtype=np.float32), (rows[ok], cols[ok])), shape=(n, n))
            G = (G + G.T).tocsr()
            self.graph_indptr = G.indptr.astype(np.int64)
            self.graph_indices = G.indices.astype(np.int32)
        return self.graph_indptr, self.graph_indices

    def query(self, query, k):
        if sp.issparse(query):
            query = query.toarray()
        Q, _ = _prepare(query, self.metric)
        eps = (1 + self.epsilon) ** 2 - 1 if self._cmetric == _core.METRICS["sqeuclidean"] else self.epsilon
        with Timer(f"Finding {k} approximate nearest neighbors of new points...", self.verbose):
            indptr, indices = self._search_graph()
            idx, dist = _core.query(self._X, self._cmetric, Q, self.perm, self.nodes, self.offsets,
                                    indptr, indices, k, eps, self._seed + 2,
                                    n_threads(self.n_jobs))
        return idx, _finalize(dist, self.metric)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["data"] = None  # the prepared copy (_X) is all that is needed
        return state


class Sklearn(KNNIndex):
    """Exact neighbours with scikit-learn (any metric, sparse input)."""

    def check_metric(self, metric):
        return _canonical(metric)

    def build(self):
        from sklearn.neighbors import NearestNeighbors
        with Timer(f"Finding {self.k} nearest neighbors with scikit-learn...", self.verbose):
            self._nn = NearestNeighbors(n_neighbors=self.k, metric=self.metric,
                                        metric_params=self.metric_params or None,
                                        n_jobs=self.n_jobs).fit(self.data)
            dist, idx = self._nn.kneighbors(self.data)
        return _self_first(idx.astype(np.int32), dist.astype(np.float32))

    def query(self, query, k):
        dist, idx = self._nn.kneighbors(query, n_neighbors=k)
        return idx.astype(np.int32), dist.astype(np.float32)


class PrecomputedDistanceMatrix(KNNIndex):
    """Neighbours from a full (dense) distance matrix."""

    def __init__(self, distance_matrix, k):
        super().__init__(np.asarray(distance_matrix, dtype=np.float32), k, metric="precomputed")

    def check_metric(self, metric):
        return metric

    def build(self):
        D = self.data
        k = self.k
        idx = np.argpartition(D, k - 1, axis=1)[:, :k] if k < D.shape[0] else np.tile(np.arange(D.shape[0]), (D.shape[0], 1))
        dist = np.take_along_axis(D, idx, axis=1)
        order = np.argsort(dist, axis=1, kind="stable")
        idx = np.take_along_axis(idx, order, axis=1).astype(np.int32)
        dist = np.take_along_axis(dist, order, axis=1).astype(np.float32)
        return _self_first(idx, dist)

    def query(self, query, k):
        D = np.asarray(query, dtype=np.float32)
        idx = np.argpartition(D, k - 1, axis=1)[:, :k]
        dist = np.take_along_axis(D, idx, axis=1)
        order = np.argsort(dist, axis=1, kind="stable")
        return (np.take_along_axis(idx, order, axis=1).astype(np.int32),
                np.take_along_axis(dist, order, axis=1).astype(np.float32))


class PrecomputedNeighbors(KNNIndex):
    """Wrap a precomputed k-NN graph (indices, distances; self in column 0)."""

    def __init__(self, neighbors, distances):
        neighbors = np.asarray(neighbors, dtype=np.int32)
        super().__init__(None, neighbors.shape[1], metric="precomputed")
        self.n_samples = neighbors.shape[0]
        self.neighbors = neighbors
        self.distances = np.asarray(distances, dtype=np.float32)

    def check_metric(self, metric):
        return metric

    def build(self):
        return self.neighbors, self.distances

    def query(self, *args, **kwargs):
        raise RuntimeError("Precomputed neighbors cannot be queried with new data.")


def get_knn_index(data, method, k, metric, metric_params=None, n_jobs=1, random_state=None,
                  verbose=False, **knn_kwargs):
    if isinstance(method, KNNIndex):
        return method
    metric_c = _canonical(metric)
    if metric_c == "precomputed":
        return PrecomputedDistanceMatrix(data, k=k)
    n = data.shape[0]
    common = dict(metric=metric_c, metric_params=metric_params, n_jobs=n_jobs,
                  random_state=random_state, verbose=verbose)
    supported = isinstance(metric_c, str) and metric_c in NNDescent.VALID_METRICS
    if method == "auto":
        if n < 4096:
            method = "exact"
        elif supported and not sp.issparse(data):
            method = "nndescent"
        else:
            method = "sklearn"
    if method in ("nndescent", "approx", "pynndescent"):
        if not supported or sp.issparse(data):
            warnings.warn(f"NN-descent does not support metric={metric!r} or sparse input; "
                          f"falling back to exact search with scikit-learn.")
            return Sklearn(data, k, **common)
        return NNDescent(data, k, **common, **knn_kwargs)
    if method == "exact":
        return BruteForce(data, k, **common)
    if method == "sklearn":
        return Sklearn(data, k, **common)
    raise ValueError(f"Unknown neighbors method `{method}`; use auto, exact, nndescent or sklearn")

"""Fuzzy simplicial set (UMAP graph) construction.

Mirrors ``openTSNE.affinity``: an ``Affinities`` object holds the symmetric
graph ``P`` (scipy CSR) and the k-NN index, and ``to_new(data)`` returns the
(bipartite) memberships of new points to the indexed points.
"""
import numpy as np
import scipy.sparse as sp

from . import _core
from .nearest_neighbors import get_knn_index, PrecomputedNeighbors
from .utils import Timer, n_threads


def smooth_knn_dist(distances, k, n_iter=64, local_connectivity=1.0, bandwidth=1.0, n_jobs=1):
    """Per-point bandwidths ``sigma`` and offsets ``rho`` (umap-learn semantics)."""
    distances = np.ascontiguousarray(distances, dtype=np.float32)
    return _core.smooth_knn_dist(distances, float(k), float(local_connectivity), int(n_iter),
                                 float(bandwidth), True, n_threads(n_jobs))


def compute_membership_strengths(knn_indices, knn_dists, sigmas, rhos, bipartite=False):
    """Return (rows, cols, vals) of the directed membership graph."""
    n, k = knn_indices.shape
    rows = np.repeat(np.arange(n, dtype=np.int32), k)
    cols = knn_indices.ravel().astype(np.int32)
    d = knn_dists.astype(np.float32).ravel() - np.repeat(rhos, k)
    sig = np.repeat(sigmas, k)
    vals = np.ones(d.shape, dtype=np.float32)
    pos = (d > 0) & (sig > 0)
    vals[pos] = np.exp(-d[pos] / sig[pos])
    if not bipartite:
        vals[cols == rows] = 0.0
    keep = cols >= 0
    return rows[keep], cols[keep], vals[keep]


def fuzzy_simplicial_set(knn_indices, knn_dists, n_samples=None, local_connectivity=1.0,
                         set_op_mix_ratio=1.0, n_jobs=1):
    """Symmetric fuzzy simplicial set (fuzzy union of the local fuzzy sets)."""
    n = n_samples or knn_indices.shape[0]
    knn_indices = np.ascontiguousarray(knn_indices, dtype=np.int32)
    knn_dists = np.ascontiguousarray(knn_dists, dtype=np.float32)
    sigmas, rhos = smooth_knn_dist(knn_dists, knn_indices.shape[1],
                                   local_connectivity=local_connectivity, n_jobs=n_jobs)
    indptr, indices, data = _core.fuzzy_union(knn_indices, knn_dists, sigmas, rhos,
                                              float(set_op_mix_ratio), n_threads(n_jobs))
    P = sp.csr_matrix((data, indices, indptr), shape=(n, n))
    P.has_sorted_indices = P.has_canonical_format = True
    return P, sigmas, rhos


class Affinities:
    """Base class. Subclasses set ``self.P`` (n x n CSR) and ``self.knn_index``."""

    def __init__(self, verbose=False):
        self.verbose = verbose
        self.P = None
        self.knn_index = None

    def to_new(self, data, return_distances=False):
        raise NotImplementedError

    @property
    def n_samples(self):
        return self.P.shape[0]


class FuzzySimplicialSet(Affinities):
    """UMAP's fuzzy simplicial set on the k-nearest-neighbour graph.

    Parameters
    ----------
    data: np.ndarray or scipy.sparse matrix
    n_neighbors: int
        Size of the local neighbourhood (the point itself included).
    method: str or KNNIndex
        ``auto`` (exact for n < 4096, NN-descent otherwise), ``exact``,
        ``nndescent`` (alias ``approx``), ``sklearn``, or a ``KNNIndex``.
    metric: str or callable
    metric_params: dict
    local_connectivity: float
    set_op_mix_ratio: float
        1 = fuzzy union (default), 0 = fuzzy intersection.
    knn_index: KNNIndex
        A prebuilt index; ``data`` and ``method`` are then ignored.
    knn_kwargs: dict
        Extra arguments for the k-NN index (e.g. ``n_trees`` for NN-descent).
    """

    def __init__(self, data=None, n_neighbors=15, method="auto", metric="euclidean",
                 metric_params=None, local_connectivity=1.0, set_op_mix_ratio=1.0,
                 n_jobs=1, random_state=None, verbose=False, knn_index=None, knn_kwargs=None):
        super().__init__(verbose=verbose)
        self.n_neighbors = n_neighbors
        self.local_connectivity = local_connectivity
        self.set_op_mix_ratio = set_op_mix_ratio
        self.n_jobs = n_jobs
        if knn_index is None:
            if data is None:
                raise ValueError("Either `data` or `knn_index` must be given")
            k = min(n_neighbors, data.shape[0])
            knn_index = get_knn_index(data, method, k, metric, metric_params, n_jobs=n_jobs,
                                      random_state=random_state, verbose=verbose,
                                      **(knn_kwargs or {}))
        self.knn_index = knn_index
        self.knn_indices, self.knn_distances = knn_index.build()
        self.n_neighbors = self.knn_indices.shape[1]
        with Timer("Constructing fuzzy simplicial set...", verbose):
            self.P, self.sigmas, self.rhos = fuzzy_simplicial_set(
                self.knn_indices, self.knn_distances, knn_index.n_samples,
                local_connectivity, set_op_mix_ratio, n_jobs)

    def to_new(self, data, return_distances=False):
        """Membership strengths of new points to the indexed points
        (n_new x n_samples CSR), as in ``umap.UMAP.transform``."""
        k = self.n_neighbors
        indices, distances = self.knn_index.query(data, k)
        sigmas, rhos = smooth_knn_dist(distances, k, local_connectivity=max(0.0, self.local_connectivity - 1.0),
                                       n_jobs=self.n_jobs)
        rows, cols, vals = compute_membership_strengths(indices, distances, sigmas, rhos, bipartite=True)
        P = sp.csr_matrix((vals, (rows, cols)), shape=(indices.shape[0], self.n_samples))
        P.eliminate_zeros()
        if return_distances:
            return P, indices, distances
        return P


class PrecomputedAffinities(Affinities):
    """Use a given (symmetric, non-negative) graph as the UMAP graph."""

    def __init__(self, affinities):
        super().__init__()
        P = sp.csr_matrix(affinities, dtype=np.float32)
        if P.shape[0] != P.shape[1]:
            raise ValueError("Affinity matrix must be square")
        P.eliminate_zeros()
        P.sort_indices()
        self.P = P

    def to_new(self, data, return_distances=False):
        raise RuntimeError("Precomputed affinities cannot be extended to new data.")


def from_precomputed_knn(indices, distances, **kwargs):
    """Build a ``FuzzySimplicialSet`` from precomputed neighbours (self first)."""
    return FuzzySimplicialSet(knn_index=PrecomputedNeighbors(indices, distances), **kwargs)

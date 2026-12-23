"""UMAP with an openTSNE-style API.

    >>> from umappy import UMAP
    >>> embedding = UMAP(n_neighbors=15, random_state=0).fit(X)   # UMAPEmbedding
    >>> new = embedding.transform(X_new)                          # PartialUMAPEmbedding
    >>> embedding.optimize(n_epochs=100, learning_rate=0.1, inplace=True)

The algorithm follows umap-learn's default (``compatibility_layout=True``,
0.5.x) pipeline: k-NN graph -> fuzzy simplicial set -> spectral
initialisation -> SGD with negative sampling.
"""
import functools
import numbers

import numpy as np
import scipy.sparse as sp
from scipy.optimize import curve_fit
from sklearn.base import BaseEstimator
from sklearn.utils import check_array, check_random_state

from . import _core, initialization as init_mod
from .affinity import Affinities, FuzzySimplicialSet, PrecomputedAffinities
from .utils import Timer, n_threads


class OptimizationInterrupt(InterruptedError):
    """Raised when a callback stops the optimization; carries the embedding."""

    def __init__(self, error, final_embedding):
        super().__init__(error)
        self.error = error
        self.final_embedding = final_embedding


@functools.lru_cache(maxsize=64)
def find_ab_params(spread=1.0, min_dist=0.1):
    """Fit ``a`` and ``b`` of the low-dimensional similarity 1/(1 + a d^(2b))."""

    def curve(x, a, b):
        return 1.0 / (1.0 + a * x ** (2 * b))

    xv = np.linspace(0, spread * 3, 300)
    yv = np.zeros(xv.shape)
    yv[xv < min_dist] = 1.0
    yv[xv >= min_dist] = np.exp(-(xv[xv >= min_dist] - min_dist) / spread)
    params, _ = curve_fit(curve, xv, yv)
    return float(params[0]), float(params[1])


def default_n_epochs(n_samples):
    return 500 if n_samples <= 10000 else 200


def _check_callbacks(callbacks):
    if callbacks is None:
        return []
    if callable(callbacks):
        return [callbacks]
    callbacks = list(callbacks)
    for cb in callbacks:
        if not callable(cb):
            raise ValueError(f"`{cb}` is not callable")
    return callbacks


def _edges(P, prune_epochs, n_jobs=1):
    """Prune weak edges as umap-learn does, and compute sampling rates w / max(w).

    The edges of each block of 32 consecutive heads are interleaved (order by
    block, rank within the head's edge list, head).  Consecutive updates then
    touch different points, so the CPU can overlap them instead of waiting on
    one point's chain of updates, while each thread still owns a contiguous
    range of heads.  Within an epoch umap-learn's order is arbitrary as well."""
    P = sp.csr_matrix(P)
    w = P.data.astype(np.float32, copy=False)
    wmax = float(w.max()) if w.size else 0.0
    return _core.edges(P.indptr.astype(np.int64, copy=False), P.indices.astype(np.int32, copy=False), w,
                       wmax / float(prune_epochs), wmax, n_threads(n_jobs))


def _run_sgd(head_emb, tail_emb, head, tail, rate, n_epochs, a, b, gamma, learning_rate,
             negative_sample_rate, move_other, random_state, n_jobs, callbacks,
             callbacks_every_iters, verbose, callback_embedding):
    rs = check_random_state(random_state)
    seed = int(rs.randint(np.iinfo(np.int64).max, dtype=np.int64))
    callbacks = _check_callbacks(callbacks)
    nt = n_threads(n_jobs)
    step = callbacks_every_iters if callbacks else n_epochs
    step = max(1, int(step))
    for e0 in range(0, n_epochs, step):
        e1 = min(e0 + step, n_epochs)
        _core.sgd(head_emb, tail_emb, head, tail, rate,
                  float(negative_sample_rate), float(a), float(b), float(gamma),
                  float(learning_rate), int(n_epochs), e0, e1, bool(move_other), seed, nt)
        if callbacks:
            stop = False
            for cb in callbacks:
                stop |= bool(cb(e1, None, callback_embedding))
            if stop:
                raise OptimizationInterrupt(None, callback_embedding)
    if verbose:
        print(f"   Optimized {n_epochs} epochs over {head.shape[0]:,} edges")


_OPT_KEYS = ("learning_rate", "negative_sample_rate", "repulsion_strength", "n_jobs",
             "callbacks", "callbacks_every_iters", "random_state", "verbose")


class UMAPEmbedding(np.ndarray):
    """A UMAP embedding: a numpy array that also knows its graph and
    optimisation parameters, so it can be optimised further and can embed new
    points (``transform``).

    Attributes
    ----------
    affinities: Affinities
        The UMAP graph (``affinities.P``) and its k-NN index.
    a, b: float
        Parameters of the low-dimensional similarity.
    optimization_params: dict
        Defaults for ``optimize`` (learning_rate, negative_sample_rate, ...).
    """

    def __new__(cls, embedding, affinities, a, b, n_epochs=None, **optimization_params):
        obj = np.array(embedding, dtype=np.float32, order="C", copy=True).view(cls)
        obj.affinities = affinities
        obj.a = a
        obj.b = b
        obj.n_epochs = n_epochs
        obj.optimization_params = dict(optimization_params)
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.affinities = getattr(obj, "affinities", None)
        self.a = getattr(obj, "a", None)
        self.b = getattr(obj, "b", None)
        self.n_epochs = getattr(obj, "n_epochs", None)
        self.optimization_params = dict(getattr(obj, "optimization_params", {}) or {})

    def _params(self, overrides):
        p = dict(learning_rate=1.0, negative_sample_rate=5, repulsion_strength=1.0, n_jobs=-1,
                 callbacks=None, callbacks_every_iters=50, random_state=None, verbose=False)
        p.update(self.optimization_params)
        for k, v in overrides.items():
            if k not in _OPT_KEYS:
                raise TypeError(f"Unknown optimization parameter `{k}`")
            if v is not None:
                p[k] = v
        return p

    def optimize(self, n_epochs=None, inplace=False, propagate_exception=False, **params):
        """Run ``n_epochs`` epochs of SGD (learning rate decays linearly to 0).

        Parameters
        ----------
        n_epochs: int
            Defaults to 500 for <= 10,000 points and 200 otherwise.
        inplace: bool
        propagate_exception: bool
            Raise ``OptimizationInterrupt`` when a callback stops optimisation.
        **params
            learning_rate, negative_sample_rate, repulsion_strength, n_jobs,
            callbacks, callbacks_every_iters, random_state, verbose.
        """
        embedding = self if inplace else self.copy()
        p = self._params(params)
        n = embedding.shape[0]
        if n_epochs is None:
            n_epochs = self.n_epochs or default_n_epochs(n)
        n_epochs = int(n_epochs)
        prune = n_epochs if n_epochs > 10 else default_n_epochs(n)
        head, tail, rate = _edges(self.affinities.P, prune, p["n_jobs"])
        buf = np.asarray(embedding)
        if not (buf.flags.c_contiguous and buf.dtype == np.float32):
            raise ValueError("Embedding must be a C-contiguous float32 array")
        try:
            with Timer(f"Optimizing layout ({n_epochs} epochs)...", p["verbose"]):
                _run_sgd(buf, buf, head, tail, rate, n_epochs, self.a, self.b,
                         p["repulsion_strength"], p["learning_rate"], p["negative_sample_rate"],
                         True, p["random_state"], p["n_jobs"], p["callbacks"],
                         p["callbacks_every_iters"], p["verbose"], embedding)
        except OptimizationInterrupt as ex:
            if propagate_exception:
                raise
        return embedding

    def prepare_partial(self, X, initialization="weighted", **affinity_params):
        """Prepare new points for optimisation against this (fixed) embedding.

        Parameters
        ----------
        X: array-like
        initialization: str or np.ndarray
            ``weighted`` (membership-weighted mean of neighbours, umap-learn's
            choice), ``median`` (median of neighbours) or ``random``.
        """
        if self.affinities is None or self.affinities.knn_index is None:
            raise RuntimeError("This embedding has no k-NN index; cannot add new points.")
        index = self.affinities.knn_index
        X = _check_X(X, metric=getattr(index, "metric", None))
        P, indices, _ = self.affinities.to_new(X, return_distances=True)
        reference = np.asarray(self)
        if isinstance(initialization, np.ndarray):
            init = np.asarray(initialization, dtype=np.float32)
        elif initialization == "weighted":
            init = init_mod.weighted_mean(P, reference)
        elif initialization == "median":
            init = np.median(reference[indices], axis=1).astype(np.float32)
        elif initialization == "random":
            rs = check_random_state(self.optimization_params.get("random_state"))
            lo, hi = reference.min(axis=0), reference.max(axis=0)
            init = rs.uniform(lo, hi, size=(X.shape[0], reference.shape[1])).astype(np.float32)
        else:
            raise ValueError(f"Unrecognized initialization `{initialization}`")
        params = dict(self.optimization_params)
        params["learning_rate"] = params.get("learning_rate", 1.0) / 4.0
        n_epochs = None if self.n_epochs is None else max(1, int(self.n_epochs // 3))
        return PartialUMAPEmbedding(init, self, P, self.a, self.b, n_epochs=n_epochs, **params)

    def transform(self, X, n_epochs=None, initialization="weighted", **params):
        """Embed new points into this embedding (umap-learn's ``transform``).

        Defaults: ``learning_rate`` = 1/4 of the fit learning rate; ``n_epochs`` =
        a third of the fit's ``n_epochs`` if it was set, else 100 for <= 10,000
        new points and 30 otherwise.
        """
        partial = self.prepare_partial(X, initialization=initialization)
        try:
            partial.optimize(n_epochs=n_epochs, inplace=True, propagate_exception=True, **params)
        except OptimizationInterrupt as ex:
            partial = ex.final_embedding
        return partial

    def __reduce__(self):
        pickled = super().__reduce__()
        state = (self.affinities, self.a, self.b, self.n_epochs, self.optimization_params)
        return pickled[0], pickled[1], (pickled[2], state)

    def __setstate__(self, state):
        nd_state, (self.affinities, self.a, self.b, self.n_epochs, self.optimization_params) = state
        super().__setstate__(nd_state)


class PartialUMAPEmbedding(np.ndarray):
    """New points being embedded into a fixed reference ``UMAPEmbedding``."""

    def __new__(cls, embedding, reference_embedding, P, a, b, n_epochs=None, **optimization_params):
        obj = np.array(embedding, dtype=np.float32, order="C", copy=True).view(cls)
        obj.reference_embedding = reference_embedding
        obj.P = P
        obj.a = a
        obj.b = b
        obj.n_epochs = n_epochs
        obj.optimization_params = dict(optimization_params)
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        for name in ("reference_embedding", "P", "a", "b", "n_epochs"):
            setattr(self, name, getattr(obj, name, None))
        self.optimization_params = dict(getattr(obj, "optimization_params", {}) or {})

    _params = UMAPEmbedding._params

    def optimize(self, n_epochs=None, inplace=False, propagate_exception=False, **params):
        embedding = self if inplace else self.copy()
        p = self._params(params)
        n_new = embedding.shape[0]
        if n_epochs is None:
            n_epochs = self.n_epochs or (100 if n_new <= 10000 else 30)
        n_epochs = int(n_epochs)
        head, tail, rate = _edges(self.P, max(n_epochs, 1), p["n_jobs"])
        buf = np.asarray(embedding)
        tail_emb = np.array(self.reference_embedding, dtype=np.float32, order="C", copy=True)
        try:
            with Timer(f"Optimizing new points ({n_epochs} epochs)...", p["verbose"]):
                _run_sgd(buf, tail_emb, head, tail, rate, n_epochs, self.a, self.b,
                         p["repulsion_strength"], p["learning_rate"], p["negative_sample_rate"],
                         False, p["random_state"], p["n_jobs"], p["callbacks"],
                         p["callbacks_every_iters"], p["verbose"], embedding)
        except OptimizationInterrupt:
            if propagate_exception:
                raise OptimizationInterrupt(None, embedding)
        return embedding


def _check_X(X, metric=None):
    if metric == "precomputed":
        return check_array(X, dtype=np.float32, accept_sparse=False)
    X = check_array(X, dtype=np.float32, accept_sparse="csr", order="C")
    return X


class UMAP(BaseEstimator):
    """Uniform Manifold Approximation and Projection.

    Parameters
    ----------
    n_components: int
        Dimension of the embedding.
    n_neighbors: int
        Size of the local neighbourhood, the point itself included.
    min_dist: float
        Minimum distance between embedded points.
    spread: float
        Scale of the embedded points (together with ``min_dist`` determines
        ``a`` and ``b``).
    n_epochs: int
        Number of SGD epochs; default 500 for <= 10,000 points, else 200.
    learning_rate: float
        Initial SGD learning rate (decays linearly to 0).
    initialization: str or np.ndarray
        ``spectral`` (default), ``pca``, ``random`` or an array of positions.
    metric: str or callable
        Input-space metric. ``euclidean``, ``cosine``, ``correlation``,
        ``manhattan``, ``chebyshev`` and ``sqeuclidean`` are accelerated; any
        other scikit-learn metric, a callable or ``precomputed`` falls back to
        exact search.
    metric_params: dict
    local_connectivity: float
    set_op_mix_ratio: float
    repulsion_strength: float
        Weight of negative samples (``gamma``).
    negative_sample_rate: int
        Negative samples per positive sample.
    a, b: float
        Override the parameters fitted from ``min_dist`` and ``spread``.
    neighbors: str
        ``auto`` (exact below 4096 points, NN-descent above), ``exact``,
        ``nndescent`` (alias ``approx``) or ``sklearn``.
    knn_kwargs: dict
        Extra arguments for the k-NN index (``n_trees``, ``n_iters``,
        ``max_candidates``, ``leaf_size``, ``epsilon``).
    n_jobs: int
        Threads; -1 = all cores.  Results are bit-reproducible for a fixed
        ``random_state`` only with ``n_jobs=1`` (hogwild SGD).
    callbacks: callable or list of callables
        Called as ``callback(epoch, error, embedding)`` every
        ``callbacks_every_iters`` epochs; ``error`` is always ``None``.
        Returning ``True`` stops the optimisation.
    callbacks_every_iters: int
    random_state: int or np.random.RandomState
    verbose: bool
    """

    def __init__(self, n_components=2, n_neighbors=15, min_dist=0.1, spread=1.0, n_epochs=None,
                 learning_rate=1.0, initialization="spectral", metric="euclidean",
                 metric_params=None, local_connectivity=1.0, set_op_mix_ratio=1.0,
                 repulsion_strength=1.0, negative_sample_rate=5, a=None, b=None,
                 neighbors="auto", knn_kwargs=None, n_jobs=-1, callbacks=None,
                 callbacks_every_iters=50, random_state=None, verbose=False):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.spread = spread
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.initialization = initialization
        self.metric = metric
        self.metric_params = metric_params
        self.local_connectivity = local_connectivity
        self.set_op_mix_ratio = set_op_mix_ratio
        self.repulsion_strength = repulsion_strength
        self.negative_sample_rate = negative_sample_rate
        self.a = a
        self.b = b
        self.neighbors = neighbors
        self.knn_kwargs = knn_kwargs
        self.n_jobs = n_jobs
        self.callbacks = callbacks
        self.callbacks_every_iters = callbacks_every_iters
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X=None, affinities=None, initialization=None):
        """Compute the embedding.

        Parameters
        ----------
        X: array-like (n_samples, n_features), sparse matrix or distance matrix
        affinities: Affinities or sparse matrix
            A precomputed UMAP graph (e.g. ``umappy.affinity.FuzzySimplicialSet``).
        initialization: str or np.ndarray
            Overrides the ``initialization`` parameter.

        Returns
        -------
        UMAPEmbedding
        """
        embedding = self.prepare_initial(X, affinities, initialization)
        try:
            embedding.optimize(n_epochs=embedding.n_epochs, inplace=True, propagate_exception=True)
        except OptimizationInterrupt as ex:
            if self.verbose:
                print("Optimization was interrupted by a callback.")
            embedding = ex.final_embedding
        return embedding

    def prepare_initial(self, X=None, affinities=None, initialization=None):
        """Build the graph and the initial layout without optimizing."""
        rs = check_random_state(self.random_state)
        if X is not None:
            X = _check_X(X, metric=self.metric)
        if affinities is None:
            if X is None:
                raise ValueError("Either `X` or `affinities` must be given")
            if not (isinstance(self.n_neighbors, numbers.Integral) and self.n_neighbors >= 2):
                raise ValueError("n_neighbors must be an integer >= 2")
            affinities = FuzzySimplicialSet(
                X, n_neighbors=self.n_neighbors, method=self.neighbors, metric=self.metric,
                metric_params=self.metric_params, local_connectivity=self.local_connectivity,
                set_op_mix_ratio=self.set_op_mix_ratio, n_jobs=self.n_jobs, random_state=rs,
                verbose=self.verbose, knn_kwargs=self.knn_kwargs)
        elif not isinstance(affinities, Affinities):
            affinities = PrecomputedAffinities(affinities)
        n = affinities.P.shape[0]

        if self.a is None or self.b is None:
            a, b = find_ab_params(self.spread, self.min_dist)
        else:
            a, b = float(self.a), float(self.b)

        n_epochs = self.n_epochs if self.n_epochs is not None else default_n_epochs(n)
        init = self.initialization if initialization is None else initialization
        if isinstance(init, np.ndarray):
            init = np.asarray(init, dtype=np.float32)
            if init.shape != (n, self.n_components):
                raise ValueError(f"initialization must have shape {(n, self.n_components)}, got {init.shape}")
            if np.unique(init, axis=0).shape[0] < n:  # umap-learn: jitter duplicates
                from sklearn.neighbors import KDTree
                dist, _ = KDTree(init).query(init, k=2)
                nndist = np.mean(dist[:, 1])
                init = init + rs.normal(scale=0.001 * nndist, size=init.shape).astype(np.float32)
        elif init == "spectral":
            prune = n_epochs if n_epochs > 10 else default_n_epochs(n)
            P = affinities.P
            keep = P.data >= P.data.max() / float(prune)
            kept = np.zeros(keep.size + 1, dtype=P.indptr.dtype)
            np.cumsum(keep, out=kept[1:])
            G = sp.csr_matrix((P.data[keep], P.indices[keep], kept[P.indptr]), shape=P.shape)
            data = X if (X is not None and self.metric != "precomputed") else None
            init = init_mod.spectral(G, self.n_components, data=data, metric=self.metric,
                                     metric_params=self.metric_params, random_state=rs,
                                     n_jobs=self.n_jobs, verbose=self.verbose)
        elif init == "pca":
            if X is None or self.metric == "precomputed":
                raise ValueError("PCA initialization requires the data matrix `X`")
            init = init_mod.pca(X, self.n_components, random_state=rs, verbose=self.verbose)
        elif init == "random":
            init = init_mod.random(n, self.n_components, random_state=rs)
        else:
            raise ValueError(f"Unrecognized initialization `{init}`")
        init = init_mod.rescale(init)

        return UMAPEmbedding(
            init, affinities, a, b, n_epochs=self.n_epochs,
            learning_rate=self.learning_rate, negative_sample_rate=self.negative_sample_rate,
            repulsion_strength=self.repulsion_strength, n_jobs=self.n_jobs,
            callbacks=self.callbacks, callbacks_every_iters=self.callbacks_every_iters,
            random_state=rs, verbose=self.verbose)

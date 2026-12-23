"""Tests for umappy; component tests compare against umap-learn when installed."""
import pickle
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.datasets import load_digits, make_blobs
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

import umappy
from umappy import UMAP, affinity, initialization, nearest_neighbors
from umappy.sklearn import UMAP as SkUMAP

try:
    import umap as umap_learn  # noqa: F811
    from umap.umap_ import fuzzy_simplicial_set as ul_fuzzy, smooth_knn_dist as ul_smooth
    from umap.umap_ import find_ab_params as ul_find_ab
    from umap.spectral import spectral_layout as ul_spectral
except ImportError:  # pragma: no cover
    umap_learn = None

needs_ul = pytest.mark.skipif(umap_learn is None, reason="umap-learn not installed")
warnings.filterwarnings("ignore", category=FutureWarning)


@pytest.fixture(scope="module")
def digits():
    X, y = load_digits(return_X_y=True)
    return X.astype(np.float32), y


@pytest.fixture(scope="module")
def blobs():
    X, y = make_blobs(8000, n_features=40, centers=8, cluster_std=2.0, random_state=0)
    return X.astype(np.float32), y


def exact_knn(X, k):
    return NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)


def knn_acc(Y, y):
    from sklearn.model_selection import cross_val_score
    return cross_val_score(KNeighborsClassifier(10), Y, y, cv=5).mean()


# --- components vs umap-learn -------------------------------------------------

@needs_ul
def test_find_ab_params_match():
    for spread, md in [(1.0, 0.1), (1.0, 0.5), (2.0, 0.0)]:
        np.testing.assert_allclose(umappy.find_ab_params(spread, md), ul_find_ab(spread, md), rtol=1e-6)


@needs_ul
def test_smooth_knn_dist_matches(digits):
    X, _ = digits
    d, i = exact_knn(X, 15)
    d = d.astype(np.float32)
    for lc in [1.0, 2.0, 1.5]:
        s1, r1 = affinity.smooth_knn_dist(d, 15, local_connectivity=lc)
        s2, r2 = ul_smooth(d, 15.0, local_connectivity=lc)
        np.testing.assert_allclose(r1, r2, rtol=1e-5)
        np.testing.assert_allclose(s1, s2, rtol=1e-4)


@needs_ul
def test_fuzzy_simplicial_set_matches(digits):
    X, _ = digits
    d, i = exact_knn(X, 15)
    P1, _, _ = affinity.fuzzy_simplicial_set(i.astype(np.int32), d.astype(np.float32))
    P2, _, _ = ul_fuzzy(X, 15, 0, "euclidean", knn_indices=i, knn_dists=d.astype(np.float32),
                        compatibility_layout=True)
    diff = abs(P1 - P2.tocsr())
    assert diff.max() < 1e-5
    assert P1.nnz == P2.tocsr().nnz


def test_exact_knn_matches_sklearn(digits):
    X, _ = digits
    idx, dist = nearest_neighbors.BruteForce(X, 15).build()
    d, i = exact_knn(X, 15)
    assert (idx[:, 0] == np.arange(len(X))).all()
    np.testing.assert_allclose(dist, d, atol=1e-3)


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "manhattan", "correlation", "chebyshev"])
def test_nndescent_recall(blobs, metric):
    X, _ = blobs
    k = 15
    idx, dist = nearest_neighbors.NNDescent(X, k, metric=metric, n_jobs=-1, random_state=0).build()
    ex = NearestNeighbors(n_neighbors=k, metric=metric, algorithm="brute").fit(X)
    d_ex, i_ex = ex.kneighbors(X)
    recall = np.mean([len(set(a) & set(b)) for a, b in zip(idx, i_ex)]) / k
    assert recall > (0.95 if metric == "chebyshev" else 0.97), recall
    # reported distances are true distances
    rel = np.abs(np.sort(dist, axis=1)[:, -1] / d_ex[:, -1] - 1)
    assert np.mean(rel < 0.05) > 0.99
    assert (idx[:, 0] == np.arange(len(X))).all()


def test_nndescent_query(blobs):
    X, _ = blobs
    index = nearest_neighbors.NNDescent(X[:6000], 15, n_jobs=-1, random_state=0)
    index.build()
    qi, qd = index.query(X[6000:], 10)
    ei = NearestNeighbors(n_neighbors=10).fit(X[:6000]).kneighbors(X[6000:], return_distance=False)
    recall = np.mean([len(set(a) & set(b)) for a, b in zip(qi, ei)]) / 10
    assert recall > 0.95, recall


@needs_ul
def test_spectral_matches_umap_learn(digits):
    X, _ = digits
    P = UMAP(random_state=0).prepare_initial(X).affinities.P
    ours = initialization._spectral_connected(sp.csr_matrix(P, dtype=np.float64), 2, 0)
    theirs = ul_spectral(None, P, 2, np.random.RandomState(0))
    Q1, _ = np.linalg.qr(ours)
    Q2, _ = np.linalg.qr(theirs)
    cos = np.linalg.svd(Q1.T @ Q2)[1]
    assert cos.min() > 0.999, cos


# --- end-to-end quality -------------------------------------------------------

@needs_ul
def test_quality_close_to_umap_learn(digits):
    X, y = digits
    ours = np.asarray(UMAP(random_state=0, n_jobs=1).fit(X))
    theirs = umap_learn.UMAP(random_state=0, compatibility_layout=True).fit_transform(X)
    assert knn_acc(ours, y) > knn_acc(theirs, y) - 0.01
    from sklearn.manifold import trustworthiness
    assert trustworthiness(X, ours, n_neighbors=15) > trustworthiness(X, theirs, n_neighbors=15) - 0.005


def test_reproducible_single_thread(digits):
    X, _ = digits
    a = UMAP(random_state=42, n_jobs=1).fit(X)
    b = UMAP(random_state=42, n_jobs=1).fit(X)
    np.testing.assert_array_equal(a, b)


def test_multithreaded_quality(blobs):
    X, y = blobs
    Y = UMAP(random_state=0, n_jobs=-1).fit(X)
    assert knn_acc(np.asarray(Y), y) > 0.99


# --- openTSNE-style API -------------------------------------------------------

def test_embedding_api(digits):
    X, y = digits
    E = UMAP(random_state=0).fit(X[:1500])
    assert isinstance(E, umappy.UMAPEmbedding) and E.shape == (1500, 2)
    assert E.affinities.P.shape == (1500, 1500)
    E2 = E.optimize(n_epochs=20, learning_rate=0.1)
    assert E2 is not E and not np.allclose(E2, E)
    E.optimize(n_epochs=5, inplace=True)
    T = E.transform(X[1500:])
    assert isinstance(T, umappy.PartialUMAPEmbedding) and T.shape == (297, 2)
    clf = KNeighborsClassifier(10).fit(np.asarray(E), y[:1500])
    assert clf.score(np.asarray(T), y[1500:]) > 0.9
    P = E.prepare_partial(X[1500:])
    assert P.shape == (297, 2)
    P.optimize(n_epochs=10, inplace=True)


def test_transform_large(blobs):
    X, y = blobs
    E = UMAP(random_state=0).fit(X[:6000])  # NN-descent index
    T = E.transform(X[6000:])
    clf = KNeighborsClassifier(10).fit(np.asarray(E), y[:6000])
    assert clf.score(np.asarray(T), y[6000:]) > 0.98


def test_pickle(digits):
    X, _ = digits
    E = UMAP(random_state=0, n_epochs=20).fit(X[:1000])
    E2 = pickle.loads(pickle.dumps(E))
    np.testing.assert_array_equal(E, E2)
    assert E2.a == E.a and E2.affinities.P.nnz == E.affinities.P.nnz
    E2.transform(X[1000:1100])


def test_pickle_nndescent(blobs):
    X, _ = blobs
    E = UMAP(random_state=0, n_epochs=10).fit(X[:5000])
    E2 = pickle.loads(pickle.dumps(E))
    a = E.transform(X[5000:5100], random_state=1, n_jobs=1)
    b = E2.transform(X[5000:5100], random_state=1, n_jobs=1)
    np.testing.assert_allclose(a, b)


def test_callbacks(digits):
    X, _ = digits
    calls = []

    def cb(it, err, emb):
        calls.append(it)
        return it >= 100

    E = UMAP(random_state=0, callbacks=cb, callbacks_every_iters=50, n_epochs=500).fit(X)
    assert calls == [50, 100]
    assert E.shape == (1797, 2)


def test_initializations(digits):
    X, _ = digits
    for init in ["spectral", "pca", "random", np.random.RandomState(0).normal(size=(len(X), 2))]:
        E = UMAP(initialization=init, random_state=0, n_epochs=20).fit(X)
        assert np.isfinite(E).all()


def test_n_components_3_and_high(digits):
    X, _ = digits
    assert UMAP(n_components=3, random_state=0, n_epochs=50).fit(X).shape == (1797, 3)
    assert UMAP(n_components=80, random_state=0, n_epochs=20, initialization="random").fit(X).shape == (1797, 80)


def test_metrics_and_inputs(digits):
    X, _ = digits
    for metric in ["cosine", "manhattan", "correlation", "minkowski", "hamming"]:
        E = UMAP(metric=metric, random_state=0, n_epochs=20).fit(X)
        assert np.isfinite(E).all()
    E = UMAP(metric=lambda a, b: np.abs(a - b).sum(), random_state=0, n_epochs=10).fit(X[:300])
    assert np.isfinite(E).all()
    D = NearestNeighbors().fit(X).kneighbors_graph(X, n_neighbors=len(X), mode="distance").toarray()
    E = UMAP(metric="precomputed", random_state=0, n_epochs=20).fit(D)
    assert np.isfinite(E).all()
    E = UMAP(random_state=0, n_epochs=20).fit(sp.csr_matrix(X))
    assert np.isfinite(E).all()


def test_disconnected_graph():
    X = np.vstack([np.random.RandomState(i).normal(loc=100 * i, size=(200, 5)) for i in range(6)]).astype(np.float32)
    E = UMAP(n_neighbors=10, random_state=0).fit(X)
    assert np.isfinite(E).all()


def test_precomputed_affinities(digits):
    X, _ = digits
    aff = affinity.FuzzySimplicialSet(X, n_neighbors=10, random_state=0)
    E = UMAP(random_state=0, n_epochs=20).fit(affinities=aff)
    assert E.shape == (1797, 2)
    E = UMAP(random_state=0, n_epochs=20).fit(affinities=aff.P)
    assert E.shape == (1797, 2)


def test_tiny_inputs():
    X = np.random.RandomState(0).normal(size=(12, 3)).astype(np.float32)
    E = UMAP(n_neighbors=15, random_state=0).fit(X)
    assert E.shape == (12, 2) and np.isfinite(E).all()


def test_sklearn_api(digits):
    X, _ = digits
    m = SkUMAP(random_state=0, n_epochs=50)
    Y = m.fit_transform(X[:1500])
    assert isinstance(Y, np.ndarray) and type(Y) is np.ndarray and Y.shape == (1500, 2)
    assert m.transform(X[1500:]).shape == (297, 2)
    from sklearn.base import clone
    clone(m)


def test_fuzzy_union_matches_scipy():
    rs = np.random.RandomState(0)
    X = rs.normal(size=(5000, 5)).astype(np.float32)
    idx, dist = nearest_neighbors.NNDescent(X, 15, n_jobs=-1, random_state=0).build()
    for mix in (1.0, 0.3, 0.0):
        P, sig, rho = affinity.fuzzy_simplicial_set(idx, dist, set_op_mix_ratio=mix, n_jobs=-1)
        r, c, v = affinity.compute_membership_strengths(idx, dist, sig, rho)
        A = sp.csr_matrix((v, (r, c)), shape=P.shape)
        prod = A.multiply(A.T)
        expected = mix * (A + A.T - prod) + (1 - mix) * prod
        assert abs(P - expected).max() < 1e-6
        assert abs(P - P.T).max() < 1e-6


def test_edges_order_and_rates():
    from umappy.umap import _edges
    rs = np.random.RandomState(0)
    P = affinity.FuzzySimplicialSet(rs.normal(size=(5000, 5)), n_jobs=-1, random_state=0).P
    head, tail, rate = _edges(P, 200, n_jobs=-1)
    C = P.tocoo()
    keep = C.data >= C.data.max() / 200
    h, t, w = C.row[keep], C.col[keep], C.data[keep]
    rank = np.arange(h.size) - np.searchsorted(h, h)
    order = np.lexsort((h, rank, h >> 5))
    np.testing.assert_array_equal(head, h[order])
    np.testing.assert_array_equal(tail, t[order])
    np.testing.assert_allclose(rate / 2.0 ** 31, w[order] / w.max(), rtol=1e-6)


def test_knn_graph_independent_of_threads():
    X = np.random.RandomState(0).normal(size=(6000, 40)).astype(np.float32)
    a = nearest_neighbors.NNDescent(X, 15, n_jobs=1, random_state=0).build()
    b = nearest_neighbors.NNDescent(X, 15, n_jobs=7, random_state=0).build()
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_multilevel_spectral_matches_lanczos(monkeypatch):
    import scipy.linalg
    # sides 4:3:1 keep the leading eigenvalues apart (4:2:1 would make the 2nd and 3rd equal)
    X = np.random.RandomState(0).uniform(size=(20000, 3)) * [4, 3, 1]
    P = affinity.FuzzySimplicialSet(X, n_jobs=-1, random_state=0).P
    fast = initialization._spectral_connected(P, 2, 0)
    monkeypatch.setattr(initialization, "MULTILEVEL_MIN", 10 ** 9)
    ref = initialization._spectral_connected(P, 2, 0, tol=1e-6)
    cos = np.linalg.svd(scipy.linalg.orth(fast).T @ scipy.linalg.orth(ref))[1]
    assert cos.min() > 0.999


def test_concurrent_fits_and_fork():
    import os
    from concurrent.futures import ThreadPoolExecutor
    X = np.random.RandomState(0).normal(size=(5000, 10)).astype(np.float32)
    with ThreadPoolExecutor(3) as ex:
        for Y in ex.map(lambda s: UMAP(random_state=s, n_epochs=20).fit(X), range(3)):
            assert np.isfinite(Y).all()
    if not hasattr(os, "fork"):
        return
    import signal
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # fork in a threaded process
        pid = os.fork()
    if pid == 0:  # the child must not wait for the parent's workers
        signal.alarm(30)
        idx, _ = nearest_neighbors.NNDescent(X, 15, n_jobs=4, random_state=0).build()
        os._exit(0 if (idx >= 0).all() else 1)
    assert os.waitpid(pid, 0)[1] == 0


@pytest.mark.parametrize("nsr", [1, 5, 11, 2.5])
def test_negative_sample_rates(digits, nsr):
    X, y = digits
    Y = np.asarray(UMAP(random_state=0, negative_sample_rate=nsr).fit(X))
    assert np.isfinite(Y).all()
    assert knn_acc(Y, y) > 0.95

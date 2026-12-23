"""Compare umappy with umap-learn: run time and embedding quality.

usage: python bench/compare.py digits mnist fmnist [--n-jobs N] [--subsample N]
"""
import argparse
import json
import os
import time
import warnings

import numpy as np
from sklearn.manifold import trustworthiness
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

warnings.filterwarnings("ignore")
HERE = os.path.dirname(__file__)


def load(name, subsample=None, seed=0):
    d = np.load(os.path.join(HERE, "data", f"{name}.npz"))
    X, y = d["X"].astype(np.float32), d["y"]
    if subsample and subsample < X.shape[0]:
        idx = np.random.RandomState(seed).choice(X.shape[0], subsample, replace=False)
        X, y = X[idx], y[idx]
    return X, y


def exact_knn(X, k):
    return NearestNeighbors(n_neighbors=k + 1, n_jobs=-1).fit(X).kneighbors(X, return_distance=False)[:, 1:]


def quality(X, Y, y, knn_hd, k=15, n_eval=5000, seed=0):
    rs = np.random.RandomState(seed)
    idx = rs.choice(X.shape[0], min(n_eval, X.shape[0]), replace=False)
    knn_ld = NearestNeighbors(n_neighbors=k + 1).fit(Y).kneighbors(Y[idx], return_distance=False)[:, 1:]
    pres = np.mean([len(set(a) & set(b)) / k for a, b in zip(knn_hd[idx], knn_ld)])
    acc = cross_val_score(KNeighborsClassifier(10), Y[idx], y[idx], cv=5).mean()
    tw = trustworthiness(X[idx], Y[idx], n_neighbors=k)
    return dict(knn_preservation=round(float(pres), 4), knn_accuracy=round(float(acc), 4),
                trustworthiness=round(float(tw), 4))


def run_umappy(X, n_jobs, seed):
    from umappy import UMAP
    t = time.perf_counter()
    Y = UMAP(n_jobs=n_jobs, random_state=seed).fit(X)
    return np.asarray(Y), time.perf_counter() - t


def run_umap_learn(X, n_jobs, seed, compatibility_layout=True):
    import umap
    t = time.perf_counter()
    # umap-learn forces n_jobs=1 when random_state is set; leave it unset for n_jobs > 1
    kw = dict(random_state=seed) if n_jobs == 1 else {}
    Y = umap.UMAP(n_jobs=n_jobs, compatibility_layout=compatibility_layout, **kw).fit_transform(X)
    return Y, time.perf_counter() - t


def run_umap_learn_modern(X, n_jobs, seed):
    """umap-learn 0.6's opt-in pipeline (Adam, recursive initialisation)."""
    return run_umap_learn(X, n_jobs, seed, compatibility_layout=False)


IMPLS = {"umappy": run_umappy, "umap-learn": run_umap_learn, "umap-learn-modern": run_umap_learn_modern}


def warm_up(fn, n_jobs=-1):
    """Compile everything fn needs: exact neighbours (n < 4096) and NN-descent (n >= 4096)."""
    fn(load("digits")[0][:500], n_jobs, 0)
    fn(load("mnist", 5000)[0], n_jobs, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--subsample", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default=None, help="directory to save embeddings")
    args = ap.parse_args()

    # warm up numba JIT so that umap-learn timings exclude compilation
    t = time.perf_counter()
    for fn in IMPLS.values():
        warm_up(fn, args.n_jobs)
    print(f"warm-up: {time.perf_counter() - t:.1f}s")

    results = []
    for name in args.datasets:
        X, y = load(name, args.subsample)
        knn_hd = exact_knn(X, 15)
        for impl, fn in IMPLS.items():
            Y, secs = fn(X, args.n_jobs, args.seed)
            q = quality(X, Y, y, knn_hd)
            r = dict(dataset=name, n=X.shape[0], d=X.shape[1], impl=impl, seconds=round(secs, 2), **q)
            print(json.dumps(r), flush=True)
            results.append(r)
            if args.save:
                os.makedirs(args.save, exist_ok=True)
                np.save(os.path.join(args.save, f"{name}_{impl}.npy"), Y)
    return results


if __name__ == "__main__":
    main()

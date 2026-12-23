"""Larger synthetic data: Gaussian mixtures on random low-dim manifolds."""
import sys, time, warnings
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
warnings.filterwarnings("ignore")

def make(n, d, n_clusters=20, intrinsic=5, seed=0):
    rs = np.random.RandomState(seed)
    y = rs.randint(n_clusters, size=n)
    centers = rs.normal(scale=6.0, size=(n_clusters, intrinsic))
    Z = centers[y] + rs.normal(size=(n, intrinsic))
    A = rs.normal(size=(intrinsic, d))
    X = np.tanh(Z @ A / np.sqrt(intrinsic)) + 0.05 * rs.normal(size=(n, d))
    return X.astype(np.float32), y

def acc(Y, y, m=20000):
    idx = np.random.RandomState(0).choice(len(y), min(m, len(y)), replace=False)
    tr, te = idx[: len(idx) // 2], idx[len(idx) // 2:]
    return KNeighborsClassifier(10).fit(Y[tr], y[tr]).score(Y[te], y[te])

def main():
    which = sys.argv[1:] or ["umappy", "umap-learn", "umap-learn-modern"]
    for n, d in [(250_000, 50), (250_000, 8), (1_000_000, 50)]:
        X, y = make(n, d)
        for impl in which:
            if impl == "umap-learn" and n > 300_000:
                continue
            if impl == "umappy":
                from umappy import UMAP
                t = time.perf_counter(); Y = np.asarray(UMAP(random_state=0).fit(X)); dt = time.perf_counter() - t
            else:
                import umap
                compat = impl == "umap-learn"
                umap.UMAP(compatibility_layout=compat).fit(X[:5000])  # >= 4096: compiles NN-descent
                t = time.perf_counter(); Y = umap.UMAP(compatibility_layout=compat).fit_transform(X); dt = time.perf_counter() - t
            print(f"n={n:>9,} d={d:>3} {impl:>17}: {dt:7.2f}s  kNN acc {acc(Y, y):.4f}", flush=True)


if __name__ == "__main__":
    main()

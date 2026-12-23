"""Fit on MNIST train (60k), transform test (10k): time + kNN accuracy of test points."""
import os, time, warnings
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
warnings.filterwarnings("ignore")
HERE = os.path.dirname(__file__)
d = np.load(f"{HERE}/data/mnist.npz")
X, y = d["X"].astype(np.float32), d["y"]
Xtr, ytr, Xte, yte = X[:60000], y[:60000], X[60000:], y[60000:]

def score(Etr, Ete):
    return KNeighborsClassifier(10).fit(Etr, ytr).score(Ete, yte)

from umappy import UMAP
t = time.perf_counter(); E = UMAP(random_state=0).fit(Xtr); t_fit = time.perf_counter() - t
t = time.perf_counter(); T = E.transform(Xte); t_tr = time.perf_counter() - t
print(f"umappy:     fit {t_fit:.2f}s  transform {t_tr:.2f}s  test kNN acc {score(np.asarray(E), np.asarray(T)):.4f}")

import umap
for name, compat in [("umap-learn", True), ("umap-learn-modern", False)]:
    umap.UMAP(compatibility_layout=compat).fit(Xtr[:5000]).transform(Xte[:100])  # JIT warm-up
    m = umap.UMAP(compatibility_layout=compat)
    t = time.perf_counter(); Etr = m.fit_transform(Xtr); t_fit = time.perf_counter() - t
    t = time.perf_counter(); Ete = m.transform(Xte); t_tr = time.perf_counter() - t
    print(f"{name}: fit {t_fit:.2f}s  transform {t_tr:.2f}s  test kNN acc {score(Etr, Ete):.4f}", flush=True)

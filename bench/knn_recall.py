"""k-NN recall/time of umappy's NN-descent vs PyNNDescent (umap-learn settings)."""
import os, sys, time, warnings
import numpy as np
from sklearn.neighbors import NearestNeighbors
warnings.filterwarnings("ignore")
HERE = os.path.dirname(__file__)
name = sys.argv[1] if len(sys.argv) > 1 else "mnist"
metric = sys.argv[2] if len(sys.argv) > 2 else "euclidean"
X = np.load(f"{HERE}/data/{name}.npz")["X"].astype(np.float32)
k = 15
cache = f"{HERE}/data/{name}_{metric}_knn{k}.npy"
if not os.path.exists(cache):
    t = time.perf_counter()
    nn = NearestNeighbors(n_neighbors=k, metric=metric, algorithm="brute", n_jobs=-1).fit(X)
    np.save(cache, nn.kneighbors(X, return_distance=False).astype(np.int32))
    print(f"exact kNN: {time.perf_counter() - t:.1f}s")
exact = np.load(cache)

def recall(idx):
    return np.mean([len(set(a) & set(b)) for a, b in zip(idx, exact)]) / k

from umappy.nearest_neighbors import NNDescent
import json
configs = [json.loads(c) for c in sys.argv[3:]] or [dict(), dict(quantize=False)]
for cfg in configs:
    t = time.perf_counter()
    idx, _ = NNDescent(X, k, metric=metric, n_jobs=-1, random_state=0, **cfg).build()
    print(f"umappy {cfg}: {time.perf_counter() - t:.2f}s recall={recall(idx):.4f}", flush=True)

from pynndescent import NNDescent as PyNND
n = X.shape[0]
PyNND(X[:1000], n_neighbors=k)  # JIT warm-up
t = time.perf_counter()
p = PyNND(X, n_neighbors=k, metric=metric, n_trees=min(64, 5 + int(round(n ** 0.5 / 20.0))),
          n_iters=max(5, int(round(np.log2(n)))), max_candidates=60, low_memory=True, n_jobs=-1, compressed=False)
idx, _ = p.neighbor_graph
print(f"pynndescent (umap-learn 0.5 settings): {time.perf_counter() - t:.2f}s recall={recall(idx):.4f}")

"""Quality over several runs (mean ± sd) for umappy and both umap-learn pipelines."""
import sys, warnings
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
from compare import load, exact_knn, quality, IMPLS, warm_up
warnings.filterwarnings("ignore")
name = sys.argv[1] if len(sys.argv) > 1 else "fmnist"
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
X, y = load(name)
knn = exact_knn(X, 15)
for impl, fn in IMPLS.items():
    warm_up(fn)
    rows = [quality(X, fn(X, -1, s)[0], y, knn, seed=s) for s in range(runs)]
    keys = rows[0].keys()
    print(impl, {k: f"{np.mean([r[k] for r in rows]):.4f} ± {np.std([r[k] for r in rows]):.4f}" for k in keys}, flush=True)

"""Fresh-process time including import: umap-learn with an empty and a filled numba cache."""
import os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = r'''
import sys, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
X = np.load(sys.argv[2])["X"].astype(np.float32); t = time.perf_counter()
if sys.argv[1] == "umappy":
    from umappy import UMAP; UMAP().fit(X)
else:
    import umap; umap.UMAP(compatibility_layout=sys.argv[1] == "umap-learn").fit_transform(X)
print(time.perf_counter() - t)
'''
for name in sys.argv[1:] or ["digits", "mnist"]:
    for impl in ["umappy", "umap-learn", "umap-learn-modern"]:
        with tempfile.TemporaryDirectory() as cache:
            ts = [float(subprocess.run([sys.executable, "-c", CODE, impl, f"{HERE}/data/{name}.npz"], check=True,
                                       capture_output=True, text=True, env={**os.environ, "NUMBA_CACHE_DIR": cache}).stdout)
                  for _ in range(4)]
        print(f"{name:>8} {impl:>17}: first {ts[0]:.2f}s  later (median of 3) {sorted(ts[1:])[1]:.2f}s", flush=True)

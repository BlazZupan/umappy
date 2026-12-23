"""Run umappy, umap-learn and openTSNE on every data set (default parameters,
all cores). Each run is a fresh process that first warms up on 500 and 5000
points (so umap-learn's numba JIT, including NN-descent, is not timed) and is
killed after 10 minutes. Fits under 30 s are repeated 5 times; the time is the median.
Writes report/results/<dataset>_<method>.npy and report/results/times.json."""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
DATASETS = ["digits", "mnist", "fmnist", "macosko_2015", "shekhar_2016", "tasic_2018",
            "hochgerner_2018", "synthetic_250k"]
METHODS = ["umappy", "umap-learn", "umap-learn-modern", "opentsne"]
TIMEOUT = 600

WORKER = r'''
import sys, time, warnings, numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, "{root}/bench"); sys.path.insert(0, "{root}/report")
from datasets import load
method, name, out = sys.argv[1:4]
def fit(X):
    if method == "umappy":
        from umappy import UMAP
        return np.asarray(UMAP(random_state=0).fit(X))
    if method.startswith("umap-learn"):
        import umap
        return umap.UMAP(compatibility_layout=method == "umap-learn", n_jobs=-1).fit_transform(X)
    from openTSNE import TSNE
    return np.asarray(TSNE(n_jobs=-1, random_state=0).fit(X))
fit(load("digits")[0][:500])                     # warm-up: exact neighbours
fit(load("mnist")[0][:5000])                     # warm-up: NN-descent (n >= 4096)
X, y = load(name)
t = time.perf_counter(); Y = fit(X); ts = [time.perf_counter() - t]
np.save(out, Y.astype(np.float32))
while ts[0] < 30 and len(ts) < 5 and method != "opentsne":
    t = time.perf_counter(); fit(X); ts.append(time.perf_counter() - t)
print("runs", *[round(v, 3) for v in ts], file=sys.stderr); print(float(np.median(ts)))
'''

def main():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "times.json")
    times = json.load(open(path)) if os.path.exists(path) else {}
    code = WORKER.format(root=os.path.dirname(HERE))
    for name in DATASETS:
        for m in METHODS:
            key = f"{name}/{m}"
            if key in times:
                continue
            out = os.path.join(OUT, f"{name}_{m}.npy")
            try:
                r = subprocess.run([sys.executable, "-c", code, m, name, out], capture_output=True,
                                   text=True, timeout=TIMEOUT)
                times[key] = float(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else None
                print(r.stderr[-2000:].strip())
            except subprocess.TimeoutExpired:
                times[key] = "timeout"
            print(f"{name:>16} {m:>17}: {times[key]}", flush=True)
            json.dump(times, open(path, "w"), indent=1)

if __name__ == "__main__":
    main()

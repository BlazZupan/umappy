"""Side-by-side plots of saved embeddings (bench/out/<dataset>_<impl>.npy)."""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE = os.path.dirname(__file__)
names = sys.argv[1:] or ["digits", "mnist", "fmnist"]
fig, axes = plt.subplots(len(names), 3, figsize=(15, 5 * len(names)))
axes = np.atleast_2d(axes)
for r, name in enumerate(names):
    y = np.load(f"{HERE}/data/{name}.npz")["y"]
    for c, impl in enumerate(["umappy", "umap-learn", "umap-learn-modern"]):
        Y = np.load(f"{HERE}/out/{name}_{impl}.npy")
        ax = axes[r, c]
        ax.scatter(Y[:, 0], Y[:, 1], c=y, cmap="tab10", s=0.3 if len(y) > 5000 else 3, rasterized=True)
        ax.set_title(f"{name}: {impl}")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal", "datalim")
plt.tight_layout()
plt.savefig(f"{HERE}/out/comparison.png", dpi=80)
print(f"{HERE}/out/comparison.png")

"""Download/cache benchmark datasets into bench/data/*.npz."""
import os, numpy as np
from sklearn.datasets import fetch_openml, load_digits
D = os.path.join(os.path.dirname(__file__), "data"); os.makedirs(D, exist_ok=True)
X, y = load_digits(return_X_y=True)
np.savez_compressed(f"{D}/digits.npz", X=X.astype(np.float32), y=y)
for name, oid in [("mnist", "mnist_784"), ("fmnist", "Fashion-MNIST")]:
    if os.path.exists(f"{D}/{name}.npz"): continue
    X, y = fetch_openml(oid, return_X_y=True, as_frame=False, parser="liac-arff")
    np.savez_compressed(f"{D}/{name}.npz", X=X.astype(np.float32), y=y.astype(int))
    print(name, X.shape)

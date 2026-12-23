"""Data sets used in the report (all as float32 matrices + integer labels)."""
import os
import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench", "data")

INFO = {
    "digits": ("Digits", "8×8 handwritten digits (scikit-learn)"),
    "mnist": ("MNIST", "28×28 handwritten digits"),
    "fmnist": ("Fashion-MNIST", "28×28 clothing images"),
    "macosko_2015": ("Macosko 2015", "mouse retina, Drop-seq"),
    "shekhar_2016": ("Shekhar 2016", "mouse retinal bipolar cells, Drop-seq"),
    "tasic_2018": ("Tasic 2018", "mouse neocortex, Smart-seq2"),
    "hochgerner_2018": ("Hochgerner 2018", "mouse dentate gyrus, 10x"),
    "synthetic_250k": ("Synthetic 250k", "20 Gaussian clusters on a 5-D manifold"),
}


def load(name):
    if name == "synthetic_250k":
        import sys
        sys.path.insert(0, os.path.join(DATA, "..", ".."))
        from bench.scaling import make
        return make(250_000, 50)
    d = np.load(os.path.join(DATA, f"{name}.npz"), allow_pickle=False)
    return d["X"].astype(np.float32), d["y"]


def label_names(name):
    path = os.path.join(DATA, f"{name}.npz")
    if name in ("macosko_2015", "shekhar_2016", "tasic_2018", "hochgerner_2018"):
        names = np.load(path, allow_pickle=False)["label_names"]
        return [str(v).replace("juevnile", "juvenile") for v in names]  # typo in source labels
    if name == "fmnist":
        return ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt",
                "Sneaker", "Bag", "Ankle boot"]
    if name == "synthetic_250k":
        return [f"cluster {i}" for i in range(20)]
    return [str(i) for i in range(10)]

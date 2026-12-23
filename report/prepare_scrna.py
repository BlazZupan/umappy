"""Preprocess single-cell data sets (h5ad from file.biolab.si/opentsne/h5ad):
library-size normalisation to the median total count, log1p, the 3,000 most
variable genes, PCA to 50 components. Writes bench/data/<name>.npz."""
import os
import anndata as ad
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA

ROOT = os.path.join(os.path.dirname(__file__), "..", "bench", "data")

for name in ["macosko_2015", "shekhar_2016", "tasic_2018", "hochgerner_2018"]:
    a = ad.read_h5ad(os.path.join(ROOT, "raw", name, f"{name}.h5ad"))
    X = sp.csr_matrix(a.X, dtype=np.float32)
    lib = np.asarray(X.sum(axis=1)).ravel()
    X = sp.diags(np.median(lib) / lib) @ X
    X.data = np.log1p(X.data)
    mean = np.asarray(X.mean(axis=0)).ravel()
    var = np.asarray(X.multiply(X).mean(axis=0)).ravel() - mean ** 2
    genes = np.argsort(-var)[:3000]
    Xg = X[:, genes].toarray()
    Z = PCA(50, random_state=0).fit_transform(Xg).astype(np.float32)
    labels = a.obs["labels"].astype(str).to_numpy()
    names, y = np.unique(labels.astype("U"), return_inverse=True)
    np.savez_compressed(os.path.join(ROOT, f"{name}.npz"), X=Z, y=y, label_names=names)
    print(name, Z.shape, len(names), "labels")

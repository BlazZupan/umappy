"""scikit-learn style estimator (``fit`` / ``fit_transform`` / ``transform``)."""
import numpy as np
from sklearn.base import TransformerMixin

from . import umap


class UMAP(umap.UMAP, TransformerMixin):
    def fit(self, X, y=None):
        self.embedding_ = super().fit(X)
        return self

    def fit_transform(self, X, y=None):
        self.fit(X)
        return np.asarray(self.embedding_)

    def transform(self, X, *args, **kwargs):
        return np.asarray(self.embedding_.transform(X, *args, **kwargs))

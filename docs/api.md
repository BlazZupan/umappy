# API

The interface follows openTSNE. This table maps one to the other:

| openTSNE | umappy |
|---|---|
| `TSNE(...).fit(X, affinities=None, initialization=None)` → `TSNEEmbedding` | `UMAP(...).fit(X, affinities=None, initialization=None)` → `UMAPEmbedding` |
| `TSNE.prepare_initial(X)` | `UMAP.prepare_initial(X)` (graph + initial layout, scaled to [0, 10] like umap-learn) |
| `TSNEEmbedding.optimize(n_iter, inplace=..., **params)` | `UMAPEmbedding.optimize(n_epochs, inplace=..., learning_rate, negative_sample_rate, repulsion_strength, n_jobs, callbacks, ...)` |
| `TSNEEmbedding.transform(X)` → `PartialTSNEEmbedding` | `UMAPEmbedding.transform(X, n_epochs=None, initialization="weighted")` → `PartialUMAPEmbedding` (umap-learn's `transform`) |
| `TSNEEmbedding.prepare_partial(X, initialization="median")` | `UMAPEmbedding.prepare_partial(X, initialization="weighted" \| "median" \| "random")` |
| `affinity.PerplexityBasedNN(X, perplexity, method, metric, ...)` (`.P`, `.to_new`) | `affinity.FuzzySimplicialSet(X, n_neighbors, method, metric, ...)` (`.P`, `.to_new`), `affinity.PrecomputedAffinities(P)` |
| `initialization.pca / spectral / random` | `initialization.spectral / pca / random / weighted_mean` |
| `nearest_neighbors.Annoy / Sklearn / ...` (`build()`, `query()`) | `nearest_neighbors.NNDescent / BruteForce / Sklearn / PrecomputedDistanceMatrix / PrecomputedNeighbors` |
| `callbacks=f, callbacks_every_iters=50`, `f(iteration, error, embedding)` | the same; `error` is `None`, and returning `True` stops the optimisation |
| `openTSNE.sklearn.TSNE` | `umappy.sklearn.UMAP` |

`UMAP` parameters: `n_components=2, n_neighbors=15, min_dist=0.1, spread=1.0,
n_epochs=None, learning_rate=1.0, initialization="spectral", metric="euclidean",
metric_params=None, local_connectivity=1.0, set_op_mix_ratio=1.0,
repulsion_strength=1.0, negative_sample_rate=5, a=None, b=None,
neighbors="auto", knn_kwargs=None, n_jobs=-1, callbacks=None,
callbacks_every_iters=50, random_state=None, verbose=False`. These keep
umap-learn's names and defaults wherever both libraries have the parameter
(`init` is called `initialization`, as in openTSNE).

* `neighbors`: `auto` uses exact search below 4096 points (as umap-learn
  does) and NN-descent above. The other options are `exact`, `nndescent`
  (alias `approx`) and `sklearn`, or you can pass a `KNNIndex`.
* Accelerated metrics: `euclidean`, `cosine`, `correlation`, `manhattan`,
  `chebyshev` and `sqeuclidean`. Any other scikit-learn metric, a callable,
  `precomputed` or sparse input uses exact search.
* `n_jobs` defaults to all cores. Unlike openTSNE (default 1), this matches
  umap-learn. A fixed `random_state` gives bit-identical results only with
  `n_jobs=1`, because multithreaded SGD is hogwild-style.

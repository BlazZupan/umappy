# How it works

`umappy/src/umap_core.c` (about 2,000 lines of C) holds all heavy computation.
`umappy/_core.pyx` is a thin Cython wrapper that releases the GIL.

1. **k-NN graph**
   * A random-projection forest initialises NN-descent: every pair within
     a leaf is joined once.
   * Wide data (d ≥ 32) first uses 8-bit codes with one global, clipped
     scale. The squared distance is computed exactly in integers, and
     compilers turn it into `uabd`+`udot` (NEON) or the equivalent SIMD.
     Code is enabled only when a sampled check finds neighbour rankings
     preserved.
   * The early iterations keep heaps 1.5× wider. The heaps are then rescored
     with float32 distances and truncated to k, and NN-descent continues
     until it converges.
   * Updates go into buckets by (chunk, target block), so the graph is
     deterministic and independent of the thread count.
   * `transform` searches by descending the trees and then running a
     best-first search over the forward and reverse neighbour graph, as
     PyNNDescent does.
2. **Fuzzy simplicial set:** the same equations as umap-learn
   (`smooth_knn_dist` in C, fuzzy union as a multithreaded
   merge of sorted rows). Given the same neighbours
   it matches umap-learn to 1e-5 (tested).
3. **Spectral initialisation:** the same eigenvectors as umap-learn (the
   subspace cosine with `umap.spectral.spectral_layout` is > 0.999, tested).
   umap-learn asks ARPACK for the *smallest* eigenvalues of the normalised
   Laplacian. umappy instead deflates the known top eigenvector √deg of
   D⁻¹ᐟ²WD⁻¹ᐟ² and asks for the largest eigenvalues in float32, using a
   multithreaded CSR mat-vec. From 8,000 points on it works coarse to fine: the
   graph is coarsened by aggregation, ARPACK solves the coarsest level, and the
   interpolated vectors are refined by Chebyshev-filtered subspace iteration.
   Disconnected graphs use umap-learn's component meta-layout.
4. **SGD:** umap-learn's 0.5.x optimiser (edge sampling by `epochs_per_sample`,
   negative sampling, gradient clipping at 4, learning rate decaying linearly),
   with these changes for speed:
   * An edge with relative weight r is sampled in the epochs where ⌊epoch·r⌋
     increases, computed in fixed point. There is no per-edge state to load
     and store (umap-learn 0.6's modern pipeline uses the same idea).
   * Up to 16 edges with different head points are computed together, with all
     their negative samples evaluated at the heads' positions after the
     attraction. This vectorises the whole update, `pow` included.
   * Within each block of 32 consecutive head points, edges are interleaved
     so that consecutive edges have different heads.
   * `pow` uses polynomial log2/exp2 (relative error < 1e-4).
   * Threads share each epoch through dynamically scheduled chunks and meet at
     an epoch barrier. Without the barrier, epochs on performance and
     efficiency cores drifted apart and quality dropped. The random streams
     are seeded per (epoch, chunk), not per thread.

Short parallel steps run on a persistent pool of native threads.

## Source layout

```
umappy/
  umap.py               UMAP, UMAPEmbedding, PartialUMAPEmbedding, find_ab_params
  affinity.py           FuzzySimplicialSet, PrecomputedAffinities, smooth_knn_dist
  initialization.py     spectral, pca, random, weighted_mean
  nearest_neighbors.py  NNDescent, BruteForce, Sklearn, Precomputed*
  sklearn.py            scikit-learn estimator
  _core.pyx             Cython bindings
  src/umap_core.[ch]    C: RP forest, NN-descent, search, smooth kNN, SGD, spectral, threads
tests/test_umappy.py    component tests against umap-learn + API tests
bench/                  benchmarks (data downloaded by bench/get_data.py)
report/                 timings, figures and LaTeX source of the report
```

# umappy

[![tests](https://github.com/BlazZupan/umappy/actions/workflows/tests.yml/badge.svg)](https://github.com/BlazZupan/umappy/actions/workflows/tests.yml)

A fast UMAP for Python. It runs the classic UMAP algorithm, follows the
[openTSNE](https://github.com/pavlin-policar/openTSNE) interface, and needs only
numpy, scipy and scikit-learn.

* **Fast.** 70,000 MNIST images in about 1 second on a laptop, 4–11× faster than
  umap-learn's default pipeline on real data.
* **Light.** The heavy computation is in C. There is no numba, so no compilation
  when you first call it.
* **Same embeddings.** Results match those of umap-learn's default pipeline in
  appearance and in quality scores.

We wrote umappy because we needed a UMAP that does not depend on numba, for inclusion
in [Orange Data Mining](https://orangedatamining.com).

<img src="docs/mnist.webp" width="700" alt="Embeddings of MNIST by umappy, umap-learn and openTSNE">

## Install

```bash
pip install git+https://github.com/BlazZupan/umappy
```

This builds a C extension, so you need a C compiler (on macOS, the Xcode
command-line tools; on Windows, the Visual Studio build tools). umappy is tested on
Linux, macOS and Windows. The timings below were measured only on macOS.

## Use

```python
from umappy import UMAP

embedding = UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit(X)  # a numpy array, n x 2
new = embedding.transform(X_new)                                       # place new points
```

`embedding.optimize(n_epochs=100)` continues the optimisation and returns a new
embedding. If you prefer the scikit-learn interface:

```python
from umappy.sklearn import UMAP

Y = UMAP().fit_transform(X)
```

Parameter names and defaults are those of umap-learn, except that `init` is called
`initialization`. See [docs/api.md](docs/api.md) for all parameters and for how the
interface maps to openTSNE.

## How it compares

### What we compare

| method | version | what it is |
|---|---|---|
| **umappy** | 0.1.0 | this package |
| **umap-learn, default** | 0.6.1 | the reference UMAP. Runs the same algorithm as umappy (`compatibility_layout=True`) |
| **umap-learn, modern** | 0.6.1 | its new opt-in pipeline, announced as the future default (`compatibility_layout=False`). Uses a different optimiser and initialisation, so its embeddings differ |
| **openTSNE** | 1.0.4 | t-SNE, a different method, included as a familiar reference |

All methods ran with default parameters and all cores on an Apple M5 (4 performance
and 6 efficiency cores). The data are three image sets, four single-cell
gene-expression sets reduced to 50 principal components, and synthetic clusters.

### Speed

Seconds to compute an embedding, neighbour search included. The fastest is in bold.

| data | points × features | umappy | umap-learn default | umap-learn modern | openTSNE |
|---|---|---:|---:|---:|---:|
| Digits | 1,797 × 64 | **0.07** | 0.29 | 0.17 | 1.9 |
| Tasic 2018 | 21,874 × 50 | **0.23** | 2.57 | 0.28 | 22 |
| Hochgerner 2018 | 24,185 × 50 | **0.26** | 1.88 | 0.31 | 23 |
| Shekhar 2016 | 26,830 × 50 | **0.33** | 2.06 | 0.37 | 20 |
| Macosko 2015 | 44,808 × 50 | 0.57 | 3.60 | **0.54** | 29 |
| MNIST | 70,000 × 784 | **0.97** | 5.05 | 1.08 | 58 |
| Fashion-MNIST | 70,000 × 784 | **1.04** | 6.85 | 1.18 | 57 |
| Synthetic | 250,000 × 50 | 2.11 | 117 | **2.08** | 122 |
| Synthetic | 1,000,000 × 50 | 10.4 | – | **9.1** | – |

Compilation is excluded from umap-learn's times. Values are medians of five runs,
except for single runs of openTSNE, of umap-learn default on 250,000 points, and of
everything on 1,000,000 points (– means not run). A second run of umap-learn default
on the 250,000 points took 72 s.

Compilation matters in short scripts. For a fresh Python process that embeds MNIST
once, imports included:

| | umappy | umap-learn default | umap-learn modern |
|---|---:|---:|---:|
| first run after installation | 1.4 s | 41 s | 54 s |
| later runs | 1.4 s | 6.4 s | 1.9 s |

### Quality

Accuracy of a 10-nearest-neighbour classifier that predicts the class of a point from
its position in the embedding (5-fold cross-validation, one embedding per method):

| data | umappy | umap-learn default | umap-learn modern | openTSNE |
|---|---:|---:|---:|---:|
| Digits | 0.974 | 0.978 | 0.965 | 0.974 |
| Tasic 2018 | 1.000 | 1.000 | 1.000 | 1.000 |
| Hochgerner 2018 | 0.867 | 0.873 | 0.868 | 0.874 |
| Shekhar 2016 | 0.984 | 0.983 | 0.983 | 0.984 |
| Macosko 2015 | 0.965 | 0.966 | 0.964 | 0.966 |
| MNIST | 0.969 | 0.969 | 0.969 | 0.969 |
| Fashion-MNIST | 0.779 | 0.777 | 0.790 | 0.843 |
| Synthetic, 250,000 | 0.992 | 0.991 | 0.991 | 0.992 |

Two scores that do not use class labels, on Fashion-MNIST (mean ± standard deviation
of four runs): the share of each point's 15 nearest neighbours that stay among its 15
nearest in the embedding, and trustworthiness.

| | neighbours kept | trustworthiness |
|---|---:|---:|
| umappy | 0.134 ± 0.002 | 0.973 ± 0.001 |
| umap-learn default | 0.135 ± 0.001 | 0.975 ± 0.001 |
| umap-learn modern | 0.147 ± 0.001 | 0.973 ± 0.001 |

### What this means

* **Against umap-learn default**, umappy gives equivalent embeddings 4–11× faster on
  the real data. On 250,000 points it was 34–55× faster.
* **Against umap-learn modern**, speed is about the same: umappy is up to 2.5×
  faster on the smaller sets, and modern is about 10% faster on a million points.
  Modern keeps more of the original neighbours on MNIST and Fashion-MNIST and fewer
  on Digits. Choose umappy for classic UMAP results, few dependencies and no
  compilation; choose modern for its new layout or for umap-learn's wider features.
* **Against openTSNE**, umappy is 29–94× faster, but the methods answer slightly
  different questions. t-SNE separates the similar classes of Fashion-MNIST better.

These are results from one machine. umap-learn's optional `rinnd` neighbour search
was not installed and could change the modern times. The full report, with all the
embeddings, is in [report/report.pdf](report/report.pdf).

## Why it is fast

* **Neighbour search** compares 8-bit versions of the data first and uses exact
  distances only to finish.
* **Initialisation** solves a small, coarsened graph and refines that solution on
  the full one.
* **Optimisation** computes up to 16 edges at a time with vector instructions.
* **Every heavy step** runs on all cores.

Details are in [docs/design.md](docs/design.md).

## Limitations

* Not implemented: densMAP, supervised UMAP, `inverse_transform`, non-Euclidean
  output spaces, AlignedUMAP and parametric UMAP.
* Fast neighbour search covers dense data with the Euclidean, cosine, correlation,
  Manhattan and Chebyshev metrics. Sparse data and other metrics use exact search,
  which is practical up to roughly 100,000 points.
* Results are exactly reproducible only with both `random_state` and `n_jobs=1`.

## Reproduce the results

```bash
git clone https://github.com/BlazZupan/umappy && cd umappy
pip install -e ".[test,bench]"
pytest tests
python bench/get_data.py      # digits, MNIST, Fashion-MNIST
python bench/compare.py digits mnist fmnist
```

`bench/` also has scripts for scaling, start-up time, repeated runs, `transform` and
neighbour recall. For the full report, download the four single-cell archives from
[file.biolab.si/opentsne/h5ad](https://file.biolab.si/opentsne/h5ad/) and unpack them so
that each file is at `bench/data/raw/<name>/<name>.h5ad`. Then run `report/prepare_scrna.py`,
`report/run.py` and `report/plots.py`. `run.py` skips timings already stored in
`report/results/times.json`; delete that file to measure again.

## References

* L. McInnes, J. Healy, J. Melville. *UMAP: Uniform Manifold Approximation and
  Projection for Dimension Reduction.* [arXiv:1802.03426](https://arxiv.org/abs/1802.03426), 2018.
* P. G. Poličar, M. Stražar, B. Zupan. *openTSNE: A Modular Python Library for t-SNE
  Dimensionality Reduction and Embedding.* Journal of Statistical Software 109(3), 2024.
  [doi:10.18637/jss.v109.i03](https://doi.org/10.18637/jss.v109.i03)

umappy is an independent implementation. Its algorithm and defaults follow
[umap-learn](https://github.com/lmcinnes/umap), and its interface follows openTSNE.

## License

[BSD 3-Clause](LICENSE)

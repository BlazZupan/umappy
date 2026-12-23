# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Thin Cython bindings to the C core (src/umap_core.c). All calls release the GIL."""
import numpy as np
cimport numpy as cnp
from libc.stdint cimport int32_t, int64_t, uint32_t, uint64_t, uint8_t

cnp.import_array()

cdef extern from "src/umap_core.h":
    int UM_SQEUCLIDEAN, UM_MANHATTAN, UM_CHEBYSHEV
    int um_build_forest(const float *X, int64_t n, int d, const uint8_t *codes, int dq,
                        int n_trees, int leaf_size, uint64_t seed, int n_threads,
                        int32_t *perm_out, int32_t **nodes_out, int64_t *tree_offsets) nogil
    void um_free(void *p) nogil
    int um_nndescent(const float *X, int64_t n, int d, int metric, int k,
                     const uint8_t *codes, int dq, float qscale2, double approx_width,
                     const int32_t *perm, const int32_t *nodes,
                     const int64_t *tree_offsets, int n_trees, int max_candidates,
                     int n_iters, double delta, uint64_t seed, int n_threads,
                     int verbose, int32_t *out_idx, float *out_dist) nogil
    int um_query(const float *X, int64_t n, int d, int metric, const float *Q,
                 int64_t nq, const int32_t *perm, const int32_t *nodes,
                 const int64_t *tree_offsets, int n_trees,
                 const int64_t *graph_indptr, const int32_t *graph_indices, int k,
                 float epsilon, uint64_t seed, int n_threads, int32_t *out_idx,
                 float *out_dist) nogil
    void um_smooth_knn_dist(const float *dist, int64_t n, int k, double target,
                            double local_connectivity, int n_iter, int skip_first,
                            double mean_distances, int n_threads, float *sigmas,
                            float *rhos) nogil
    void um_sgd(float *head_emb, const float *tail_emb, int dim, int64_t n_tail,
                const int32_t *head, const int32_t *tail, int64_t n_edges,
                const uint32_t *rate,
                float negative_sample_rate, float a, float b, float gamma,
                double initial_alpha, int n_epochs_total, int epoch_start,
                int epoch_end, int move_other, uint64_t seed, int n_threads) nogil
    void um_quantize(const float *X, int64_t n, int d, float lo, float scale, int n_threads,
                     uint8_t *codes) nogil
    void um_spmv(const int64_t *indptr, const int32_t *indices, const float *data, int64_t n,
                 const float *x, const float *u, float *y, int n_threads) nogil
    int um_fuzzy_union(const int32_t *knn, const float *dist, const float *sigmas, const float *rhos,
                       int64_t n, int k, float mix, int n_threads, int64_t *indptr,
                       int32_t **indices_out, float **data_out) nogil
    int64_t um_edges(const int64_t *indptr, const int32_t *indices, const float *data, int64_t n,
                     float thr, float wmax, int64_t *bptr, int32_t *head, int32_t *tail, uint32_t *rate,
                     int n_threads) nogil
    int UM_BLOCK
    int64_t um_aggregate(const int64_t *indptr, const int32_t *indices, const float *data, int64_t n,
                         int32_t *agg) nogil
    int64_t um_coarsen(const int64_t *indptr, const int32_t *indices, const float *data, int64_t n,
                       const int32_t *agg, int64_t na, int64_t *cptr, int32_t *cidx, float *cval) nogil
    int um_chebyshev(const int64_t *indptr, const int32_t *indices, const float *data, int64_t n,
                     float shift, float scale, int degree, float *x, float *y, int n_threads) nogil

from libc.string cimport memcpy

METRICS = {"sqeuclidean": UM_SQEUCLIDEAN, "manhattan": UM_MANHATTAN, "chebyshev": UM_CHEBYSHEV}


def build_forest(const float[:, ::1] X, int n_trees, int leaf_size, uint64_t seed, int n_threads,
                 codes=None):
    """Returns (perm[n_trees, n] int32, nodes[n_nodes, 4] int32, tree_offsets[n_trees+1] int64)."""
    cdef int64_t n = X.shape[0]
    cdef int d = X.shape[1]
    cdef const uint8_t[:, ::1] cv
    cdef const uint8_t *cp = NULL
    cdef int dq = 0
    if codes is not None:
        cv = codes
        cp = &cv[0, 0]
        dq = cv.shape[1]
    cdef int32_t[:, ::1] perm = np.empty((n_trees, n), dtype=np.int32)
    cdef int64_t[::1] offsets = np.empty(n_trees + 1, dtype=np.int64)
    cdef int32_t *nodes = NULL
    cdef int rc
    with nogil:
        rc = um_build_forest(&X[0, 0], n, d, cp, dq, n_trees, leaf_size, seed, n_threads,
                             &perm[0, 0], &nodes, &offsets[0])
    if rc != 0:
        raise MemoryError("RP-forest construction failed")
    cdef int64_t total = offsets[n_trees]
    out = np.empty((total, 4), dtype=np.int32)
    cdef int32_t[:, ::1] ov = out
    cdef int64_t i
    for i in range(total * 4):
        (&ov[0, 0])[i] = nodes[i]
    um_free(nodes)
    return np.asarray(perm), out, np.asarray(offsets)


def nndescent(const float[:, ::1] X, int metric, int k, const int32_t[:, ::1] perm,
              const int32_t[:, ::1] nodes, const int64_t[::1] offsets, int max_candidates,
              int n_iters, double delta, uint64_t seed, int n_threads, bint verbose=False,
              codes=None, float qscale2=1.0, double approx_width=1.25):
    cdef int64_t n = X.shape[0]
    cdef int d = X.shape[1]
    cdef const uint8_t[:, ::1] cv
    cdef const uint8_t *cp = NULL
    cdef int dq = 0
    if codes is not None:
        cv = codes
        cp = &cv[0, 0]
        dq = cv.shape[1]
    cdef int n_trees = perm.shape[0]
    idx = np.empty((n, k), dtype=np.int32)
    dist = np.empty((n, k), dtype=np.float32)
    cdef int32_t[:, ::1] iv = idx
    cdef float[:, ::1] dv = dist
    cdef int it
    with nogil:
        it = um_nndescent(&X[0, 0], n, d, metric, k, cp, dq, qscale2, approx_width, &perm[0, 0], &nodes[0, 0], &offsets[0],
                          n_trees, max_candidates, n_iters, delta, seed, n_threads,
                          verbose, &iv[0, 0], &dv[0, 0])
    if it < 0:
        raise MemoryError("NN-descent failed")
    return idx, dist, it


def query(const float[:, ::1] X, int metric, const float[:, ::1] Q, const int32_t[:, ::1] perm,
          const int32_t[:, ::1] nodes, const int64_t[::1] offsets, const int64_t[::1] indptr,
          const int32_t[::1] indices, int k, float epsilon, uint64_t seed, int n_threads):
    cdef int64_t n = X.shape[0], nq = Q.shape[0]
    cdef int d = X.shape[1]
    idx = np.empty((nq, k), dtype=np.int32)
    dist = np.empty((nq, k), dtype=np.float32)
    if nq == 0:
        return idx, dist
    cdef int32_t[:, ::1] iv = idx
    cdef float[:, ::1] dv = dist
    cdef int rc
    cdef const int32_t *ind_ptr = &indices[0] if indices.shape[0] > 0 else NULL
    with nogil:
        rc = um_query(&X[0, 0], n, d, metric, &Q[0, 0], nq, &perm[0, 0], &nodes[0, 0],
                      &offsets[0], perm.shape[0], &indptr[0], ind_ptr, k, epsilon, seed,
                      n_threads, &iv[0, 0], &dv[0, 0])
    if rc != 0:
        raise MemoryError("k-NN query failed")
    return idx, dist


def smooth_knn_dist(const float[:, ::1] distances, double k, double local_connectivity=1.0,
                    int n_iter=64, double bandwidth=1.0, bint skip_first=True, int n_threads=1):
    cdef int64_t n = distances.shape[0]
    cdef int kk = distances.shape[1]
    arr = np.asarray(distances)
    finite = arr[np.isfinite(arr)]
    cdef double mean_distances = float(finite.mean()) if finite.size else 0.0
    sigmas = np.empty(n, dtype=np.float32)
    rhos = np.empty(n, dtype=np.float32)
    cdef float[::1] sv = sigmas, rv = rhos
    cdef double target = np.log2(k) * bandwidth
    if n == 0:
        return sigmas, rhos
    with nogil:
        um_smooth_knn_dist(&distances[0, 0], n, kk, target, local_connectivity, n_iter,
                           skip_first, mean_distances, n_threads, &sv[0], &rv[0])
    return sigmas, rhos


def sgd(float[:, ::1] head_embedding, const float[:, ::1] tail_embedding,
        const int32_t[::1] head, const int32_t[::1] tail, const uint32_t[::1] rate,
        float negative_sample_rate,
        float a, float b, float gamma, double initial_alpha, int n_epochs_total,
        int epoch_start, int epoch_end, bint move_other, uint64_t seed, int n_threads):
    cdef int64_t n_edges = head.shape[0]
    if n_edges == 0 or epoch_end <= epoch_start:
        return
    cdef int dim = head_embedding.shape[1]
    cdef int64_t n_tail = tail_embedding.shape[0]
    cdef float *hp = &head_embedding[0, 0]
    cdef const float *tp = &tail_embedding[0, 0]
    with nogil:
        um_sgd(hp, tp, dim, n_tail, &head[0], &tail[0], n_edges, &rate[0],
               negative_sample_rate, a, b, gamma,
               initial_alpha, n_epochs_total, epoch_start, epoch_end, move_other, seed,
               n_threads)


def quantize(const float[:, ::1] X, float lo, float scale, int n_threads):
    codes = np.empty((X.shape[0], X.shape[1]), dtype=np.uint8)
    cdef uint8_t[:, ::1] cv = codes
    if X.shape[0] == 0:
        return codes
    with nogil:
        um_quantize(&X[0, 0], X.shape[0], X.shape[1], lo, scale, n_threads, &cv[0, 0])
    return codes


def spmv(const int64_t[::1] indptr, const int32_t[::1] indices, const float[::1] data,
         const float[::1] x, u, int n_threads):
    """y = A @ x - u * (u @ x) (u may be None)."""
    cdef int64_t n = indptr.shape[0] - 1
    y = np.empty(n, dtype=np.float32)
    cdef float[::1] yv = y
    cdef const float[::1] uv
    cdef const float *up = NULL
    if u is not None:
        uv = u
        up = &uv[0]
    if n == 0:
        return y
    cdef const int32_t *ip = &indices[0] if indices.shape[0] > 0 else NULL
    cdef const float *dp = &data[0] if data.shape[0] > 0 else NULL
    with nogil:
        um_spmv(&indptr[0], ip, dp, n, &x[0], up, &yv[0], n_threads)
    return y


def fuzzy_union(const int32_t[:, ::1] knn, const float[:, ::1] dist, const float[::1] sigmas,
                const float[::1] rhos, float mix, int n_threads):
    """CSR arrays (indptr, indices, data) of the symmetric fuzzy simplicial set."""
    cdef int64_t n = knn.shape[0]
    cdef int k = knn.shape[1], rc
    indptr = np.zeros(n + 1, dtype=np.int64)
    if n == 0 or k == 0:
        return indptr, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    cdef int64_t[::1] pv = indptr
    cdef int32_t *ip = NULL
    cdef float *dp = NULL
    with nogil:
        rc = um_fuzzy_union(&knn[0, 0], &dist[0, 0], &sigmas[0], &rhos[0], n, k, mix, n_threads,
                            &pv[0], &ip, &dp)
    if rc != 0:
        raise MemoryError("fuzzy union failed")
    cdef int64_t nnz = pv[n]
    indices = np.empty(nnz, dtype=np.int32)
    data = np.empty(nnz, dtype=np.float32)
    cdef int32_t[::1] iv = indices
    cdef float[::1] dv = data
    if nnz:
        memcpy(&iv[0], ip, nnz * sizeof(int32_t))
        memcpy(&dv[0], dp, nnz * sizeof(float))
    um_free(ip)
    um_free(dp)
    return indptr, indices, data


def edges(const int64_t[::1] indptr, const int32_t[::1] indices, const float[::1] data,
          float thr, float wmax, int n_threads):
    """Pruned, interleaved edge list: (head, tail, sampling rate as 0.31 fixed point)."""
    cdef int64_t n = indptr.shape[0] - 1, m
    cdef int64_t[::1] bptr = np.zeros((n + 31) // 32 + 1, dtype=np.int64)
    if indices.shape[0] == 0:
        e = np.empty(0, dtype=np.int32)
        return e, e, np.empty(0, dtype=np.uint32)
    with nogil:
        m = um_edges(&indptr[0], &indices[0], &data[0], n, thr, wmax, &bptr[0], NULL, NULL, NULL, n_threads)
    head = np.empty(m, dtype=np.int32)
    tail = np.empty(m, dtype=np.int32)
    rate = np.empty(m, dtype=np.uint32)
    cdef int32_t[::1] hv = head, tv = tail
    cdef uint32_t[::1] ev = rate
    if m:
        with nogil:
            um_edges(&indptr[0], &indices[0], &data[0], n, thr, wmax, &bptr[0], &hv[0], &tv[0], &ev[0], n_threads)
    return head, tail, rate


BLOCK = UM_BLOCK


def coarsen(const int64_t[::1] indptr, const int32_t[::1] indices, const float[::1] data):
    """Aggregate a symmetric graph: (aggregate of each node, indptr, indices, data)."""
    cdef int64_t n = indptr.shape[0] - 1, na, nnz = -1
    agg = np.empty(n, dtype=np.int32)
    cdef int32_t[::1] av = agg
    with nogil:
        na = um_aggregate(&indptr[0], &indices[0], &data[0], n, &av[0])
    if na < 0:
        raise MemoryError("graph coarsening failed")
    cptr = np.empty(na + 1, dtype=np.int64)
    cidx = np.empty(indices.shape[0], dtype=np.int32)
    cval = np.empty(indices.shape[0], dtype=np.float32)
    cdef int64_t[::1] pv = cptr
    cdef int32_t[::1] iv = cidx
    cdef float[::1] dv = cval
    with nogil:
        nnz = um_coarsen(&indptr[0], &indices[0], &data[0], n, &av[0], na, &pv[0], &iv[0], &dv[0])
    if nnz < 0:
        raise MemoryError("graph coarsening failed")
    return agg, cptr, cidx[:nnz].copy(), cval[:nnz].copy()


def chebyshev(const int64_t[::1] indptr, const int32_t[::1] indices, const float[::1] data,
              float[:, ::1] x, float[:, ::1] y, float shift, float scale, int degree, int n_threads):
    """T_degree((A - shift) * scale) @ x for an n x BLOCK matrix.  Overwrites x
    and y and returns the one that holds the result."""
    cdef int rc
    if x.shape[1] != UM_BLOCK or y.shape[1] != UM_BLOCK or x.shape[0] != y.shape[0]:
        raise ValueError("x and y must be n x BLOCK")
    with nogil:
        rc = um_chebyshev(&indptr[0], &indices[0], &data[0], x.shape[0], shift, scale, degree,
                          &x[0, 0], &y[0, 0], n_threads)
    if rc < 0:
        raise MemoryError("Chebyshev filter failed")
    return np.asarray(y if rc else x)

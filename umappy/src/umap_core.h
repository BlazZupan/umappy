/* Core numerical routines for umappy (pure C, no external dependencies).
 *
 * Threading is done with native threads (pthreads / Win32), so no OpenMP is
 * required at build time.  All functions are safe to call with the GIL
 * released.
 */
#ifndef UMAP_CORE_H
#define UMAP_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Internal metrics.  "cosine" and "correlation" are reduced to SQEUCLIDEAN on
 * row-normalized (centered) data by the Python layer. */
enum { UM_SQEUCLIDEAN = 0, UM_MANHATTAN = 1, UM_CHEBYSHEV = 2 };

/* Random-projection forest.
 *   perm_out:      n_trees * n int32 (point permutation of each tree)
 *   nodes_out:     malloc'ed int32 array of 4 * total_nodes entries;
 *                  node = {a, b, left, right} (internal; hyperplane through the
 *                  midpoint of points a and b, normal x_a - x_b) or
 *                  {-1, -1, start, end} (leaf, range into the tree's perm row) or
 *                  {-2, -2, left, right} (degenerate split, query goes left).
 *                  Child indices are relative to the tree's first node.
 *   tree_offsets:  n_trees + 1 node offsets.
 *   codes:         optional uint8 codes (n x dq) of X; if given, splits are
 *                  decided on the codes with exact integer arithmetic.
 *   Returns 0 on success, -1 on allocation failure. Free nodes_out with um_free. */
int um_build_forest(const float *X, int64_t n, int d, const uint8_t *codes, int dq,
                    int n_trees, int leaf_size, uint64_t seed, int n_threads,
                    int32_t *perm_out, int32_t **nodes_out, int64_t *tree_offsets);

void um_free(void *p);

/* Approximate k-NN graph by NN-descent, initialised from the forest leaves.
 * Self is excluded.  Outputs are sorted ascending by (internal) distance.
 * If codes (uint8, n x dq, squared euclidean = qscale2 * sum (a-b)^2) are
 * given, the leaf join and the first iterations use them with heaps
 * approx_width times wider; the heaps are then rescored exactly and NN-descent
 * continues on X until convergence.
 * Returns number of iterations run, or -1 on allocation failure. */
int um_nndescent(const float *X, int64_t n, int d, int metric, int k,
                 const uint8_t *codes, int dq, float qscale2, double approx_width,
                 const int32_t *perm, const int32_t *nodes,
                 const int64_t *tree_offsets, int n_trees, int max_candidates,
                 int n_iters, double delta, uint64_t seed, int n_threads,
                 int verbose, int32_t *out_idx, float *out_dist);

/* Query the index: forest descent + best-first search on a neighbour graph
 * given in CSR form (graph_indptr has n + 1 entries). */
int um_query(const float *X, int64_t n, int d, int metric, const float *Q,
             int64_t nq, const int32_t *perm, const int32_t *nodes,
             const int64_t *tree_offsets, int n_trees,
             const int64_t *graph_indptr, const int32_t *graph_indices, int k,
             float epsilon, uint64_t seed, int n_threads, int32_t *out_idx,
             float *out_dist);

/* UMAP's smooth_knn_dist (sigma/rho calibration).  dist: n x k sorted rows.
 * skip_first: 1 if column 0 holds the point itself (fit), 0 for transform. */
void um_smooth_knn_dist(const float *dist, int64_t n, int k, double target,
                        double local_connectivity, int n_iter, int skip_first,
                        double mean_distances, int n_threads, float *sigmas,
                        float *rhos);

/* SGD with negative sampling (umap-learn 0.5 "compatibility" optimizer).
 * Runs epochs [epoch_start, epoch_end) of a schedule of length n_epochs_total.
 * An edge is sampled every 2^31 / rate epochs; there is no state besides the
 * embedding, so a schedule can be split between calls.
 * head_emb is updated in place.  tail_emb may alias head_emb (fit), in
 * which case move_other should be 1. */
void um_sgd(float *head_emb, const float *tail_emb, int dim, int64_t n_tail,
            const int32_t *head, const int32_t *tail, int64_t n_edges,
            const uint32_t *rate,
            float negative_sample_rate, float a, float b, float gamma,
            double initial_alpha, int n_epochs_total, int epoch_start,
            int epoch_end, int move_other, uint64_t seed, int n_threads);

/* codes = clip(round((X - lo) / scale), 0, 255) */
void um_quantize(const float *X, int64_t n, int d, float lo, float scale, int n_threads,
                 uint8_t *codes);

/* y = A x - u (u . x) for CSR A (float32); u may be NULL. */
void um_spmv(const int64_t *indptr, const int32_t *indices, const float *data, int64_t n,
             const float *x, const float *u, float *y, int n_threads);

/* Fuzzy union mix * (A + A' - A.A') + (1 - mix) * A.A' of the directed
 * membership graph A of the k-NN lists (self and negative indices are skipped).
 * indptr has n + 1 entries; indices and data are malloc'ed (free with um_free).
 * Returns 0, or -1 on allocation failure. */
int um_fuzzy_union(const int32_t *knn, const float *dist, const float *sigmas, const float *rhos,
                   int64_t n, int k, float mix, int n_threads, int64_t *indptr,
                   int32_t **indices_out, float **data_out);

/* Edges with weight >= thr of a CSR graph and their sampling rates w / wmax
 * (fixed point, 2^31 = 1), interleaved within blocks of 32 consecutive heads.  Call first
 * with head == NULL (fills bptr, (n + 31) / 32 + 1 entries), then with outputs
 * of the returned size. */
int64_t um_edges(const int64_t *indptr, const int32_t *indices, const float *data, int64_t n,
                 float thr, float wmax, int64_t *bptr, int32_t *head, int32_t *tail, uint32_t *rate,
                 int n_threads);

/* Multilevel spectral initialisation (see umap_core.c). */
int64_t um_aggregate(const int64_t *indptr, const int32_t *indices, const float *data, int64_t n,
                     int32_t *agg);
int64_t um_coarsen(const int64_t *indptr, const int32_t *indices, const float *data, int64_t n,
                   const int32_t *agg, int64_t na, int64_t *cptr, int32_t *cidx, float *cval);

/* Block Chebyshev filter T_degree((A - shift) * scale) applied to the n x
 * UM_BLOCK matrix x; y is work space.  Returns 0 if the result is in x, 1 if it
 * is in y (both are overwritten), -1 on allocation failure. */
#define UM_BLOCK 8
int um_chebyshev(const int64_t *indptr, const int32_t *indices, const float *data, int64_t n,
                 float shift, float scale, int degree, float *x, float *y, int n_threads);

#ifdef __cplusplus
}
#endif

#endif

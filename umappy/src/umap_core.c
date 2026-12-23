/* Core numerical routines for umappy.  See umap_core.h. */
#include "umap_core.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#endif

#if defined(_MSC_VER)
#define FORCE_INLINE static __forceinline
#define RESTRICT __restrict
#else
#define FORCE_INLINE static inline __attribute__((always_inline))
#define RESTRICT __restrict__
#endif

/* ------------------------------------------------------------------------- */
/* Threads                                                                   */
/* ------------------------------------------------------------------------- */

typedef void (*worker_fn)(void *ctx, int tid, int nthreads);

#ifdef _WIN32
typedef struct {
    worker_fn fn;
    void *ctx;
    int tid, nthreads;
} thread_arg;

static DWORD WINAPI thread_main(LPVOID p) {
    thread_arg *a = (thread_arg *)p;
    a->fn(a->ctx, a->tid, a->nthreads);
    return 0;
}
#define ATOMIC_FETCH_ADD(p, v) InterlockedExchangeAdd64((volatile LONG64 *)(p), (v))
#else
#define ATOMIC_FETCH_ADD(p, v) __atomic_fetch_add((p), (v), __ATOMIC_RELAXED)
#endif

#ifdef _WIN32
#define ATOMIC_LOAD(p) InterlockedOr64((volatile LONG64 *)(p), 0)
#define ATOMIC_STORE(p, v) InterlockedExchange64((volatile LONG64 *)(p), (v))
#define CPU_YIELD() SwitchToThread()
#else
#include <sched.h>
#define ATOMIC_LOAD(p) __atomic_load_n((p), __ATOMIC_ACQUIRE)
#define ATOMIC_STORE(p, v) __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#define CPU_YIELD() sched_yield()
#endif

/* Centralised spin-then-yield barrier. */
typedef struct {
    int64_t count;
    int64_t gen;
    int n;
} barrier_t;

static void barrier_wait(barrier_t *b) {
    int64_t g = ATOMIC_LOAD(&b->gen);
    if (ATOMIC_FETCH_ADD(&b->count, 1) == b->n - 1) {
        ATOMIC_STORE(&b->count, 0);
        ATOMIC_FETCH_ADD(&b->gen, 1);
        return;
    }
    for (long spins = 0; ATOMIC_LOAD(&b->gen) == g; spins++)
        if (spins > 2000) CPU_YIELD();
}

#ifdef _WIN32
static int threads_available(int want) { return want; }

static void run_threads(worker_fn fn, void *ctx, int nthreads) {
    if (nthreads <= 1) {
        fn(ctx, 0, 1);
        return;
    }
    thread_arg *args = (thread_arg *)malloc(sizeof(thread_arg) * nthreads);
    char *ok = (char *)calloc(nthreads, 1);
    HANDLE *th = (HANDLE *)malloc(sizeof(HANDLE) * nthreads);
    if (!args || !ok || !th) { /* fall back to serial execution */
        free(args); free(ok); free(th);
        for (int t = 0; t < nthreads; t++) fn(ctx, t, nthreads);
        return;
    }
    for (int t = 1; t < nthreads; t++) {
        args[t].fn = fn; args[t].ctx = ctx; args[t].tid = t; args[t].nthreads = nthreads;
        th[t] = CreateThread(NULL, 0, thread_main, &args[t], 0, NULL);
        ok[t] = th[t] != NULL;
    }
    fn(ctx, 0, nthreads);
    for (int t = 1; t < nthreads; t++) {
        if (ok[t]) {
            WaitForSingleObject(th[t], INFINITE);
            CloseHandle(th[t]);
        } else {
            fn(ctx, t, nthreads); /* thread creation failed: do its share */
        }
    }
    free(args); free(ok); free(th);
}
#else
/* Persistent worker pool.  A fit has hundreds of short parallel regions
 * (sparse products of the eigensolver, NN-descent phases); parked workers are
 * much cheaper than creating threads for each.  Workers spin briefly for the
 * next region, then sleep.  Concurrent callers take turns.  After fork() the
 * child starts with an empty pool. */
#define POOL_MAX 256
#define POOL_SPINS 3000

#if defined(__aarch64__)
#define CPU_RELAX() __asm__ __volatile__("isb")
#elif defined(__x86_64__) || defined(__i386__)
#define CPU_RELAX() __asm__ __volatile__("pause")
#else
#define CPU_RELAX() ((void)0)
#endif

typedef struct { int64_t go; char pad[120]; } pool_slot;

static struct {
    pthread_mutex_t run_lock; /* held by the caller for a whole region */
    pthread_mutex_t mu;       /* protects sleeping */
    pthread_cond_t cv;
    int n_workers, hooked;
    int64_t sleepers, pending;
    worker_fn fn;
    void *ctx;
    int nthreads;
    pool_slot slots[POOL_MAX];
} pool = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER,
          0, 0, 0, 0, NULL, NULL, 0, {{0, {0}}}};

static void pool_after_fork(void) {
    pthread_mutex_init(&pool.run_lock, NULL);
    pthread_mutex_init(&pool.mu, NULL);
    pthread_cond_init(&pool.cv, NULL);
    pool.n_workers = 0; pool.sleepers = 0; pool.pending = 0;
    for (int t = 0; t < POOL_MAX; t++) pool.slots[t].go = 0;
}

static void *pool_main(void *p) {
    const int tid = (int)(intptr_t)p;
    int64_t *go = &pool.slots[tid].go, seen = 0;
    for (;;) {
        for (int s = 0; s < POOL_SPINS && ATOMIC_LOAD(go) == seen; s++) CPU_RELAX();
        if (ATOMIC_LOAD(go) == seen) {
            pthread_mutex_lock(&pool.mu);
            __atomic_fetch_add(&pool.sleepers, 1, __ATOMIC_SEQ_CST);
            while (__atomic_load_n(go, __ATOMIC_SEQ_CST) == seen) pthread_cond_wait(&pool.cv, &pool.mu);
            __atomic_fetch_sub(&pool.sleepers, 1, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&pool.mu);
        }
        seen++; /* one region at a time: go cannot advance twice */
        pool.fn(pool.ctx, tid, pool.nthreads);
        __atomic_fetch_sub(&pool.pending, 1, __ATOMIC_RELEASE);
    }
    return NULL;
}

/* Grow the pool; returns how many threads (caller included) a region can use.
 * Call with run_lock held. */
static int pool_grow(int want) {
    if (want > POOL_MAX) want = POOL_MAX;
    if (want > 1 && !pool.hooked) pool.hooked = pthread_atfork(NULL, NULL, pool_after_fork) == 0;
    while (pool.n_workers + 1 < want) {
        pthread_t th;
        const int tid = pool.n_workers + 1;
        if (pthread_create(&th, NULL, pool_main, (void *)(intptr_t)tid)) break;
        pthread_detach(th);
        pool.n_workers++;
    }
    return pool.n_workers + 1 < want ? pool.n_workers + 1 : want;
}

/* Number of threads that a following run_threads(.., want) really gets; needed
 * by regions that split work statically or meet at a barrier. */
static int threads_available(int want) {
    if (want <= 1) return 1;
    pthread_mutex_lock(&pool.run_lock);
    const int got = pool_grow(want);
    pthread_mutex_unlock(&pool.run_lock);
    return got;
}

static void run_threads(worker_fn fn, void *ctx, int nthreads) {
    if (nthreads <= 1) {
        fn(ctx, 0, 1);
        return;
    }
    pthread_mutex_lock(&pool.run_lock);
    nthreads = pool_grow(nthreads);
    pool.fn = fn; pool.ctx = ctx; pool.nthreads = nthreads;
    ATOMIC_STORE(&pool.pending, nthreads - 1);
    for (int t = 1; t < nthreads; t++) __atomic_fetch_add(&pool.slots[t].go, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&pool.sleepers, __ATOMIC_SEQ_CST) > 0) {
        pthread_mutex_lock(&pool.mu);
        pthread_cond_broadcast(&pool.cv);
        pthread_mutex_unlock(&pool.mu);
    }
    fn(ctx, 0, nthreads);
    for (long spins = 0; ATOMIC_LOAD(&pool.pending) > 0; spins++) {
        if (spins > POOL_SPINS) CPU_YIELD();
        else CPU_RELAX();
    }
    pthread_mutex_unlock(&pool.run_lock);
}
#endif

void um_free(void *p) { free(p); }

/* ------------------------------------------------------------------------- */
/* Random numbers                                                            */
/* ------------------------------------------------------------------------- */

static inline uint64_t mix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

typedef struct { uint64_t s; } rng_t;

static inline void rng_seed(rng_t *r, uint64_t seed) {
    r->s = mix64(seed);
    if (r->s == 0) r->s = 0x853C49E6748FEA9BULL;
}
static inline uint32_t rng_u32(rng_t *r) { /* xorshift64* */
    uint64_t x = r->s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    r->s = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}
static inline uint32_t rng_bounded(rng_t *r, uint32_t n) {
    return (uint32_t)(((uint64_t)rng_u32(r) * (uint64_t)n) >> 32);
}

/* ------------------------------------------------------------------------- */
/* Distances (manually unrolled so compilers vectorise without -ffast-math)  */
/* ------------------------------------------------------------------------- */

FORCE_INLINE float d_sqeuclidean(const float *RESTRICT a, const float *RESTRICT b, int d) {
    float s[16] = {0};
    int i = 0;
    for (; i + 16 <= d; i += 16) {
        for (int u = 0; u < 16; u++) {
            float t = a[i + u] - b[i + u];
            s[u] += t * t;
        }
    }
    float r = 0.f;
    for (; i < d; i++) { float t = a[i] - b[i]; r += t * t; }
    for (int u = 0; u < 8; u++) s[u] += s[u + 8];
    for (int u = 0; u < 4; u++) s[u] += s[u + 4];
    return r + (s[0] + s[2]) + (s[1] + s[3]);
}

FORCE_INLINE float d_manhattan(const float *RESTRICT a, const float *RESTRICT b, int d) {
    float s[16] = {0};
    int i = 0;
    for (; i + 16 <= d; i += 16)
        for (int u = 0; u < 16; u++) s[u] += fabsf(a[i + u] - b[i + u]);
    float r = 0.f;
    for (; i < d; i++) r += fabsf(a[i] - b[i]);
    for (int u = 0; u < 8; u++) s[u] += s[u + 8];
    for (int u = 0; u < 4; u++) s[u] += s[u + 4];
    return r + (s[0] + s[2]) + (s[1] + s[3]);
}

FORCE_INLINE float d_chebyshev(const float *RESTRICT a, const float *RESTRICT b, int d) {
    float r = 0.f;
    for (int i = 0; i < d; i++) { float t = fabsf(a[i] - b[i]); r = t > r ? t : r; }
    return r;
}

FORCE_INLINE float dist(int metric, const float *a, const float *b, int d) {
    if (metric == UM_SQEUCLIDEAN) return d_sqeuclidean(a, b, d);
    if (metric == UM_MANHATTAN) return d_manhattan(a, b, d);
    return d_chebyshev(a, b, d);
}

FORCE_INLINE float dot(const float *RESTRICT a, const float *RESTRICT b, int d) {
    float s[16] = {0};
    int i = 0;
    for (; i + 16 <= d; i += 16)
        for (int u = 0; u < 16; u++) s[u] += a[i + u] * b[i + u];
    float r = 0.f;
    for (; i < d; i++) r += a[i] * b[i];
    for (int u = 0; u < 8; u++) s[u] += s[u + 8];
    for (int u = 0; u < 4; u++) s[u] += s[u + 4];
    return r + (s[0] + s[2]) + (s[1] + s[3]);
}

/* ------------------------------------------------------------------------- */
/* Bounded max-heaps (one row per point)                                     */
/* ------------------------------------------------------------------------- */

/* Push j with distance dd into the max-heap row; reject duplicates.
 * Returns 1 if inserted. */
FORCE_INLINE int heap_push(int32_t *idx, float *dst, uint8_t *flg, int k,
                           int32_t j, float dd, uint8_t f) {
    if (!(dd < dst[0])) return 0;
    for (int m = 0; m < k; m++)
        if (idx[m] == j) return 0;
    int i = 0;
    for (;;) {
        int l = 2 * i + 1, r = l + 1, c;
        if (l >= k) break;
        c = (r < k && dst[r] > dst[l]) ? r : l;
        if (dst[c] > dd) {
            idx[i] = idx[c]; dst[i] = dst[c];
            if (flg) flg[i] = flg[c];
            i = c;
        } else break;
    }
    idx[i] = j; dst[i] = dd;
    if (flg) flg[i] = f;
    return 1;
}

/* Same, without duplicate check (caller guarantees uniqueness). */
FORCE_INLINE void heap_push_nodup(int32_t *idx, float *dst, int k, int32_t j, float dd) {
    int i = 0;
    for (;;) {
        int l = 2 * i + 1, r = l + 1, c;
        if (l >= k) break;
        c = (r < k && dst[r] > dst[l]) ? r : l;
        if (dst[c] > dd) { idx[i] = idx[c]; dst[i] = dst[c]; i = c; } else break;
    }
    idx[i] = j; dst[i] = dd;
}

static void heap_sort_row(int32_t *idx, float *dst, int k) {
    for (int end = k - 1; end > 0; end--) {
        int32_t ti = idx[0]; float td = dst[0];
        idx[0] = idx[end]; dst[0] = dst[end];
        idx[end] = ti; dst[end] = td;
        /* sift down root within [0, end) */
        int i = 0;
        int32_t vi = idx[0]; float vd = dst[0];
        for (;;) {
            int l = 2 * i + 1, r = l + 1, c;
            if (l >= end) break;
            c = (r < end && dst[r] > dst[l]) ? r : l;
            if (dst[c] > vd) { idx[i] = idx[c]; dst[i] = dst[c]; i = c; } else break;
        }
        idx[i] = vi; dst[i] = vd;
    }
}

/* ------------------------------------------------------------------------- */
/* 8-bit quantized squared euclidean (uniform global scale)                  */
/* ------------------------------------------------------------------------- */

/* clang/gcc turn this into uabd + udot on ARMv8.2+ and psadbw/pmaddwd on x86 */
FORCE_INLINE uint32_t d_q8(const uint8_t *RESTRICT a, const uint8_t *RESTRICT b, int d) {
    uint32_t s = 0;
    for (int i = 0; i < d; i++) {
        uint8_t x = a[i] > b[i] ? (uint8_t)(a[i] - b[i]) : (uint8_t)(b[i] - a[i]);
        s += (uint32_t)x * x;
    }
    return s;
}

FORCE_INLINE int32_t dot_q8_i16(const uint8_t *RESTRICT x, const int16_t *RESTRICT w, int d) {
    int32_t s = 0;
    for (int i = 0; i < d; i++) s += (int32_t)x[i] * (int32_t)w[i];
    return s;
}

/* ------------------------------------------------------------------------- */
/* Random projection forest                                                  */
/* ------------------------------------------------------------------------- */

typedef struct {
    int32_t *nodes; /* 4 ints per node */
    int64_t n_nodes, cap;
    int failed;
} nodebuf;

static int64_t node_alloc(nodebuf *nb) {
    if (nb->n_nodes == nb->cap) {
        int64_t ncap = nb->cap ? nb->cap * 2 : 1024;
        int32_t *p = (int32_t *)realloc(nb->nodes, sizeof(int32_t) * 4 * ncap);
        if (!p) { nb->failed = 1; return -1; }
        nb->nodes = p; nb->cap = ncap;
    }
    return nb->n_nodes++;
}

typedef struct {
    const float *X;
    const float *sqn;
    const uint8_t *codes; /* if non-NULL, split on the codes (exact integer arithmetic) */
    const int64_t *csqn;
    int dq;
    int64_t n;
    int d, leaf_size;
    float *normal;
    int16_t *normal16;
    uint8_t *side;
    rng_t rng;
    nodebuf nb;
} tree_builder;

static void build_node(tree_builder *tb, int32_t *perm, int64_t node, int64_t lo,
                       int64_t hi, int depth) {
    int64_t cnt = hi - lo;
    int32_t *nd;
    if (tb->nb.failed) return;
    if (cnt <= tb->leaf_size) {
        nd = tb->nb.nodes + 4 * node;
        nd[0] = -1; nd[1] = -1; nd[2] = (int32_t)lo; nd[3] = (int32_t)hi;
        return;
    }
    const int d = tb->d;
    int64_t nl = 0;
    int32_t a = -2, b = -2;
    if (depth < 128) {
        int64_t ia = rng_bounded(&tb->rng, (uint32_t)cnt);
        int64_t ib = rng_bounded(&tb->rng, (uint32_t)(cnt - 1));
        if (ib >= ia) ib++;
        a = perm[lo + ia]; b = perm[lo + ib];
        if (tb->codes) {
            const int dq = tb->dq;
            const uint8_t *ca = tb->codes + (int64_t)a * dq, *cb = tb->codes + (int64_t)b * dq;
            int nz = 0;
            for (int j = 0; j < dq; j++) { tb->normal16[j] = (int16_t)ca[j] - (int16_t)cb[j]; nz |= tb->normal16[j]; }
            if (nz) {
                int64_t off = tb->csqn[a] - tb->csqn[b];
                for (int64_t p = lo; p < hi; p++) {
                    int64_t s = 2 * (int64_t)dot_q8_i16(tb->codes + (int64_t)perm[p] * dq, tb->normal16, dq) - off;
                    uint8_t sd = s > 0 ? 1 : (s < 0 ? 0 : (uint8_t)(rng_u32(&tb->rng) & 1));
                    tb->side[p] = sd;
                    nl += !sd;
                }
            }
        } else {
            const float *xa = tb->X + (int64_t)a * d, *xb = tb->X + (int64_t)b * d;
            float nrm = 0.f;
            for (int j = 0; j < d; j++) { tb->normal[j] = xa[j] - xb[j]; nrm += fabsf(tb->normal[j]); }
            if (nrm > 0.f) {
                float offset = -0.5f * (tb->sqn[a] - tb->sqn[b]);
                for (int64_t p = lo; p < hi; p++) {
                    float s = dot(tb->X + (int64_t)perm[p] * d, tb->normal, d) + offset;
                    uint8_t sd = s > 0.f ? 1 : (s < 0.f ? 0 : (uint8_t)(rng_u32(&tb->rng) & 1));
                    tb->side[p] = sd;
                    nl += !sd;
                }
            }
        }
    }
    if (nl == 0 || nl == cnt) { /* degenerate: split in half */
        a = -2; b = -2;
        nl = cnt / 2;
        for (int64_t p = lo; p < hi; p++) tb->side[p] = (p - lo) >= nl;
    }
    int64_t i = lo, j = hi - 1;
    while (i < j) {
        while (i < j && tb->side[i] == 0) i++;
        while (i < j && tb->side[j] == 1) j--;
        if (i < j) {
            int32_t t = perm[i]; perm[i] = perm[j]; perm[j] = t;
            uint8_t s = tb->side[i]; tb->side[i] = tb->side[j]; tb->side[j] = s;
        }
    }
    int64_t left = node_alloc(&tb->nb);
    int64_t right = node_alloc(&tb->nb);
    if (tb->nb.failed) return;
    nd = tb->nb.nodes + 4 * node;
    nd[0] = a; nd[1] = b; nd[2] = (int32_t)left; nd[3] = (int32_t)right;
    build_node(tb, perm, left, lo, lo + nl, depth + 1);
    build_node(tb, perm, right, lo + nl, hi, depth + 1);
}

typedef struct {
    const float *X;
    const float *sqn;
    const uint8_t *codes;
    const int64_t *csqn;
    int dq;
    int64_t n;
    int d, n_trees, leaf_size;
    uint64_t seed;
    int32_t *perm_out;
    nodebuf *bufs;
    int64_t next;
    int failed;
} forest_ctx;

static void forest_worker(void *vctx, int tid, int nthreads) {
    forest_ctx *c = (forest_ctx *)vctx;
    (void)tid; (void)nthreads;
    float *normal = (float *)malloc(sizeof(float) * c->d);
    int16_t *normal16 = (int16_t *)malloc(sizeof(int16_t) * (c->dq > 0 ? c->dq : 1));
    uint8_t *side = (uint8_t *)malloc(c->n);
    if (!normal || !side || !normal16) { c->failed = 1; free(normal); free(side); free(normal16); return; }
    for (;;) {
        int64_t t = ATOMIC_FETCH_ADD(&c->next, 1);
        if (t >= c->n_trees) break;
        tree_builder tb;
        memset(&tb, 0, sizeof(tb));
        tb.X = c->X; tb.sqn = c->sqn; tb.codes = c->codes; tb.csqn = c->csqn; tb.dq = c->dq;
        tb.n = c->n; tb.d = c->d; tb.leaf_size = c->leaf_size;
        tb.normal = normal; tb.normal16 = normal16; tb.side = side;
        rng_seed(&tb.rng, c->seed * 7919ULL + (uint64_t)t * 0x632BE59BD9B4E019ULL + 1);
        int32_t *perm = c->perm_out + t * c->n;
        for (int64_t i = 0; i < c->n; i++) perm[i] = (int32_t)i;
        node_alloc(&tb.nb);
        if (!tb.nb.failed) build_node(&tb, perm, 0, 0, c->n, 0);
        if (tb.nb.failed) c->failed = 1;
        c->bufs[t] = tb.nb;
    }
    free(normal); free(side); free(normal16);
}

static float *row_sq_norms(const float *X, int64_t n, int d) {
    float *sqn = (float *)malloc(sizeof(float) * (n > 0 ? n : 1));
    if (!sqn) return NULL;
    for (int64_t i = 0; i < n; i++) sqn[i] = dot(X + i * d, X + i * d, d);
    return sqn;
}

int um_build_forest(const float *X, int64_t n, int d, const uint8_t *codes, int dq,
                    int n_trees, int leaf_size, uint64_t seed, int n_threads,
                    int32_t *perm_out, int32_t **nodes_out, int64_t *tree_offsets) {
    forest_ctx c;
    memset(&c, 0, sizeof(c));
    c.X = X; c.n = n; c.d = d; c.n_trees = n_trees; c.codes = codes; c.dq = dq;
    c.leaf_size = leaf_size < 2 ? 2 : leaf_size; c.seed = seed; c.perm_out = perm_out;
    c.bufs = (nodebuf *)calloc(n_trees, sizeof(nodebuf));
    if (codes) {
        int64_t *csqn = (int64_t *)malloc(sizeof(int64_t) * (n > 0 ? n : 1));
        if (csqn)
            for (int64_t i = 0; i < n; i++) {
                const uint8_t *ci = codes + i * dq;
                int64_t s = 0;
                for (int j = 0; j < dq; j++) s += (int64_t)ci[j] * ci[j];
                csqn[i] = s;
            }
        c.csqn = csqn;
        if (!csqn) { free(c.bufs); return -1; }
    } else {
        c.sqn = row_sq_norms(X, n, d);
        if (!c.sqn) { free(c.bufs); return -1; }
    }
    if (!c.bufs) { free((void *)c.sqn); free((void *)c.csqn); return -1; }
    run_threads(forest_worker, &c, n_threads < n_trees ? n_threads : n_trees);
    int64_t total = 0;
    tree_offsets[0] = 0;
    for (int t = 0; t < n_trees; t++) { total += c.bufs[t].n_nodes; tree_offsets[t + 1] = total; }
    int32_t *all = c.failed ? NULL : (int32_t *)malloc(sizeof(int32_t) * 4 * (total ? total : 1));
    if (all)
        for (int t = 0; t < n_trees; t++)
            memcpy(all + 4 * tree_offsets[t], c.bufs[t].nodes, sizeof(int32_t) * 4 * c.bufs[t].n_nodes);
    for (int t = 0; t < n_trees; t++) free(c.bufs[t].nodes);
    free(c.bufs); free((void *)c.sqn); free((void *)c.csqn);
    *nodes_out = all;
    return all ? 0 : -1;
}

/* ------------------------------------------------------------------------- */
/* NN-descent                                                                */
/* ------------------------------------------------------------------------- */

typedef struct { int32_t p, q; float d; } update_t;
typedef struct { update_t *data; int64_t n, cap; } ubuf;

static inline int ubuf_push(ubuf *b, int32_t p, int32_t q, float d) {
    if (b->n == b->cap) {
        int64_t ncap = b->cap ? b->cap * 2 : 256;
        update_t *nd = (update_t *)realloc(b->data, sizeof(update_t) * ncap);
        if (!nd) return -1;
        b->data = nd; b->cap = ncap;
    }
    update_t *u = b->data + b->n++;
    u->p = p; u->q = q; u->d = d;
    return 0;
}

typedef struct {
    const float *X;
    int64_t n;
    int d, metric;
    int k; /* current heap width */
    int M;
    /* quantized codes */
    const uint8_t *codes;
    int dq;
    float qscale2;
    int approx;
    /* forest */
    const int32_t *perm, *nodes;
    const int64_t *tree_offsets;
    int n_trees;
    int32_t *leaves; /* (start, end) pairs of the current tree's leaves */
    int64_t n_leaves, tree;
    /* heaps */
    int32_t *idx;
    float *dst;
    uint8_t *flg;
    /* reverse graph */
    int64_t *rev_ptr;
    int32_t *rev_idx;
    uint8_t *rev_flg;
    int32_t *rev_cnt; /* [part][target]: counts, then offsets within the row */
    /* candidates */
    int32_t *new_c, *old_c;
    int32_t *n_new, *n_old;
    float *thr;
    /* update buckets: [chunk][block] */
    int64_t chunk, n_chunks, n_blocks, max_chunks;
    ubuf *buckets;
    int64_t *block_counts;
    uint64_t seed, iter_seed;
    int64_t next;
    int failed;
    /* rescoring */
    int k_final;
    int32_t *idx2;
    float *dst2;
    uint8_t *flg2;
} nnd_ctx;

#define REV_PARTS 8

#define CHUNK_BEGIN(c, n_items, chunk_size)                                        \
    for (;;) {                                                                     \
        int64_t _c = ATOMIC_FETCH_ADD(&(c)->next, 1);                              \
        int64_t _lo = _c * (chunk_size);                                           \
        if (_lo >= (n_items)) break;                                               \
        int64_t _hi = _lo + (chunk_size) < (n_items) ? _lo + (chunk_size) : (n_items); \
        for (int64_t i = _lo; i < _hi; i++) {
#define CHUNK_END }}

FORCE_INLINE float nnd_dist(const nnd_ctx *c, int64_t p, int64_t q) {
    if (c->approx)
        return (float)d_q8(c->codes + p * c->dq, c->codes + q * c->dq, c->dq) * c->qscale2;
    return dist(c->metric, c->X + p * c->d, c->X + q * c->d, c->d);
}

FORCE_INLINE int64_t block_of(const nnd_ctx *c, int32_t p) {
    return (int64_t)p * c->n_blocks / c->n;
}

/* emit (p <- q, d) and (q <- p, d) if they can improve the heaps */
#define EMIT(bk, p, q, dd)                                                         \
    do {                                                                           \
        if ((dd) < c->thr[p] && ubuf_push((bk) + block_of(c, p), (p), (q), (dd))) c->failed = 1; \
        if ((dd) < c->thr[q] && ubuf_push((bk) + block_of(c, q), (q), (p), (dd))) c->failed = 1; \
    } while (0)

/* all pairs within each leaf of the current tree, each pair computed once */
static void nnd_leaf_worker(void *vctx, int tid, int nthreads) {
    nnd_ctx *c = (nnd_ctx *)vctx;
    (void)tid; (void)nthreads;
    const int32_t *pr = c->perm + c->tree * c->n;
    for (;;) {
        int64_t ch = ATOMIC_FETCH_ADD(&c->next, 1);
        if (ch >= c->n_chunks) break;
        int64_t lo = ch * c->chunk, hi = lo + c->chunk < c->n_leaves ? lo + c->chunk : c->n_leaves;
        ubuf *bk = c->buckets + ch * c->n_blocks;
        for (int64_t l = lo; l < hi; l++) {
            int32_t s = c->leaves[2 * l], e = c->leaves[2 * l + 1];
            for (int32_t u = s; u < e; u++) {
                int32_t p = pr[u];
                for (int32_t v = u + 1; v < e; v++) {
                    int32_t q = pr[v];
                    float dd = nnd_dist(c, p, q);
                    EMIT(bk, p, q, dd);
                }
            }
        }
    }
}

static void nnd_random_fill_worker(void *vctx, int tid, int nthreads) {
    nnd_ctx *c = (nnd_ctx *)vctx;
    (void)nthreads;
    const int k = c->k;
    (void)tid;
    CHUNK_BEGIN(c, c->n, 1024)
        int32_t *hi_ = c->idx + i * k;
        if (hi_[0] >= 0) continue;
        rng_t rng; /* seeded per point: independent of the thread count */
        rng_seed(&rng, c->seed ^ mix64(0xA5A5A5A5ULL + (uint64_t)i));
        float *hd = c->dst + i * k;
        uint8_t *hf = c->flg + i * k;
        for (int tries = 0; hi_[0] < 0 && tries < 4 * k + 64; tries++) {
            int32_t j = (int32_t)rng_bounded(&rng, (uint32_t)c->n);
            if (j == i) continue;
            heap_push(hi_, hd, hf, k, j, nnd_dist(c, i, j), 1);
        }
    CHUNK_END
}

/* candidate selection with random priorities: keep the M lowest priorities */
FORCE_INLINE void cand_push(int32_t *ci, uint64_t *cp, int32_t *cnt, int M, int32_t j, uint64_t pr) {
    int m = *cnt;
    for (int u = 0; u < m; u++)
        if (ci[u] == j) return;
    if (m < M) {
        ci[m] = j; cp[m] = pr; *cnt = m + 1;
        return;
    }
    int worst = 0;
    for (int u = 1; u < M; u++)
        if (cp[u] > cp[worst]) worst = u;
    if (pr < cp[worst]) { ci[worst] = j; cp[worst] = pr; }
}

FORCE_INLINE uint64_t pair_priority(uint64_t s, int64_t i, int64_t j) {
    uint64_t a = (uint64_t)(i < j ? i : j), b = (uint64_t)(i < j ? j : i);
    return mix64(s ^ (a * 0x9E3779B97F4A7C15ULL) ^ mix64(b));
}

static void nnd_cand_worker(void *vctx, int tid, int nthreads) {
    nnd_ctx *c = (nnd_ctx *)vctx;
    (void)tid; (void)nthreads;
    const int k = c->k, M = c->M;
    uint64_t *prio = (uint64_t *)malloc(sizeof(uint64_t) * 2 * (size_t)M);
    if (!prio) { c->failed = 1; return; }
    uint64_t *np_ = prio, *op = prio + M;
    CHUNK_BEGIN(c, c->n, 512)
        /* points without new neighbours take no part in the local join */
        int any = 0;
        for (int m = 0; m < k; m++) any |= c->flg[i * k + m];
        for (int64_t r = c->rev_ptr[i]; r < c->rev_ptr[i + 1]; r++) any |= c->rev_flg[r];
        if (!any) { c->n_new[i] = 0; c->n_old[i] = 0; continue; }
        int32_t *nc = c->new_c + i * M, *oc = c->old_c + i * M;
        int32_t nn = 0, no = 0;
        for (int m = 0; m < k; m++) {
            int32_t j = c->idx[i * k + m];
            if (j < 0) continue;
            uint64_t pr = pair_priority(c->iter_seed, i, j);
            if (c->flg[i * k + m]) cand_push(nc, np_, &nn, M, j, pr);
            else cand_push(oc, op, &no, M, j, pr);
        }
        for (int64_t r = c->rev_ptr[i]; r < c->rev_ptr[i + 1]; r++) {
            int32_t j = c->rev_idx[r];
            uint64_t pr = pair_priority(c->iter_seed, i, j);
            if (c->rev_flg[r]) cand_push(nc, np_, &nn, M, j, pr);
            else cand_push(oc, op, &no, M, j, pr);
        }
        c->n_new[i] = nn; c->n_old[i] = no;
    CHUNK_END
    free(prio);
}

static void nnd_flag_worker(void *vctx, int tid, int nthreads) {
    nnd_ctx *c = (nnd_ctx *)vctx;
    (void)tid; (void)nthreads;
    const int k = c->k, M = c->M;
    CHUNK_BEGIN(c, c->n, 1024)
        const int32_t *nc = c->new_c + i * M;
        int nn = c->n_new[i];
        for (int m = 0; m < k; m++) {
            if (!c->flg[i * k + m]) continue;
            int32_t j = c->idx[i * k + m];
            for (int u = 0; u < nn; u++)
                if (nc[u] == j) { c->flg[i * k + m] = 0; break; }
        }
    CHUNK_END
}

static void nnd_thr_worker(void *vctx, int tid, int nthreads) {
    nnd_ctx *c = (nnd_ctx *)vctx;
    (void)tid; (void)nthreads;
    CHUNK_BEGIN(c, c->n, 4096)
        c->thr[i] = c->dst[i * c->k];
    CHUNK_END
}

static void nnd_join_worker(void *vctx, int tid, int nthreads) {
    nnd_ctx *c = (nnd_ctx *)vctx;
    (void)tid; (void)nthreads;
    const int M = c->M;
    for (;;) {
        int64_t ch = ATOMIC_FETCH_ADD(&c->next, 1);
        if (ch >= c->n_chunks) break;
        int64_t lo = ch * c->chunk, hi = lo + c->chunk < c->n ? lo + c->chunk : c->n;
        ubuf *bk = c->buckets + ch * c->n_blocks;
        for (int64_t i = lo; i < hi; i++) {
            const int32_t *nc = c->new_c + i * M, *oc = c->old_c + i * M;
            int nn = c->n_new[i], no = c->n_old[i];
            for (int u = 0; u < nn; u++) {
                int32_t p = nc[u];
                for (int v = u + 1; v < nn + no; v++) {
                    int32_t q = v < nn ? nc[v] : oc[v - nn];
                    if (q == p) continue;
                    float dd = nnd_dist(c, p, q);
                    EMIT(bk, p, q, dd);
                }
            }
        }
    }
}

static void nnd_apply_worker(void *vctx, int tid, int nthreads) {
    nnd_ctx *c = (nnd_ctx *)vctx;
    (void)tid; (void)nthreads;
    const int k = c->k;
    for (;;) {
        int64_t b = ATOMIC_FETCH_ADD(&c->next, 1);
        if (b >= c->n_blocks) break;
        int64_t count = 0;
        for (int64_t ch = 0; ch < c->n_chunks; ch++) {
            ubuf *bk = c->buckets + ch * c->n_blocks + b;
            for (int64_t u = 0; u < bk->n; u++) {
                const update_t *up = bk->data + u;
                int64_t p = up->p;
                count += heap_push(c->idx + p * k, c->dst + p * k, c->flg + p * k, k, up->q, up->d, 1);
            }
            bk->n = 0;
        }
        c->block_counts[b] = count;
    }
}

/* exact distances for the (wider) approximate heaps; keep the best k_final */
static void nnd_rescore_worker(void *vctx, int tid, int nthreads) {
    nnd_ctx *c = (nnd_ctx *)vctx;
    (void)tid; (void)nthreads;
    const int W = c->k, K = c->k_final;
    int32_t ti[1024]; float td[1024]; uint8_t tf[1024];
    CHUNK_BEGIN(c, c->n, 512)
        int32_t *ri = c->idx + i * W;
        uint8_t *rf = c->flg + i * W;
        int m = 0;
        for (int u = 0; u < W && u < 1024; u++) {
            if (ri[u] < 0) continue;
            ti[m] = ri[u]; tf[m] = rf[u];
            td[m] = dist(c->metric, c->X + i * c->d, c->X + (int64_t)ri[u] * c->d, c->d);
            m++;
        }
        /* insertion sort ascending (W is small) */
        for (int u = 1; u < m; u++) {
            int32_t xi = ti[u]; float xd = td[u]; uint8_t xf = tf[u];
            int v = u - 1;
            while (v >= 0 && td[v] > xd) { ti[v + 1] = ti[v]; td[v + 1] = td[v]; tf[v + 1] = tf[v]; v--; }
            ti[v + 1] = xi; td[v + 1] = xd; tf[v + 1] = xf;
        }
        /* descending order is a valid max-heap */
        int32_t *oi = c->idx2 + i * K;
        float *od = c->dst2 + i * K;
        uint8_t *of = c->flg2 + i * K;
        for (int u = 0; u < K; u++) {
            int s = K - 1 - u;
            if (s < m) { oi[u] = ti[s]; od[u] = td[s]; of[u] = tf[s]; }
            else { oi[u] = -1; od[u] = FLT_MAX; of[u] = 0; }
        }
        /* -1 entries must sit at the root: re-heapify if the row is short */
        if (m < K) {
            for (int u = 0; u < K; u++) {
                int s = u < K - m ? -1 : K - 1 - u;
                if (s < 0) { oi[u] = -1; od[u] = FLT_MAX; of[u] = 0; }
                else { oi[u] = ti[s]; od[u] = td[s]; of[u] = tf[s]; }
            }
        }
    CHUNK_END
}

static void nnd_sort_worker(void *vctx, int tid, int nthreads) {
    nnd_ctx *c = (nnd_ctx *)vctx;
    (void)tid; (void)nthreads;
    CHUNK_BEGIN(c, c->n, 1024) heap_sort_row(c->idx + i * c->k, c->dst + i * c->k, c->k); CHUNK_END
}

#define RUN(fn, ctx, nt) do { (ctx)->next = 0; run_threads(fn, ctx, nt); } while (0)

static int64_t nnd_apply_all(nnd_ctx *c, int n_threads) {
    RUN(nnd_apply_worker, c, n_threads);
    int64_t updates = 0;
    for (int64_t b = 0; b < c->n_blocks; b++) updates += c->block_counts[b];
    return updates;
}

/* Reverse graph by counting sort in REV_PARTS source ranges; sources stay in
 * ascending order within a row, whatever the number of threads. */
static void nnd_rev_count_worker(void *vctx, int tid, int nthreads) {
    nnd_ctx *c = (nnd_ctx *)vctx;
    (void)tid; (void)nthreads;
    for (int64_t p; (p = ATOMIC_FETCH_ADD(&c->next, 1)) < REV_PARTS;) {
        int32_t *cnt = c->rev_cnt + p * c->n;
        memset(cnt, 0, sizeof(int32_t) * c->n);
        for (int64_t e = c->n * p / REV_PARTS * c->k; e < c->n * (p + 1) / REV_PARTS * c->k; e++)
            if (c->idx[e] >= 0) cnt[c->idx[e]]++;
    }
}

static void nnd_rev_fill_worker(void *vctx, int tid, int nthreads) {
    nnd_ctx *c = (nnd_ctx *)vctx;
    (void)tid; (void)nthreads;
    const int k = c->k;
    for (int64_t p; (p = ATOMIC_FETCH_ADD(&c->next, 1)) < REV_PARTS;) {
        int32_t *off = c->rev_cnt + p * c->n;
        for (int64_t i = c->n * p / REV_PARTS; i < c->n * (p + 1) / REV_PARTS; i++)
            for (int m = 0; m < k; m++) {
                const int32_t j = c->idx[i * k + m];
                if (j < 0) continue;
                const int64_t pos = c->rev_ptr[j] + off[j]++;
                c->rev_idx[pos] = (int32_t)i;
                c->rev_flg[pos] = c->flg[i * k + m];
            }
    }
}

static int nnd_iterate(nnd_ctx *c, int it, int n_threads) {
    const int64_t n = c->n;
    RUN(nnd_rev_count_worker, c, n_threads);
    c->rev_ptr[0] = 0;
    for (int64_t j = 0; j < n; j++) {
        int32_t s = 0;
        for (int p = 0; p < REV_PARTS; p++) {
            const int32_t m = c->rev_cnt[p * n + j];
            c->rev_cnt[p * n + j] = s;
            s += m;
        }
        c->rev_ptr[j + 1] = c->rev_ptr[j] + s;
    }
    RUN(nnd_rev_fill_worker, c, n_threads);
    c->iter_seed = mix64(c->seed + 0x1234567ULL * (uint64_t)(it + 1));
    RUN(nnd_cand_worker, c, n_threads);
    RUN(nnd_flag_worker, c, n_threads);
    RUN(nnd_thr_worker, c, n_threads);
    c->chunk = 256;
    c->n_chunks = (n + c->chunk - 1) / c->chunk;
    if (c->n_chunks > c->max_chunks) { c->chunk = (n + c->max_chunks - 1) / c->max_chunks; c->n_chunks = (n + c->chunk - 1) / c->chunk; }
    RUN(nnd_join_worker, c, n_threads);
    if (c->failed) return -1;
    return 0;
}

int um_nndescent(const float *X, int64_t n, int d, int metric, int k,
                 const uint8_t *codes, int dq, float qscale2, double approx_width,
                 const int32_t *perm, const int32_t *nodes,
                 const int64_t *tree_offsets, int n_trees, int max_candidates,
                 int n_iters, double delta, uint64_t seed, int n_threads,
                 int verbose, int32_t *out_idx, float *out_dist) {
    nnd_ctx c;
    memset(&c, 0, sizeof(c));
    int W = (int)(approx_width * k + 0.5);
    if (W > 1000) W = 1000;
    if (W > n - 1) W = (int)(n - 1);
    if (W < k) W = k;
    int wide = W > k || codes != NULL; /* first phase: wide heaps and/or 8-bit codes */
    c.X = X; c.n = n; c.d = d; c.metric = metric; c.k = W; c.M = max_candidates;
    c.codes = codes; c.dq = dq; c.qscale2 = qscale2; c.approx = codes != NULL;
    c.perm = perm; c.nodes = nodes; c.tree_offsets = tree_offsets; c.n_trees = n_trees;
    c.seed = seed; c.k_final = k;
    c.idx = (int32_t *)malloc(sizeof(int32_t) * n * W);
    c.dst = (float *)malloc(sizeof(float) * n * W);
    c.flg = (uint8_t *)malloc(n * W);
    c.rev_ptr = (int64_t *)malloc(sizeof(int64_t) * (n + 1));
    c.rev_idx = (int32_t *)malloc(sizeof(int32_t) * n * W);
    c.rev_flg = (uint8_t *)malloc(n * W);
    c.new_c = (int32_t *)malloc(sizeof(int32_t) * n * c.M);
    c.old_c = (int32_t *)malloc(sizeof(int32_t) * n * c.M);
    c.rev_cnt = (int32_t *)malloc(sizeof(int32_t) * REV_PARTS * n);
    c.n_new = (int32_t *)malloc(sizeof(int32_t) * n);
    c.n_old = (int32_t *)malloc(sizeof(int32_t) * n);
    c.thr = (float *)malloc(sizeof(float) * n);
    c.max_chunks = 1024;
    c.n_blocks = n / 1024 < 1 ? 1 : (n / 1024 > 64 ? 64 : n / 1024);
    c.buckets = (ubuf *)calloc(c.max_chunks * c.n_blocks, sizeof(ubuf));
    c.block_counts = (int64_t *)calloc(c.n_blocks, sizeof(int64_t));
    int64_t max_leaves = 0;
    for (int t = 0; t < n_trees; t++)
        if (tree_offsets[t + 1] - tree_offsets[t] > max_leaves) max_leaves = tree_offsets[t + 1] - tree_offsets[t];
    c.leaves = (int32_t *)malloc(sizeof(int32_t) * 2 * (max_leaves + 1));
    int it = -1, total_it = 0;
    if (!c.idx || !c.dst || !c.flg || !c.rev_ptr || !c.rev_idx || !c.rev_flg || !c.new_c ||
        !c.old_c || !c.rev_cnt || !c.n_new || !c.n_old || !c.thr ||
        !c.buckets || !c.block_counts || !c.leaves)
        goto cleanup;

    for (int64_t i = 0; i < n * W; i++) { c.idx[i] = -1; c.dst[i] = FLT_MAX; c.flg[i] = 0; }

    /* 1. leaf join, one tree at a time */
    for (int t = 0; t < n_trees; t++) {
        const int32_t *tn = nodes + 4 * tree_offsets[t];
        int64_t nn = tree_offsets[t + 1] - tree_offsets[t], nl = 0;
        for (int64_t m = 0; m < nn; m++)
            if (tn[4 * m] == -1) { c.leaves[2 * nl] = tn[4 * m + 2]; c.leaves[2 * nl + 1] = tn[4 * m + 3]; nl++; }
        c.n_leaves = nl; c.tree = t;
        c.chunk = (nl + c.max_chunks - 1) / c.max_chunks;
        if (c.chunk < 4) c.chunk = 4;
        c.n_chunks = (nl + c.chunk - 1) / c.chunk;
        RUN(nnd_thr_worker, &c, n_threads);
        RUN(nnd_leaf_worker, &c, n_threads);
        if (c.failed) goto cleanup;
        nnd_apply_all(&c, n_threads);
    }
    RUN(nnd_random_fill_worker, &c, n_threads);

    /* 2. NN-descent (approximate phase on codes first, if any) */
    int exact_iters = 0;
    for (it = 0; it < n_iters || (!wide && exact_iters < 1); it++) {
        if (nnd_iterate(&c, it, n_threads)) { it = -1; goto cleanup; }
        int64_t updates = nnd_apply_all(&c, n_threads);
        total_it++;
        if (!wide) exact_iters++;
        if (verbose) fprintf(stderr, "  NN-descent iteration %d%s%s: %lld updates\n", it + 1, c.approx ? " (8-bit)" : "", wide ? " (wide)" : "", (long long)updates);
        int converged = (double)updates <= delta * (double)c.k * (double)n;
        if (wide && (converged || it + 1 >= n_iters)) {
            /* switch to exact distances: rescore and shrink heaps to k */
            c.idx2 = (int32_t *)malloc(sizeof(int32_t) * n * k);
            c.dst2 = (float *)malloc(sizeof(float) * n * k);
            c.flg2 = (uint8_t *)malloc(n * k);
            if (!c.idx2 || !c.dst2 || !c.flg2) { free(c.idx2); free(c.dst2); free(c.flg2); it = -1; goto cleanup; }
            RUN(nnd_rescore_worker, &c, n_threads);
            free(c.idx); free(c.dst); free(c.flg);
            c.idx = c.idx2; c.dst = c.dst2; c.flg = c.flg2;
            c.idx2 = NULL; c.dst2 = NULL; c.flg2 = NULL;
            c.k = k; c.approx = 0; wide = 0;
            if (verbose) fprintf(stderr, "  rescored, heaps truncated to k\n");
            continue;
        }
        if (!wide && converged) break;
        if (!wide && exact_iters >= 2 && it + 1 >= n_iters) break;
    }
    RUN(nnd_sort_worker, &c, n_threads);
    memcpy(out_idx, c.idx, sizeof(int32_t) * n * k);
    memcpy(out_dist, c.dst, sizeof(float) * n * k);
    it = total_it;

cleanup:
    if (c.buckets)
        for (int64_t b = 0; b < c.max_chunks * c.n_blocks; b++) free(c.buckets[b].data);
    free(c.buckets); free(c.block_counts); free(c.leaves);
    free(c.idx); free(c.dst); free(c.flg); free(c.rev_ptr); free(c.rev_idx); free(c.rev_flg);
    free(c.new_c); free(c.old_c); free(c.rev_cnt);
    free(c.n_new); free(c.n_old); free(c.thr);
    return it;
}

/* ------------------------------------------------------------------------- */
/* Query: forest descent + best-first graph search                           */
/* ------------------------------------------------------------------------- */

typedef struct {
    const float *X, *Q, *sqn;
    int64_t n, nq;
    int d, metric, k, n_trees;
    const int32_t *perm, *nodes, *gidx;
    const int64_t *tree_offsets, *gptr;
    float eps;
    uint64_t seed;
    int32_t *out_idx;
    float *out_dist;
    int64_t next;
    int failed;
} query_ctx;

typedef struct { float d; int32_t i; } qitem;

/* min-heap push/pop on a growable array */
static int qpush(qitem **h, int64_t *n, int64_t *cap, float d, int32_t i) {
    if (*n == *cap) {
        int64_t nc = *cap ? *cap * 2 : 256;
        qitem *p = (qitem *)realloc(*h, sizeof(qitem) * nc);
        if (!p) return -1;
        *h = p; *cap = nc;
    }
    int64_t pos = (*n)++;
    while (pos > 0) {
        int64_t par = (pos - 1) / 2;
        if ((*h)[par].d <= d) break;
        (*h)[pos] = (*h)[par];
        pos = par;
    }
    (*h)[pos].d = d; (*h)[pos].i = i;
    return 0;
}
static qitem qpop(qitem *h, int64_t *n) {
    qitem top = h[0], last = h[--(*n)];
    int64_t pos = 0;
    for (;;) {
        int64_t l = 2 * pos + 1, r = l + 1, c;
        if (l >= *n) break;
        c = (r < *n && h[r].d < h[l].d) ? r : l;
        if (h[c].d < last.d) { h[pos] = h[c]; pos = c; } else break;
    }
    if (*n > 0) h[pos] = last;
    return top;
}

static void query_worker(void *vctx, int tid, int nthreads) {
    query_ctx *c = (query_ctx *)vctx;
    (void)nthreads;
    const int d = c->d, k = c->k;
    int32_t *stamp = (int32_t *)malloc(sizeof(int32_t) * c->n);
    qitem *h = NULL;
    int64_t hn = 0, hcap = 0;
    rng_t rng;
    rng_seed(&rng, c->seed ^ ((uint64_t)tid * 0x9E3779B97F4A7C15ULL));
    if (!stamp) { c->failed = 1; return; }
    for (int64_t i = 0; i < c->n; i++) stamp[i] = -1;
    const float scale = 1.0f + c->eps;
    for (;;) {
        int64_t ch = ATOMIC_FETCH_ADD(&c->next, 1);
        int64_t lo = ch * 64;
        if (lo >= c->nq) break;
        int64_t hi = lo + 64 < c->nq ? lo + 64 : c->nq;
        for (int64_t qi = lo; qi < hi; qi++) {
            const float *q = c->Q + qi * d;
            int32_t *hi_ = c->out_idx + qi * k;
            float *hd = c->out_dist + qi * k;
            int32_t st = (int32_t)(qi & 0x7FFFFFFF);
            for (int m = 0; m < k; m++) { hi_[m] = -1; hd[m] = FLT_MAX; }
            hn = 0;
            for (int t = 0; t < c->n_trees; t++) {
                const int32_t *tn = c->nodes + 4 * c->tree_offsets[t];
                const int32_t *nd = tn;
                while (nd[0] != -1) {
                    if (nd[0] == -2) { nd = tn + 4 * (int64_t)nd[2]; continue; }
                    const float *xa = c->X + (int64_t)nd[0] * d, *xb = c->X + (int64_t)nd[1] * d;
                    float s = dot(q, xa, d) - dot(q, xb, d) - 0.5f * (c->sqn[nd[0]] - c->sqn[nd[1]]);
                    nd = tn + 4 * (int64_t)(s > 0.f ? nd[3] : nd[2]);
                }
                const int32_t *pr = c->perm + (int64_t)t * c->n;
                for (int32_t p = nd[2]; p < nd[3]; p++) {
                    int32_t j = pr[p];
                    if (stamp[j] == st) continue;
                    stamp[j] = st;
                    float dd = dist(c->metric, q, c->X + (int64_t)j * d, d);
                    if (dd < hd[0]) heap_push_nodup(hi_, hd, k, j, dd);
                    if (qpush(&h, &hn, &hcap, dd, j)) { c->failed = 1; goto done; }
                }
            }
            for (int tries = 0; hi_[0] < 0 && tries < 4 * k + 64; tries++) {
                int32_t j = (int32_t)rng_bounded(&rng, (uint32_t)c->n);
                if (stamp[j] == st) continue;
                stamp[j] = st;
                float dd = dist(c->metric, q, c->X + (int64_t)j * d, d);
                heap_push_nodup(hi_, hd, k, j, dd);
                if (qpush(&h, &hn, &hcap, dd, j)) { c->failed = 1; goto done; }
            }
            while (hn > 0) {
                qitem top = qpop(h, &hn);
                if (top.d > hd[0] * scale) break;
                for (int64_t e = c->gptr[top.i]; e < c->gptr[top.i + 1]; e++) {
                    int32_t j = c->gidx[e];
                    if (stamp[j] == st) continue;
                    stamp[j] = st;
                    float dd = dist(c->metric, q, c->X + (int64_t)j * d, d);
                    if (dd < hd[0] * scale) {
                        if (dd < hd[0]) heap_push_nodup(hi_, hd, k, j, dd);
                        if (qpush(&h, &hn, &hcap, dd, j)) { c->failed = 1; goto done; }
                    }
                }
            }
            heap_sort_row(hi_, hd, k);
        }
    }
done:
    free(stamp); free(h);
}

int um_query(const float *X, int64_t n, int d, int metric, const float *Q,
             int64_t nq, const int32_t *perm, const int32_t *nodes,
             const int64_t *tree_offsets, int n_trees,
             const int64_t *graph_indptr, const int32_t *graph_indices, int k,
             float epsilon, uint64_t seed, int n_threads, int32_t *out_idx,
             float *out_dist) {
    query_ctx c;
    memset(&c, 0, sizeof(c));
    c.X = X; c.Q = Q; c.n = n; c.nq = nq; c.d = d; c.metric = metric; c.k = k;
    c.n_trees = n_trees; c.perm = perm; c.nodes = nodes; c.tree_offsets = tree_offsets;
    c.gptr = graph_indptr; c.gidx = graph_indices; c.eps = epsilon; c.seed = seed;
    c.out_idx = out_idx; c.out_dist = out_dist;
    c.sqn = row_sq_norms(X, n, d);
    if (!c.sqn) return -1;
    int64_t max_threads = (nq + 63) / 64;
    RUN(query_worker, &c, n_threads < max_threads ? n_threads : (int)max_threads);
    free((void *)c.sqn);
    return c.failed ? -1 : 0;
}

/* ------------------------------------------------------------------------- */
/* smooth_knn_dist                                                           */
/* ------------------------------------------------------------------------- */

typedef struct {
    const float *dist;
    int64_t n;
    int k, n_iter, skip_first;
    double target, local_connectivity, mean_distances;
    float *sigmas, *rhos;
    int64_t next;
} smooth_ctx;

#define SMOOTH_K_TOLERANCE 1e-5
#define MIN_K_DIST_SCALE 1e-3

static void smooth_worker(void *vctx, int tid, int nthreads) {
    smooth_ctx *c = (smooth_ctx *)vctx;
    (void)tid; (void)nthreads;
    const int k = c->k;
    const double lc = c->local_connectivity;
    CHUNK_BEGIN(c, c->n, 1024)
        const float *row = c->dist + i * k;
        double rho = 0.0, mean_row = 0.0;
        int n_finite = 0, n_nz = 0;
        /* non-zero finite distances are a sorted subsequence of the row */
        int index = (int)floor(lc);
        double interp = lc - index;
        double nz_prev = 0.0, nz_at_index = 0.0, nz_at_index_m1 = 0.0, nz_first = 0.0, nz_max = 0.0;
        for (int j = 0; j < k; j++) {
            double v = row[j];
            if (!isfinite(v)) continue;
            n_finite++; mean_row += v;
            if (v > 0.0) {
                if (n_nz == 0) nz_first = v;
                if (n_nz == index - 1) nz_at_index_m1 = v;
                if (n_nz == index) nz_at_index = v;
                if (v > nz_max) nz_max = v;
                n_nz++;
                nz_prev = v;
            }
        }
        (void)nz_prev;
        if (n_finite > 0) mean_row /= n_finite;
        if (n_nz >= lc) {
            if (index > 0) {
                rho = nz_at_index_m1;
                if (interp > SMOOTH_K_TOLERANCE) rho += interp * (nz_at_index - nz_at_index_m1);
            } else {
                rho = interp * nz_first;
            }
        } else if (n_nz > 0) {
            rho = nz_max;
        }
        double lo = 0.0, hi = DBL_MAX, mid = 1.0;
        for (int it = 0; it < c->n_iter; it++) {
            double psum = 0.0;
            for (int j = c->skip_first; j < k; j++) {
                double dd = (double)row[j] - rho;
                psum += dd > 0 ? exp(-(dd / mid)) : 1.0;
            }
            if (fabs(psum - c->target) < SMOOTH_K_TOLERANCE) break;
            if (psum > c->target) {
                hi = mid; mid = (lo + hi) / 2.0;
            } else {
                lo = mid;
                if (hi == DBL_MAX) mid *= 2; else mid = (lo + hi) / 2.0;
            }
        }
        if (rho > 0.0) {
            if (mid < MIN_K_DIST_SCALE * mean_row) mid = MIN_K_DIST_SCALE * mean_row;
        } else {
            if (mid < MIN_K_DIST_SCALE * c->mean_distances) mid = MIN_K_DIST_SCALE * c->mean_distances;
        }
        c->sigmas[i] = (float)mid;
        c->rhos[i] = (float)rho;
    CHUNK_END
}

void um_smooth_knn_dist(const float *dist, int64_t n, int k, double target,
                        double local_connectivity, int n_iter, int skip_first,
                        double mean_distances, int n_threads, float *sigmas,
                        float *rhos) {
    smooth_ctx c;
    memset(&c, 0, sizeof(c));
    c.dist = dist; c.n = n; c.k = k; c.n_iter = n_iter; c.skip_first = skip_first;
    c.target = target; c.local_connectivity = local_connectivity;
    c.mean_distances = mean_distances; c.sigmas = sigmas; c.rhos = rhos;
    RUN(smooth_worker, &c, n < 4096 ? 1 : n_threads);
}

/* ------------------------------------------------------------------------- */
/* SGD layout optimisation                                                   */
/* ------------------------------------------------------------------------- */

/* x^b for a batch; no branches, libm calls or type punning through unions, so
 * that compilers vectorise it (relative error < 1.2e-4). */
FORCE_INLINE float pow_kernel(float x, float b) {
    x = x > 1e-30f ? x : 1e-30f;
    uint32_t ui;
    memcpy(&ui, &x, 4);
    const int32_t e = (int32_t)(ui - 0x3F3504F3u) >> 23;
    ui -= (uint32_t)e << 23;
    float m;
    memcpy(&m, &ui, 4);
    const float t = m - 1.0f;
    const float lg = (float)e + t * (1.44264757f + t * (-0.720541211f + t * (0.485214057f +
                     t * (-0.391123173f + t * 0.255666872f))));
    float y = b * lg;
    y = y < -126.f ? -126.f : (y > 126.f ? 126.f : y);
    const int32_t fl = (int32_t)(y + 127.5f) - 127; /* round; the sum is positive */
    const float f = y - (float)fl;
    const float pf = 0.99992894f + f * (0.693276242f + f * (0.242604051f + f * 0.0550886838f));
    const uint32_t ei = (uint32_t)(fl + 127) << 23;
    float sc;
    memcpy(&sc, &ei, 4);
    return pf * sc;
}

FORCE_INLINE float clip4(float v) { return v > 4.f ? 4.f : (v < -4.f ? -4.f : v); }

typedef struct {
    float *head_emb;
    const float *tail_emb;
    int dim;
    int64_t n_tail;
    const int32_t *head, *tail;
    const uint32_t *rate;
    float nsr, a, b, gamma;
    double alpha0;
    int n_epochs, e0, e1, move_other;
    uint64_t seed;
    const int64_t *chunk_bounds;
    int64_t n_chunks;
    int64_t *counters; /* one work counter per epoch */
    barrier_t bar;
} sgd_ctx;

#define MAX_DIM_STACK 64

FORCE_INLINE float epoch_alpha(const sgd_ctx *c, int e) {
    return (float)(e == 0 ? c->alpha0 : c->alpha0 * (1.0 - (double)(e - 1) / (double)c->n_epochs));
}

#define POS_BATCH 16 /* edges whose updates are computed together */
#define NEG_GROUP 8  /* negatives per edge evaluated in one vector loop */
#define RATE_ONE 0x80000000u

/* Edge with rate r = w / w_max (fixed point, RATE_ONE = 1) is sampled in the
 * epochs e >= 1 where floor(e r) increases, i.e. every 1 / r epochs as with
 * umap-learn's epochs_per_sample, but without per-edge state. */
FORCE_INLINE int edge_due(uint32_t rate, uint32_t e) {
    return ((e * rate) & (RATE_ONE - 1)) < rate;
}

/* Number of negatives of an edge sampled in epoch e (fractional rates only). */
FORCE_INLINE int fractional_neg(uint32_t rate, int e, float nsr) {
    const uint64_t kth = ((uint64_t)e * rate) >> 31; /* this is the kth sample, from 1 */
    return (int)((int64_t)((double)kth * nsr) - (int64_t)((double)(kth - 1) * nsr));
}

/* Negative samples: a Weyl sequence through a multiplicative mixer.  Unlike
 * xorshift there is no serial dependency beyond one addition; each step gives
 * two 32-bit numbers. */
FORCE_INLINE uint64_t neg_bits(uint64_t *w) {
    uint64_t z = (*w += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 32)) * 0xD6E8FEB86659FD93ULL;
    return z ^ (z >> 32);
}

/* Attraction and repulsion for up to POS_BATCH edges with distinct heads.
 * nneg: negatives per edge, or 0 if the rate is fractional. */
FORCE_INLINE void sgd_apply(const sgd_ctx *c, const int64_t *edge, int n_pos, int e, float alpha,
                            uint64_t *rng, const int dim, const int nneg) {
    float *he = c->head_emb, *te = (float *)c->tail_emb; /* written only if move_other */
    const float a = c->a, b = c->b, m2ab = -2.0f * a * b, two_gamma_b = 2.0f * c->gamma * b;
    const uint64_t n_tail = (uint64_t)c->n_tail;
    const int w = (n_pos + 3) & ~3; /* whole vectors; the padding repeats edge 0 */
    float cur[MAX_DIM_STACK][POS_BATCH], acc[MAX_DIM_STACK][POS_BATCH], co[POS_BATCH * NEG_GROUP];
    float df[MAX_DIM_STACK][POS_BATCH * NEG_GROUP];
    for (int q = 0; q < w; q++) {
        const int64_t i = edge[q < n_pos ? q : 0];
        const float *x = he + (int64_t)c->head[i] * dim, *y = te + (int64_t)c->tail[i] * dim;
        for (int t = 0; t < dim; t++) { cur[t][q] = x[t]; df[t][q] = x[t] - y[t]; }
    }
    for (int q = 0; q < w; q++) {
        float d2 = 0.f;
        for (int t = 0; t < dim; t++) d2 += df[t][q] * df[t][q];
        const float pb = pow_kernel(d2, b);
        d2 = d2 > 1e-30f ? d2 : 1e-30f;
        co[q] = m2ab * pb / (d2 * (a * pb + 1.0f));
    }
    for (int t = 0; t < dim; t++)
        for (int q = 0; q < w; q++) { df[t][q] = clip4(co[q] * df[t][q]) * alpha; cur[t][q] += df[t][q]; acc[t][q] = 0.f; }
    /* Move both end points.  (Moving only the head by twice the step saves
     * writes to other threads' points but measurably lowers trustworthiness.) */
    if (c->move_other)
        for (int q = 0; q < n_pos; q++) {
            float *x = he + (int64_t)c->head[edge[q]] * dim, *y = te + (int64_t)c->tail[edge[q]] * dim;
            for (int t = 0; t < dim; t++) { x[t] += df[t][q]; y[t] -= df[t][q]; }
        }

    int need[POS_BATCH], total = nneg;
    if (!nneg)
        for (int q = 0; q < w; q++) {
            need[q] = fractional_neg(c->rate[edge[q < n_pos ? q : 0]], e, c->nsr);
            total = need[q] > total ? need[q] : total;
        }
    for (int p0 = 0; p0 < total; p0 += NEG_GROUP) {
        const int g = total - p0 < NEG_GROUP ? total - p0 : NEG_GROUP, m = g * w;
        uint64_t bits = 0;
        for (int p = 0; p < g; p++)
            for (int q = 0; q < w; q++) {
                bits = (q & 1) ? bits >> 32 : neg_bits(rng);
                const float *y = te + (int64_t)(((bits & 0xFFFFFFFFULL) * n_tail) >> 32) * dim;
                /* drawing the head itself gives distance and force 0 */
                for (int t = 0; t < dim; t++) df[t][p * w + q] = cur[t][q] - y[t];
            }
        for (int u = 0; u < m; u++) {
            float d2 = 0.f;
            for (int t = 0; t < dim; t++) d2 += df[t][u] * df[t][u];
            co[u] = two_gamma_b / ((0.001f + d2) * (a * pow_kernel(d2, b) + 1.0f));
        }
        if (!nneg)
            for (int p = 0; p < g; p++)
                for (int q = 0; q < w; q++)
                    if (p0 + p >= need[q]) co[p * w + q] = 0.f;
        for (int t = 0; t < dim; t++)
            for (int p = 0; p < g; p++)
                for (int q = 0; q < w; q++) acc[t][q] += clip4(co[p * w + q] * df[t][p * w + q]);
    }
    for (int q = 0; q < n_pos; q++) {
        float *x = he + (int64_t)c->head[edge[q]] * dim;
        if (c->move_other) /* x may have been moved as the tail of another edge */
            for (int t = 0; t < dim; t++) x[t] += acc[t][q] * alpha;
        else
            for (int t = 0; t < dim; t++) x[t] = cur[t][q] + acc[t][q] * alpha;
    }
}

/* One epoch of SGD over edges [lo, hi).  Edges are interleaved so that
 * consecutive ones have different heads; runs of distinct heads are computed
 * together, which vectorises the whole update.  The negative samples of an
 * edge are all evaluated at the head's position after the attraction. */
FORCE_INLINE void sgd_chunk(const sgd_ctx *c, int64_t lo, int64_t hi, int e, uint64_t *rng,
                            const int dim, const int nneg) {
    const float alpha = epoch_alpha(c, e);
    int32_t active[256];
    int64_t batch[POS_BATCH];
    int nb = 0;
    int32_t prev = -1, first = -1;
    int wrapped = 0; /* a new round over the block's heads has started within the batch */
    for (int64_t blo = lo; blo < hi; blo += 256) {
        const int len = (int)(blo + 256 < hi ? 256 : hi - blo);
        const uint32_t *rate = c->rate + blo;
        /* branch-free compaction of the edges due in this epoch */
        int n_act = 0;
        for (int i = 0; i < len; i++) {
            active[n_act] = i;
            n_act += edge_due(rate[i], (uint32_t)e);
        }
        for (int u = 0; u < n_act; u++) {
            const int64_t i = blo + active[u];
            const int32_t j = c->head[i];
            wrapped |= j <= prev;
            if (nb == POS_BATCH || (wrapped && j >= first && nb)) {
                sgd_apply(c, batch, nb, e, alpha, rng, dim, nneg);
                nb = 0;
            }
            if (nb == 0) { first = j; wrapped = 0; }
            batch[nb++] = i;
            prev = j;
        }
    }
    if (nb) sgd_apply(c, batch, nb, e, alpha, rng, dim, nneg);
}

/* Scalar variant for dim > MAX_DIM_STACK. */
static void sgd_chunk_seq(const sgd_ctx *c, int64_t lo, int64_t hi, int e, uint64_t *rng) {
    const int dim = c->dim;
    float *te = (float *)c->tail_emb;
    const float a = c->a, b = c->b, alpha = epoch_alpha(c, e);
    for (int64_t i = lo; i < hi; i++) {
        if (!edge_due(c->rate[i], (uint32_t)e)) continue;
        float *cur = c->head_emb + (int64_t)c->head[i] * dim;
        float *oth = te + (int64_t)c->tail[i] * dim;
        float d2 = 0.f;
        for (int t = 0; t < dim; t++) { float df = cur[t] - oth[t]; d2 += df * df; }
        if (d2 > 0.f) {
            float pb = pow_kernel(d2, b);
            float gc = -2.0f * a * b * pb / (d2 * (a * pb + 1.0f));
            for (int t = 0; t < dim; t++) {
                const float g = clip4(gc * (cur[t] - oth[t])) * alpha;
                cur[t] += g;
                if (c->move_other) oth[t] -= g;
            }
        }
        const int n_neg = fractional_neg(c->rate[i], e, c->nsr);
        for (int p = 0; p < n_neg; p++) {
            const float *o2 = te + (int64_t)(((neg_bits(rng) >> 32) * (uint64_t)c->n_tail) >> 32) * dim;
            float dd2 = 0.f;
            for (int t = 0; t < dim; t++) { float df = cur[t] - o2[t]; dd2 += df * df; }
            float g2 = 2.0f * c->gamma * b / ((0.001f + dd2) * (a * pow_kernel(dd2, b) + 1.0f));
            for (int t = 0; t < dim; t++) cur[t] += clip4(g2 * (cur[t] - o2[t])) * alpha;
        }
    }
}

FORCE_INLINE void sgd_loop(sgd_ctx *c, int nthreads, const int dim, const int nneg) {
    /* nothing is due in epoch 0 */
    for (int e = c->e0 > 1 ? c->e0 : 1; e < c->e1; e++) {
        int64_t *counter = c->counters + (e - c->e0);
        for (;;) {
            int64_t ch = ATOMIC_FETCH_ADD(counter, 1);
            if (ch >= c->n_chunks) break;
            /* RNG stream depends only on (seed, epoch, chunk), not on the thread */
            uint64_t rng = mix64(c->seed ^ mix64((uint64_t)e * 0x9E3779B97F4A7C15ULL + (uint64_t)ch));
            if (dim > MAX_DIM_STACK) sgd_chunk_seq(c, c->chunk_bounds[ch], c->chunk_bounds[ch + 1], e, &rng);
            else sgd_chunk(c, c->chunk_bounds[ch], c->chunk_bounds[ch + 1], e, &rng, dim, nneg);
        }
        if (nthreads > 1) barrier_wait(&c->bar);
    }
}

static void sgd_worker(void *vctx, int tid, int nthreads) {
    sgd_ctx *c = (sgd_ctx *)vctx;
    (void)tid;
    const int nneg = c->nsr >= 1.f && c->nsr < 1e6f && c->nsr == floorf(c->nsr) ? (int)c->nsr : 0;
    if (c->dim == 2 && nneg == 5) sgd_loop(c, nthreads, 2, 5); /* the default */
    else if (c->dim == 2) sgd_loop(c, nthreads, 2, nneg);
    else if (c->dim == 3) sgd_loop(c, nthreads, 3, nneg);
    else sgd_loop(c, nthreads, c->dim, nneg);
}

void um_sgd(float *head_emb, const float *tail_emb, int dim, int64_t n_tail,
            const int32_t *head, const int32_t *tail, int64_t n_edges,
            const uint32_t *rate,
            float negative_sample_rate, float a, float b, float gamma,
            double initial_alpha, int n_epochs_total, int epoch_start,
            int epoch_end, int move_other, uint64_t seed, int n_threads) {
    sgd_ctx c;
    memset(&c, 0, sizeof(c));
    c.head_emb = head_emb; c.tail_emb = tail_emb; c.dim = dim; c.n_tail = n_tail;
    c.head = head; c.tail = tail; c.rate = rate;
    c.nsr = negative_sample_rate; c.a = a; c.b = b; c.gamma = gamma;
    c.alpha0 = initial_alpha; c.n_epochs = n_epochs_total; c.e0 = epoch_start; c.e1 = epoch_end;
    c.move_other = move_other; c.seed = seed;
    if (epoch_end <= epoch_start || n_edges <= 0) return;
    /* Chunks of ~equal expected work; their number does not depend on n_threads
     * so that the random streams (per epoch and chunk) are thread-independent. */
    int64_t n_chunks = n_edges / 512;
    if (n_chunks < 1) n_chunks = 1;
    if (n_chunks > 4096) n_chunks = 4096;
    int64_t *bounds = (int64_t *)malloc(sizeof(int64_t) * (n_chunks + 1));
    int64_t *counters = (int64_t *)calloc((size_t)(epoch_end - epoch_start), sizeof(int64_t));
    if (!bounds || !counters) { free(bounds); free(counters); return; }
    double total = 0.0;
    for (int64_t i = 0; i < n_edges; i++) total += rate[i];
    bounds[0] = 0;
    int64_t t = 1;
    double acc = 0.0;
    for (int64_t i = 0; i < n_edges && t < n_chunks; i++) {
        acc += rate[i];
        if (acc >= total * (double)t / (double)n_chunks) bounds[t++] = i + 1;
    }
    while (t <= n_chunks) bounds[t++] = n_edges;
    c.chunk_bounds = bounds; c.n_chunks = n_chunks; c.counters = counters;
    /* ~1 thread per 8 chunks; more just adds barrier contention */
    int64_t max_t = (n_chunks + 7) / 8;
    if (n_threads > max_t) n_threads = (int)max_t;
    if (n_threads < 1) n_threads = 1;
    n_threads = threads_available(n_threads); /* the barrier must know the real count */
    c.bar.n = n_threads;
    run_threads(sgd_worker, &c, n_threads);
    free(bounds); free(counters);
}

/* ------------------------------------------------------------------------- */
/* 8-bit encoding                                                            */
/* ------------------------------------------------------------------------- */

typedef struct {
    const float *X;
    uint8_t *codes;
    int64_t n;
    int d;
    float lo, inv_scale;
    int64_t next;
} quant_ctx;

static void quant_worker(void *vctx, int tid, int nthreads) {
    quant_ctx *c = (quant_ctx *)vctx;
    (void)tid; (void)nthreads;
    CHUNK_BEGIN(c, c->n, 512)
        const float *x = c->X + i * c->d;
        uint8_t *o = c->codes + i * c->d;
        for (int j = 0; j < c->d; j++) {
            float v = (x[j] - c->lo) * c->inv_scale + 0.5f;
            v = v < 0.f ? 0.f : (v > 255.f ? 255.f : v);
            o[j] = (uint8_t)v;
        }
    CHUNK_END
}

void um_quantize(const float *X, int64_t n, int d, float lo, float scale, int n_threads,
                 uint8_t *codes) {
    quant_ctx c;
    memset(&c, 0, sizeof(c));
    c.X = X; c.codes = codes; c.n = n; c.d = d; c.lo = lo; c.inv_scale = 1.0f / scale;
    RUN(quant_worker, &c, n_threads);
}

/* ------------------------------------------------------------------------- */
/* Threaded CSR mat-vec with rank-one deflation: y = A x - u (u . x)          */
/* ------------------------------------------------------------------------- */

typedef struct {
    const int64_t *indptr;
    const int32_t *indices;
    const float *data, *x, *u;
    float *y;
    double ux;
    int64_t n;
    const int64_t *bounds;
} spmv_ctx;

static void spmv_worker(void *vctx, int tid, int nthreads) {
    spmv_ctx *c = (spmv_ctx *)vctx;
    (void)nthreads;
    const float ux = (float)c->ux;
    for (int64_t i = c->bounds[tid]; i < c->bounds[tid + 1]; i++) {
        float s = 0.f;
        for (int64_t e = c->indptr[i]; e < c->indptr[i + 1]; e++) s += c->data[e] * c->x[c->indices[e]];
        c->y[i] = c->u ? s - c->u[i] * ux : s;
    }
}

void um_spmv(const int64_t *indptr, const int32_t *indices, const float *data, int64_t n,
             const float *x, const float *u, float *y, int n_threads) {
    spmv_ctx c;
    memset(&c, 0, sizeof(c));
    c.indptr = indptr; c.indices = indices; c.data = data; c.x = x; c.u = u; c.y = y; c.n = n;
    if (u) {
        double s = 0.0;
        for (int64_t i = 0; i < n; i++) s += (double)u[i] * x[i];
        c.ux = s;
    }
    int64_t nnz = indptr[n];
    if (n_threads > 1 + nnz / 200000) n_threads = (int)(1 + nnz / 200000);
    if (n_threads < 1) n_threads = 1;
    int64_t bounds[257];
    if (n_threads > 256) n_threads = 256;
    n_threads = threads_available(n_threads); /* rows are split statically */
    bounds[0] = 0;
    int64_t r = 0;
    for (int t = 1; t < n_threads; t++) {
        int64_t target = nnz * t / n_threads;
        while (r < n && indptr[r] < target) r++;
        bounds[t] = r;
    }
    bounds[n_threads] = n;
    c.bounds = bounds;
    run_threads(spmv_worker, &c, n_threads);
}

/* ------------------------------------------------------------------------- */
/* Fuzzy union of the directed membership graph (CSR result)                 */
/* ------------------------------------------------------------------------- */

typedef struct {
    const int32_t *knn;
    const float *dist, *sigmas, *rhos;
    int64_t n;
    int k;
    float mix;
    int32_t *fi;      /* n x k: valid neighbours of each row, sorted by index */
    float *fv;
    int32_t *fn;      /* number of valid entries of each row */
    const int64_t *tptr; /* transpose */
    const int32_t *ti;
    const float *tv;
    int64_t *indptr;
    int32_t *indices;
    float *data;
    int64_t next;
} union_ctx;

static void union_member_worker(void *vctx, int tid, int nthreads) {
    union_ctx *c = (union_ctx *)vctx;
    (void)tid; (void)nthreads;
    const int k = c->k;
    CHUNK_BEGIN(c, c->n, 1024)
        int32_t *fi = c->fi + i * k;
        float *fv = c->fv + i * k;
        const float rho = c->rhos[i], sig = c->sigmas[i];
        int m = 0;
        for (int j = 0; j < k; j++) {
            const int32_t q = c->knn[i * k + j];
            if (q < 0 || q == i) continue;
            const float dd = c->dist[i * k + j] - rho;
            const float v = (dd > 0.f && sig > 0.f) ? expf(-dd / sig) : 1.0f;
            if (!(v > 0.f)) continue;
            int u = m++;
            while (u > 0 && fi[u - 1] > q) { fi[u] = fi[u - 1]; fv[u] = fv[u - 1]; u--; }
            fi[u] = q; fv[u] = v;
        }
        c->fn[i] = m;
    CHUNK_END
}

/* Merge row i with row i of the transpose; with out_i == NULL only count. */
FORCE_INLINE int64_t union_row(const union_ctx *c, int64_t i, int32_t *out_i, float *out_v) {
    const int32_t *ai = c->fi + i * c->k, *bi = c->ti + c->tptr[i];
    const float *av = c->fv + i * c->k, *bv = c->tv + c->tptr[i];
    const int64_t na = c->fn[i], nb = c->tptr[i + 1] - c->tptr[i];
    const float mix = c->mix;
    int64_t x = 0, y = 0, m = 0;
    while (x < na || y < nb) {
        int32_t q;
        float l = 0.f, r = 0.f;
        if (y >= nb || (x < na && ai[x] < bi[y])) { q = ai[x]; l = av[x++]; }
        else if (x >= na || bi[y] < ai[x]) { q = bi[y]; r = bv[y++]; }
        else { q = ai[x]; l = av[x++]; r = bv[y++]; }
        const float prod = l * r;
        const float v = mix * (l + r - prod) + (1.0f - mix) * prod;
        if (v == 0.f) continue;
        if (out_i) { out_i[m] = q; out_v[m] = v; }
        m++;
    }
    return m;
}

static void union_count_worker(void *vctx, int tid, int nthreads) {
    union_ctx *c = (union_ctx *)vctx;
    (void)tid; (void)nthreads;
    CHUNK_BEGIN(c, c->n, 1024) c->indptr[i + 1] = union_row(c, i, NULL, NULL); CHUNK_END
}

static void union_fill_worker(void *vctx, int tid, int nthreads) {
    union_ctx *c = (union_ctx *)vctx;
    (void)tid; (void)nthreads;
    CHUNK_BEGIN(c, c->n, 1024)
        union_row(c, i, c->indices + c->indptr[i], c->data + c->indptr[i]);
    CHUNK_END
}

int um_fuzzy_union(const int32_t *knn, const float *dist, const float *sigmas, const float *rhos,
                   int64_t n, int k, float mix, int n_threads, int64_t *indptr,
                   int32_t **indices_out, float **data_out) {
    union_ctx c;
    memset(&c, 0, sizeof(c));
    c.knn = knn; c.dist = dist; c.sigmas = sigmas; c.rhos = rhos; c.n = n; c.k = k; c.mix = mix;
    c.indptr = indptr;
    if (n < 4096) n_threads = 1;
    const size_t cap = (size_t)n * (size_t)k + 1;
    int rc = -1;
    int64_t *tptr = (int64_t *)calloc((size_t)n + 2, sizeof(int64_t));
    int32_t *ti = (int32_t *)malloc(sizeof(int32_t) * cap);
    float *tv = (float *)malloc(sizeof(float) * cap);
    c.fi = (int32_t *)malloc(sizeof(int32_t) * cap);
    c.fv = (float *)malloc(sizeof(float) * cap);
    c.fn = (int32_t *)malloc(sizeof(int32_t) * ((size_t)n + 1));
    *indices_out = NULL; *data_out = NULL;
    if (!tptr || !ti || !tv || !c.fi || !c.fv || !c.fn) goto done;
    RUN(union_member_worker, &c, n_threads);
    /* transpose by counting sort; its rows come out sorted.  tptr is shifted by
     * one during the fill so that it ends up as the row pointer. */
    for (int64_t i = 0; i < n; i++)
        for (int j = 0; j < c.fn[i]; j++) tptr[c.fi[i * k + j] + 2]++;
    for (int64_t i = 0; i < n; i++) tptr[i + 2] += tptr[i + 1];
    for (int64_t i = 0; i < n; i++)
        for (int j = 0; j < c.fn[i]; j++) {
            const int64_t pos = tptr[c.fi[i * k + j] + 1]++;
            ti[pos] = (int32_t)i; tv[pos] = c.fv[i * k + j];
        }
    c.tptr = tptr; c.ti = ti; c.tv = tv;
    indptr[0] = 0;
    RUN(union_count_worker, &c, n_threads);
    for (int64_t i = 0; i < n; i++) indptr[i + 1] += indptr[i];
    c.indices = (int32_t *)malloc(sizeof(int32_t) * ((size_t)indptr[n] + 1));
    c.data = (float *)malloc(sizeof(float) * ((size_t)indptr[n] + 1));
    if (!c.indices || !c.data) { free(c.indices); free(c.data); goto done; }
    RUN(union_fill_worker, &c, n_threads);
    *indices_out = c.indices; *data_out = c.data;
    rc = 0;
done:
    free(tptr); free(ti); free(tv); free(c.fi); free(c.fv); free(c.fn);
    return rc;
}

/* ------------------------------------------------------------------------- */
/* Pruned edge list, interleaved within blocks of 32 heads                   */
/* ------------------------------------------------------------------------- */

typedef struct {
    const int64_t *indptr;
    const int32_t *indices;
    const float *data;
    int64_t n, n_blocks;
    float thr, wmax;
    int64_t *bptr; /* first output edge of each block */
    int32_t *head, *tail;
    uint32_t *rate;
    int64_t next;
} edges_ctx;

#define EDGE_BLOCK 32

static void edges_count_worker(void *vctx, int tid, int nthreads) {
    edges_ctx *c = (edges_ctx *)vctx;
    (void)tid; (void)nthreads;
    CHUNK_BEGIN(c, c->n_blocks, 32)
        const int64_t r1 = (i + 1) * EDGE_BLOCK < c->n ? (i + 1) * EDGE_BLOCK : c->n;
        int64_t m = 0;
        for (int64_t e = c->indptr[i * EDGE_BLOCK]; e < c->indptr[r1]; e++)
            m += c->data[e] >= c->thr && c->data[e] > 0.f;
        c->bptr[i + 1] = m;
    CHUNK_END
}

/* w / wmax in fixed point, rounded up so that e * rate reaches whole numbers in time */
FORCE_INLINE uint32_t weight_rate(float w, float wmax) {
    const double r = ceil((double)w / (double)wmax * (double)RATE_ONE);
    return r >= (double)RATE_ONE ? RATE_ONE : (uint32_t)r;
}

static void edges_fill_worker(void *vctx, int tid, int nthreads) {
    edges_ctx *c = (edges_ctx *)vctx;
    (void)tid; (void)nthreads;
    CHUNK_BEGIN(c, c->n_blocks, 32)
        const int64_t r0 = i * EDGE_BLOCK, r1 = r0 + EDGE_BLOCK < c->n ? r0 + EDGE_BLOCK : c->n;
        int64_t pos[EDGE_BLOCK], o = c->bptr[i];
        int32_t row[EDGE_BLOCK];
        int live = 0;
        for (int64_t r = r0; r < r1; r++) { row[live] = (int32_t)r; pos[live++] = c->indptr[r]; }
        while (live) { /* one kept edge of every head per round */
            int m = 0;
            for (int u = 0; u < live; u++) {
                const int64_t end = c->indptr[row[u] + 1];
                int64_t e = pos[u];
                while (e < end && !(c->data[e] >= c->thr && c->data[e] > 0.f)) e++;
                if (e == end) continue;
                c->head[o] = row[u]; c->tail[o] = c->indices[e]; c->rate[o] = weight_rate(c->data[e], c->wmax);
                o++;
                row[m] = row[u]; pos[m++] = e + 1;
            }
            live = m;
        }
    CHUNK_END
}

/* Two calls: with head == NULL fill bptr (n_blocks + 1 entries) and return the
 * number of edges; then allocate the outputs and call again. */
int64_t um_edges(const int64_t *indptr, const int32_t *indices, const float *data, int64_t n,
                 float thr, float wmax, int64_t *bptr, int32_t *head, int32_t *tail, uint32_t *rate,
                 int n_threads) {
    edges_ctx c;
    memset(&c, 0, sizeof(c));
    c.indptr = indptr; c.indices = indices; c.data = data; c.n = n; c.thr = thr; c.wmax = wmax;
    c.n_blocks = (n + EDGE_BLOCK - 1) / EDGE_BLOCK; c.bptr = bptr;
    c.head = head; c.tail = tail; c.rate = rate;
    if (indptr[n] < 100000) n_threads = 1;
    if (!head) {
        bptr[0] = 0;
        RUN(edges_count_worker, &c, n_threads);
        for (int64_t b = 0; b < c.n_blocks; b++) bptr[b + 1] += bptr[b];
    } else {
        RUN(edges_fill_worker, &c, n_threads);
    }
    return bptr[c.n_blocks];
}

/* ------------------------------------------------------------------------- */
/* Multilevel spectral initialisation: coarsening and Chebyshev filter       */
/* ------------------------------------------------------------------------- */

/* Greedy aggregation of a symmetric CSR graph.  First every node whose
 * neighbours are all free starts an aggregate with them; the remaining nodes
 * join the aggregate they are connected to most strongly.  Returns the number
 * of aggregates, or -1 on allocation failure. */
int64_t um_aggregate(const int64_t *indptr, const int32_t *indices, const float *data, int64_t n,
                     int32_t *agg) {
    int32_t *first = (int32_t *)malloc(sizeof(int32_t) * (n > 0 ? n : 1));
    if (!first) return -1;
    int32_t na = 0;
    for (int64_t i = 0; i < n; i++) agg[i] = -1;
    for (int64_t i = 0; i < n; i++) {
        if (agg[i] >= 0) continue;
        int64_t e = indptr[i];
        while (e < indptr[i + 1] && agg[indices[e]] < 0) e++;
        if (e < indptr[i + 1]) continue;
        agg[i] = na;
        for (e = indptr[i]; e < indptr[i + 1]; e++) agg[indices[e]] = na;
        na++;
    }
    memcpy(first, agg, sizeof(int32_t) * n);
    for (int64_t i = 0; i < n; i++) {
        if (first[i] >= 0) continue;
        /* some neighbour was taken in the first pass, or i would have started one */
        float best = -1.f;
        int32_t to = -1;
        for (int64_t e = indptr[i]; e < indptr[i + 1]; e++)
            if (first[indices[e]] >= 0 && data[e] > best) { best = data[e]; to = first[indices[e]]; }
        agg[i] = to >= 0 ? to : na++;
    }
    free(first);
    return na;
}

/* Weights between aggregates (diagonal included): P' W P.  cptr has na + 1
 * entries; cidx and cval need room for indptr[n] entries.  Returns the number
 * of non-zeros, or -1 on allocation failure. */
int64_t um_coarsen(const int64_t *indptr, const int32_t *indices, const float *data, int64_t n,
                   const int32_t *agg, int64_t na, int64_t *cptr, int32_t *cidx, float *cval) {
    int64_t *start = (int64_t *)calloc((size_t)na + 2, sizeof(int64_t));
    int32_t *member = (int32_t *)malloc(sizeof(int32_t) * (n > 0 ? n : 1));
    int64_t *slot = (int64_t *)malloc(sizeof(int64_t) * (na > 0 ? na : 1));
    int64_t nnz = -1;
    if (!start || !member || !slot) goto done;
    for (int64_t i = 0; i < n; i++) start[agg[i] + 2]++;
    for (int64_t p = 0; p < na; p++) start[p + 2] += start[p + 1];
    for (int64_t i = 0; i < n; i++) member[start[agg[i] + 1]++] = (int32_t)i;
    for (int64_t p = 0; p < na; p++) slot[p] = -1;
    nnz = 0;
    cptr[0] = 0;
    for (int64_t p = 0; p < na; p++) {
        const int64_t row = nnz;
        for (int64_t m = start[p]; m < start[p + 1]; m++)
            for (int64_t e = indptr[member[m]]; e < indptr[member[m] + 1]; e++) {
                const int32_t q = agg[indices[e]];
                if (slot[q] < row) { slot[q] = nnz; cidx[nnz] = q; cval[nnz++] = data[e]; }
                else cval[slot[q]] += data[e];
            }
        cptr[p + 1] = nnz;
    }
done:
    free(start); free(member); free(slot);
    return nnz;
}

typedef struct {
    const int64_t *indptr;
    const int32_t *indices;
    const float *data;
    int64_t n, n_chunks;
    int degree;
    float shift, scale; /* T_k((A - shift) * scale) */
    float *v[2];        /* n x UM_BLOCK; v[k % 2] receives degree k */
    int64_t *counters;
    barrier_t bar;
} cheb_ctx;

static void cheb_worker(void *vctx, int tid, int nthreads) {
    cheb_ctx *c = (cheb_ctx *)vctx;
    (void)tid;
    for (int k = 1; k <= c->degree; k++) {
        const float *RESTRICT x = c->v[(k - 1) % 2];
        float *RESTRICT y = c->v[k % 2];
        const float f = k == 1 ? c->scale : 2.0f * c->scale, old = k == 1 ? 0.0f : 1.0f;
        for (;;) {
            const int64_t ch = ATOMIC_FETCH_ADD(&c->counters[k - 1], 1);
            if (ch >= c->n_chunks) break;
            const int64_t hi = (ch + 1) * 1024 < c->n ? (ch + 1) * 1024 : c->n;
            for (int64_t i = ch * 1024; i < hi; i++) {
                float s[UM_BLOCK];
                for (int t = 0; t < UM_BLOCK; t++) s[t] = -c->shift * x[i * UM_BLOCK + t];
                for (int64_t e = c->indptr[i]; e < c->indptr[i + 1]; e++) {
                    const float w = c->data[e];
                    const float *xj = x + (int64_t)c->indices[e] * UM_BLOCK;
                    for (int t = 0; t < UM_BLOCK; t++) s[t] += w * xj[t];
                }
                float *yi = y + i * UM_BLOCK;
                /* for k == 1 y holds no valid data yet */
                if (k == 1) for (int t = 0; t < UM_BLOCK; t++) yi[t] = f * s[t];
                else for (int t = 0; t < UM_BLOCK; t++) yi[t] = f * s[t] - old * yi[t];
            }
        }
        if (nthreads > 1) barrier_wait(&c->bar);
    }
}

int um_chebyshev(const int64_t *indptr, const int32_t *indices, const float *data, int64_t n,
                 float shift, float scale, int degree, float *x, float *y, int n_threads) {
    cheb_ctx c;
    memset(&c, 0, sizeof(c));
    c.indptr = indptr; c.indices = indices; c.data = data; c.n = n; c.degree = degree;
    c.shift = shift; c.scale = scale; c.v[0] = x; c.v[1] = y;
    c.n_chunks = (n + 1023) / 1024;
    c.counters = (int64_t *)calloc((size_t)degree + 1, sizeof(int64_t));
    if (!c.counters) return -1;
    if (n_threads > c.n_chunks) n_threads = (int)c.n_chunks;
    n_threads = threads_available(n_threads);
    c.bar.n = n_threads;
    run_threads(cheb_worker, &c, n_threads);
    free(c.counters);
    return degree % 2;
}

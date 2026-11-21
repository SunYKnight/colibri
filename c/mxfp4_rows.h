/* mxfp4_rows.h -- MXFP4 rows for a caller that owns the parallel region, and for several activation rows.
 *
 * quant.h's matmul_mxfp4 opens a region per matrix and, for S activation rows, decodes a weight row S times while
 * the S rows of x (20 KB each at 5120 columns) pass through L1 once per weight row. Here a call computes output
 * rows [o0, o1) on the calling thread, so an engine can put every matrix of a layer's experts in one region, and
 * the kernel for several rows walks the columns in tiles: a tile of x is packed into L1 once and every weight
 * row of the chunk crosses it, each decoded once for all its rows. Packed, because rows of 5120 floats lie five
 * pages apart: the same columns of every row fall into the same L1 set, and more than eight rows evict each other.
 *
 * Every y[s][o] is the value matmul_mxfp4 writes, bit for bit: a group's four products are folded in the same
 * order, and the groups of a row are accumulated in ascending order into one accumulator per (o, s) with the same
 * fma, whatever the tiling. Only I % 32 == 0 on AVX2 has kernels here (mx4r_ok); else the caller keeps
 * matmul_mxfp4. Needs quant.h (mx4_scale, hsum256). */
#ifndef COLI_MXFP4_ROWS_H
#define COLI_MXFP4_ROWS_H

#include <stdint.h>
#include <string.h>

/* groups a column tile holds at most: 32 groups are 4 KB of decoded weights */
#define MX4R_TILE_MAX 32
/* Activation rows that cross the weights together, and the 32-column pieces of them a packed tile holds (16 KB):
 * more rows go in passes over the chunk, whose weights are in L2 by then. One Zen 3 core, 2304 x 5120, 32 rows:
 * 10.2 ms a matrix in passes of 16, 12.5 in one of 32 (tiles of 4 groups), 11.0 in passes of 8. */
#define MX4R_PASS 16
#define MX4R_XT 128

static inline int mx4r_ok(int I) {
#ifdef __AVX2__
    return I > 0 && I % 32 == 0;
#else
    (void)I;
    return 0;
#endif
}

/* the rows of one pass when S rows go in passes of at most MX4R_PASS, as even as they come */
static inline int mx4r_pass_rows(int S) {
    const int passes = (S + MX4R_PASS - 1) / MX4R_PASS;
    return passes > 1 ? (S + passes - 1) / passes : S;
}

/* Output rows a call takes. Several activation rows: 64, so a tile of x is packed once for 64 weight rows (16
 * rows, 2304 x 5120 on one core: 4.7 ms a matrix against 5.2 at 16 rows a call). One row: 32, 80 KB of gate
 * weights, short enough that a team taking calls from a shared counter ends together. */
#define MX4R_CHUNK 64
#define MX4R_CHUNK1 32
static inline int mx4r_chunk(int S) { return S > 1 ? MX4R_CHUNK : MX4R_CHUNK1; }

/* Floats of accumulator scratch a call of `rows` output rows and S activation rows needs (32-byte aligned);
 * MX4R_ACC_FLOATS holds any call of up to MX4R_CHUNK rows. */
static inline size_t mx4r_acc_floats(int rows, int S) { return (size_t)rows * (size_t)mx4r_pass_rows(S) * 8; }
#define MX4R_ACC_FLOATS (MX4R_CHUNK * MX4R_PASS * 8)

#ifdef __AVX2__
#include <immintrin.h>

/* One group's 32 weights as the four vectors matmul_mxfp4 multiplies: the doubled e2m1 values. */
static inline __attribute__((always_inline)) void mx4r_group(const uint8_t *w, __m256 v[4]) {
    const __m128i lut2 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i by = _mm_loadu_si128((const __m128i *)w);
    const __m128i lo = _mm_and_si128(by, m4), hi = _mm_and_si128(_mm_srli_epi16(by, 4), m4);
    const __m128i n0 = _mm_shuffle_epi8(lut2, _mm_unpacklo_epi8(lo, hi));
    const __m128i n1 = _mm_shuffle_epi8(lut2, _mm_unpackhi_epi8(lo, hi));
    v[0] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(n0));
    v[1] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(n0, 8)));
    v[2] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(n1));
    v[3] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(n1, 8)));
}

/* A group folded as matmul_mxfp4 folds it: the product order and the fma into the row's accumulator are the
 * contract that keeps the bits. */
static inline __attribute__((always_inline)) __m256 mx4r_fold(__m256 acc, const float *xg, const __m256 v[4],
                                                              __m256 scale) {
    __m256 ga = _mm256_mul_ps(_mm256_loadu_ps(xg), v[0]);
    ga = _mm256_fmadd_ps(_mm256_loadu_ps(xg + 8), v[1], ga);
    ga = _mm256_fmadd_ps(_mm256_loadu_ps(xg + 16), v[2], ga);
    ga = _mm256_fmadd_ps(_mm256_loadu_ps(xg + 24), v[3], ga);
    return _mm256_fmadd_ps(ga, scale, acc);
}

/* One activation row: y[o] for o in [o0, o1). `ahead` > 0 asks for the weights that many bytes ahead, within the
 * call's rows (past them another thread reads): a call taken from a shared counter starts where no stream was
 * running, and the hardware's stops at each 4 KB page. */
static inline void mx4r_rows1(float *y, const float *x, const uint8_t *q4, const uint8_t *e8s,
                              int I, int o0, int o1, int ahead) {
    const int rb = I / 2, ng = I / 32;
    const uint8_t *end = q4 + (int64_t)o1 * rb;
    for (int o = o0; o < o1; o++) {
        const uint8_t *w = q4 + (int64_t)o * rb;
        const uint8_t *scl = e8s + (int64_t)o * ng;
        __m256 acc = _mm256_setzero_ps();
        for (int g = 0; g < ng; g++) {
            __m256 v[4];
            if (ahead > 0 && !(g & 3) && w + g * 16 + ahead < end)
                _mm_prefetch((const char *)(w + g * 16 + ahead), _MM_HINT_T0);
            mx4r_group(w + g * 16, v);
            acc = mx4r_fold(acc, x + g * 32, v, _mm256_set1_ps(mx4_scale(scl[g]) * 0.5f));
        }
        y[o] = hsum256(acc);
    }
}

/* `gn` groups for nb <= 4 of the P activation rows of a packed tile (xt: the group's piece of row b at
 * xt[(g * P + b) * 32]) whose accumulators are a[0 .. nb): from the packed weights (w), or from a tile decoded
 * before (wt, w NULL) when more than four rows share it. */
static inline __attribute__((always_inline)) void mx4r_tile(const uint8_t *w, const float *wt, const float *sc,
                                                            int gn, const float *xt, int P, float *a, int nb) {
    __m256 acc[4];
    for (int b = 0; b < nb; b++) acc[b] = _mm256_load_ps(a + 8 * b);
    for (int g = 0; g < gn; g++) {
        __m256 v[4];
        if (w) {
            mx4r_group(w + g * 16, v);
        } else {
            for (int k = 0; k < 4; k++) v[k] = _mm256_load_ps(wt + g * 32 + 8 * k);
        }
        const __m256 scale = _mm256_broadcast_ss(sc + g);
        for (int b = 0; b < nb; b++) acc[b] = mx4r_fold(acc[b], xt + ((size_t)g * P + b) * 32, v, scale);
    }
    for (int b = 0; b < nb; b++) _mm256_store_ps(a + 8 * b, acc[b]);
}

/* nb as a constant in each call, so the row loops unroll into registers */
static inline __attribute__((always_inline)) void mx4r_tile_nb(const uint8_t *w, const float *wt, const float *sc,
                                                               int gn, const float *xt, int P, float *a, int nb) {
    switch (nb) {
    case 1: mx4r_tile(w, wt, sc, gn, xt, P, a, 1); break;
    case 2: mx4r_tile(w, wt, sc, gn, xt, P, a, 2); break;
    case 3: mx4r_tile(w, wt, sc, gn, xt, P, a, 3); break;
    default: mx4r_tile(w, wt, sc, gn, xt, P, a, 4); break;
    }
}

/* P <= MX4R_PASS activation rows x[s]: y[s][o] for o in [o0, o1). The columns go in tiles of at most
 * MX4R_TILE_MAX groups, MX4R_XT pieces of activations each; within a tile every weight row of the chunk is
 * decoded once and folded into its P accumulators (acc: (o1 - o0) * P * 8 floats, 32-byte aligned). */
static inline void mx4r_pass(float *const *y, const float *const *x, const uint8_t *q4, const uint8_t *e8s,
                             int P, int I, int o0, int o1, float *acc) {
    const int rb = I / 2, ng = I / 32, n = o1 - o0;
    int tg = MX4R_XT / P;
    if (tg > MX4R_TILE_MAX) tg = MX4R_TILE_MAX;
    float xt[MX4R_XT * 32] __attribute__((aligned(32)));
    float wt[MX4R_TILE_MAX * 32] __attribute__((aligned(32)));
    float sc[MX4R_TILE_MAX];
    memset(acc, 0, (size_t)n * P * 8 * sizeof(float));
    /* the chunk's rows are n streams 16 * tg bytes at a time, more than the hardware follows: each piece is
     * asked for one pass over the chunk ahead */
    for (int r = 0; r < n; r++) {
        const uint8_t *w = q4 + (int64_t)(o0 + r) * rb;
        for (int b = 0; b < tg * 16; b += 64) _mm_prefetch((const char *)(w + b), _MM_HINT_T0);
    }
    for (int g0 = 0; g0 < ng; g0 += tg) {
        const int gn = ng - g0 < tg ? ng - g0 : tg;
        for (int g = 0; g < gn; g++)
            for (int s = 0; s < P; s++) memcpy(xt + ((size_t)g * P + s) * 32, x[s] + (g0 + g) * 32, 32 * sizeof(float));
        for (int r = 0; r < n; r++) {
            const uint8_t *w = q4 + (int64_t)(o0 + r) * rb + g0 * 16;
            const uint8_t *scl = e8s + (int64_t)(o0 + r) * ng + g0;
            float *a = acc + (size_t)r * P * 8;
            if (g0 + gn < ng)
                for (int b = 0; b < tg * 16; b += 64) _mm_prefetch((const char *)(w + gn * 16 + b), _MM_HINT_T0);
            for (int g = 0; g < gn; g++) sc[g] = mx4_scale(scl[g]) * 0.5f;
            if (P <= 4) {
                mx4r_tile_nb(w, NULL, sc, gn, xt, P, a, P);
            } else {
                for (int g = 0; g < gn; g++) {
                    __m256 v[4];
                    mx4r_group(w + g * 16, v);
                    for (int k = 0; k < 4; k++) _mm256_store_ps(wt + g * 32 + 8 * k, v[k]);
                }
                for (int s = 0; s < P; s += 4)
                    mx4r_tile_nb(NULL, wt, sc, gn, xt + s * 32, P, a + 8 * s, P - s < 4 ? P - s : 4);
            }
        }
    }
    for (int r = 0; r < n; r++)
        for (int s = 0; s < P; s++) y[s][o0 + r] = hsum256(_mm256_load_ps(acc + ((size_t)r * P + s) * 8));
}

/* S >= 2 activation rows: y[s][o] for o in [o0, o1), mx4r_pass_rows(S) rows a pass
 * (acc: mx4r_acc_floats(o1 - o0, S), 32-byte aligned). */
static inline void mx4r_rows_tiled(float *const *y, const float *const *x, const uint8_t *q4, const uint8_t *e8s,
                                   int S, int I, int o0, int o1, float *acc) {
    const int per = mx4r_pass_rows(S);
    for (int s = 0; s < S; s += per) mx4r_pass(y + s, x + s, q4, e8s, S - s < per ? S - s : per, I, o0, o1, acc);
}
#endif /* __AVX2__ */

/* y[s][o] = x[s] . W[o] for o in [o0, o1) and s < S, on the calling thread; mx4r_ok(I) must hold. `acc` as
 * mx4r_rows_tiled wants it (unused for S == 1), `ahead` as mx4r_rows1 (S == 1 only). */
static inline void mx4r_rows(float *const *y, const float *const *x, const uint8_t *q4, const uint8_t *e8s,
                             int S, int I, int o0, int o1, float *acc, int ahead) {
#ifdef __AVX2__
    if (S == 1) mx4r_rows1(y[0], x[0], q4, e8s, I, o0, o1, ahead);
    else mx4r_rows_tiled(y, x, q4, e8s, S, I, o0, o1, acc);
#else
    (void)y; (void)x; (void)q4; (void)e8s; (void)S; (void)I; (void)o0; (void)o1; (void)acc; (void)ahead;
#endif
}

#endif /* COLI_MXFP4_ROWS_H */

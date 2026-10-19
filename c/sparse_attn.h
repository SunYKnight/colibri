/* sparse_attn.h -- the kernel DeepSeek V4.1 Flash reads attention with.
 *
 * One query head against a LIST of positions rather than a prefix: the window's
 * ring slots plus whatever the DSA indexer kept, concatenated. A slot the query
 * cannot reach is -1 and scores -INFINITY, which is why the list is passed
 * instead of a length. The model is MQA, so every head reads the same kv rows;
 * `kv` is one row per position, `hd` wide.
 *
 * Two passes over those rows, both of them FMA loops: scores, then the weighted
 * sum. Four accumulators in the dot because a single dependent FMA chain runs at
 * the latency of the unit and not its throughput, and the rows are 512 wide on
 * the released checkpoint -- long enough for the difference to be the whole cost.
 *
 * Numerics: the vector path folds the dot into four partial sums where the
 * scalar path keeps one, and its multiply-adds are fused where the scalar ones
 * round twice. So the two agree to fp32 accumulation and not bit for bit -- the
 * same relationship mv8 already has with its own scalar fallback. Nothing else
 * differs: the exponentials, the sink and the final division are the same
 * operations in the same order, and the division stays a division so that it
 * rounds the way the scalar one does. tests/test_sparse_attn.c holds the two
 * against each other across widths, including the ones with a tail.
 *
 * Header-only, all static, no dependency beyond immintrin -- the quant.h and
 * fused_simd.h convention.
 */
#ifndef COLI_SPARSE_ATTN_H
#define COLI_SPARSE_ATTN_H

#include <math.h>
#include <stddef.h>

#if defined(__AVX2__)
#include <immintrin.h>

/* named apart from quant.h's hsum256: this header stands alone */
static inline float coli_sa_hsum(__m256 v) {
    __m128 low = _mm256_castps256_ps128(v);
    __m128 high = _mm256_extractf128_ps(v, 1);
    low = _mm_add_ps(low, high);
    low = _mm_add_ps(low, _mm_movehl_ps(low, low));
    low = _mm_add_ss(low, _mm_shuffle_ps(low, low, 0x55));
    return _mm_cvtss_f32(low);
}
#elif defined(__aarch64__)
#include <arm_neon.h>
#define COLI_SPARSE_ATTN_NEON 1
#endif

/* The reading of the kernel, one multiply at a time. Kept as the numerical oracle
 * and for targets without AVX2 or ARM NEON. */
static inline void coli_sparse_attend_scalar(float *out, const float *q, const float *kv,
                                             const int *idx, int count, int hd,
                                             float sink, float scale, float *score) {
    float best = -1e30f;
    for (int j = 0; j < count; j++) {
        if (idx[j] < 0) { score[j] = -INFINITY; continue; }
        const float *k = kv + (size_t)idx[j] * hd;
        float dot = 0.0f;
        for (int i = 0; i < hd; i++) dot += q[i] * k[i];
        score[j] = dot * scale;
        if (score[j] > best) best = score[j];
    }
    float denom = expf(sink - best);
    for (int i = 0; i < hd; i++) out[i] = 0.0f;
    for (int j = 0; j < count; j++) {
        if (!(score[j] > -INFINITY)) continue;
        float weight = expf(score[j] - best);
        denom += weight;
        const float *k = kv + (size_t)idx[j] * hd;
        for (int i = 0; i < hd; i++) out[i] += weight * k[i];
    }
    for (int i = 0; i < hd; i++) out[i] /= denom;
}

/* Rows below `rows0` come from kv0 and the rest from kv1, so a window and a compressed cache can be
 * read in place instead of being copied into one array every step. */
static inline void coli_sparse_attend_split(float *out, const float *q, const float *kv0, int rows0,
                                            const float *kv1, const int *idx, int count, int hd,
                                            float sink, float scale, float *score) {
#define COLI_SA_ROW(r) ((r) < rows0 ? kv0 + (size_t)(r) * hd : kv1 + (size_t)((r) - rows0) * hd)
#if !defined(__AVX2__) && !defined(COLI_SPARSE_ATTN_NEON)
    float best = -1e30f;
    for (int j = 0; j < count; j++) {
        if (idx[j] < 0) { score[j] = -INFINITY; continue; }
        const float *k = COLI_SA_ROW(idx[j]);
        float dot = 0.0f;
        for (int i = 0; i < hd; i++) dot += q[i] * k[i];
        score[j] = dot * scale;
        if (score[j] > best) best = score[j];
    }
    float denom = expf(sink - best);
    for (int i = 0; i < hd; i++) out[i] = 0.0f;
    for (int j = 0; j < count; j++) {
        if (!(score[j] > -INFINITY)) continue;
        float weight = expf(score[j] - best);
        denom += weight;
        const float *k = COLI_SA_ROW(idx[j]);
        for (int i = 0; i < hd; i++) out[i] += weight * k[i];
    }
    for (int i = 0; i < hd; i++) out[i] /= denom;
#elif defined(__AVX2__)
    float best = -1e30f;
    for (int j = 0; j < count; j++) {
        if (idx[j] < 0) { score[j] = -INFINITY; continue; }
        const float *k = COLI_SA_ROW(idx[j]);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 32 <= hd; i += 32) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i),      _mm256_loadu_ps(k + i),      a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 8),  _mm256_loadu_ps(k + i + 8),  a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 16), _mm256_loadu_ps(k + i + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 24), _mm256_loadu_ps(k + i + 24), a3);
        }
        for (; i + 8 <= hd; i += 8)
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), _mm256_loadu_ps(k + i), a0);
        float dot = coli_sa_hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        for (; i < hd; i++) dot += q[i] * k[i];
        score[j] = dot * scale;
        if (score[j] > best) best = score[j];
    }
    float denom = expf(sink - best);
    int i = 0;
    for (; i + 8 <= hd; i += 8) _mm256_storeu_ps(out + i, _mm256_setzero_ps());
    for (; i < hd; i++) out[i] = 0.0f;
    for (int j = 0; j < count; j++) {
        if (!(score[j] > -INFINITY)) continue;
        float weight = expf(score[j] - best);
        denom += weight;
        const float *k = COLI_SA_ROW(idx[j]);
        __m256 w = _mm256_set1_ps(weight);
        i = 0;
        for (; i + 8 <= hd; i += 8)
            _mm256_storeu_ps(out + i, _mm256_fmadd_ps(w, _mm256_loadu_ps(k + i),
                                                      _mm256_loadu_ps(out + i)));
        for (; i < hd; i++) out[i] += weight * k[i];
    }
    __m256 d = _mm256_set1_ps(denom);
    i = 0;
    for (; i + 8 <= hd; i += 8)
        _mm256_storeu_ps(out + i, _mm256_div_ps(_mm256_loadu_ps(out + i), d));
    for (; i < hd; i++) out[i] /= denom;
#else
    float best = -1e30f;
    for (int j = 0; j < count; j++) {
        if (idx[j] < 0) { score[j] = -INFINITY; continue; }
        const float *k = COLI_SA_ROW(idx[j]);
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        int i = 0;
        for (; i + 16 <= hd; i += 16) {
            a0 = vfmaq_f32(a0, vld1q_f32(q + i),      vld1q_f32(k + i));
            a1 = vfmaq_f32(a1, vld1q_f32(q + i + 4),  vld1q_f32(k + i + 4));
            a2 = vfmaq_f32(a2, vld1q_f32(q + i + 8),  vld1q_f32(k + i + 8));
            a3 = vfmaq_f32(a3, vld1q_f32(q + i + 12), vld1q_f32(k + i + 12));
        }
        float dot = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        for (; i < hd; i++) dot += q[i] * k[i];
        score[j] = dot * scale;
        if (score[j] > best) best = score[j];
    }
    float denom = expf(sink - best);
    int i = 0;
    for (; i + 4 <= hd; i += 4) vst1q_f32(out + i, vdupq_n_f32(0.0f));
    for (; i < hd; i++) out[i] = 0.0f;
    for (int j = 0; j < count; j++) {
        if (!(score[j] > -INFINITY)) continue;
        float weight = expf(score[j] - best);
        denom += weight;
        const float *k = COLI_SA_ROW(idx[j]);
        float32x4_t w = vdupq_n_f32(weight);
        i = 0;
        for (; i + 4 <= hd; i += 4)
            vst1q_f32(out + i, vfmaq_f32(vld1q_f32(out + i), w, vld1q_f32(k + i)));
        for (; i < hd; i++) out[i] += weight * k[i];
    }
    float32x4_t d = vdupq_n_f32(denom);
    i = 0;
    for (; i + 4 <= hd; i += 4)
        vst1q_f32(out + i, vdivq_f32(vld1q_f32(out + i), d));
    for (; i < hd; i++) out[i] /= denom;
#endif
#undef COLI_SA_ROW
}

static inline void coli_sparse_attend(float *out, const float *q, const float *kv,
                                      const int *idx, int count, int hd,
                                      float sink, float scale, float *score) {
    coli_sparse_attend_split(out, q, kv, 0x7fffffff, kv, idx, count, hd, sink, scale, score);
}

/* coli_sparse_attend_split for heads [h0, h1) at once, key-major: each kv row is read once for all of them instead
 * of once per head. MQA makes every head read the same rows, so per-head calls re-streamed the whole list from L3
 * `h1 - h0` times. Each head's scores, exponentials and running sums are the same operations in the same order as
 * coli_sparse_attend_split, so the result is identical bit for bit. q/out are [H][hd], sinks [H]; score holds
 * (h1 - h0) * count floats. */
static inline void coli_sparse_attend_heads(float *out, const float *q, const float *kv0, int rows0,
                                            const float *kv1, const int *idx, int count, int hd,
                                            const float *sinks, float scale, float *score, int h0, int h1) {
#if !defined(__AVX2__)
    for (int h = h0; h < h1; h++)
        coli_sparse_attend_split(out + (size_t)h * hd, q + (size_t)h * hd, kv0, rows0, kv1, idx, count, hd,
                                 sinks[h], scale, score + (size_t)(h - h0) * count);
#else
#define COLI_SA_ROW(r) ((r) < rows0 ? kv0 + (size_t)(r) * hd : kv1 + (size_t)((r) - rows0) * hd)
    enum { HB = 4 };
    for (int hb = h0; hb < h1; hb += HB) {
        int nh = h1 - hb < HB ? h1 - hb : HB;
        float best[HB], denom[HB];
        for (int b = 0; b < nh; b++) best[b] = -1e30f;
        for (int j = 0; j < count; j++) {
            if (idx[j] < 0) {
                for (int b = 0; b < nh; b++) score[(size_t)(hb - h0 + b) * count + j] = -INFINITY;
                continue;
            }
            const float *k = COLI_SA_ROW(idx[j]);
            for (int b = 0; b < nh; b++) {
                const float *qh = q + (size_t)(hb + b) * hd;
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                int i = 0;
                for (; i + 32 <= hd; i += 32) {
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + i),      _mm256_loadu_ps(k + i),      a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + i + 8),  _mm256_loadu_ps(k + i + 8),  a1);
                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + i + 16), _mm256_loadu_ps(k + i + 16), a2);
                    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + i + 24), _mm256_loadu_ps(k + i + 24), a3);
                }
                for (; i + 8 <= hd; i += 8)
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + i), _mm256_loadu_ps(k + i), a0);
                float dot = coli_sa_hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
                for (; i < hd; i++) dot += qh[i] * k[i];
                float sc = dot * scale;
                score[(size_t)(hb - h0 + b) * count + j] = sc;
                if (sc > best[b]) best[b] = sc;
            }
        }
        for (int b = 0; b < nh; b++) {
            float *o = out + (size_t)(hb + b) * hd;
            denom[b] = expf(sinks[hb + b] - best[b]);
            int i = 0;
            for (; i + 8 <= hd; i += 8) _mm256_storeu_ps(o + i, _mm256_setzero_ps());
            for (; i < hd; i++) o[i] = 0.0f;
        }
        for (int j = 0; j < count; j++) {
            if (idx[j] < 0) continue;
            const float *k = COLI_SA_ROW(idx[j]);
            for (int b = 0; b < nh; b++) {
                float sc = score[(size_t)(hb - h0 + b) * count + j];
                if (!(sc > -INFINITY)) continue;
                float weight = expf(sc - best[b]);
                denom[b] += weight;
                float *o = out + (size_t)(hb + b) * hd;
                __m256 w = _mm256_set1_ps(weight);
                int i = 0;
                for (; i + 8 <= hd; i += 8)
                    _mm256_storeu_ps(o + i, _mm256_fmadd_ps(w, _mm256_loadu_ps(k + i), _mm256_loadu_ps(o + i)));
                for (; i < hd; i++) o[i] += weight * k[i];
            }
        }
        for (int b = 0; b < nh; b++) {
            float *o = out + (size_t)(hb + b) * hd;
            __m256 d = _mm256_set1_ps(denom[b]);
            int i = 0;
            for (; i + 8 <= hd; i += 8) _mm256_storeu_ps(o + i, _mm256_div_ps(_mm256_loadu_ps(o + i), d));
            for (; i < hd; i++) o[i] /= denom[b];
        }
    }
#undef COLI_SA_ROW
#endif
}

#endif /* COLI_SPARSE_ATTN_H */

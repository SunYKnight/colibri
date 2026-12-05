/* ernie55.c — Baidu ERNIE 5.5 Flash (`ernie5_5_moe`) on the CPU.
 *
 * ERNIE 5.5 is a DeepSeek-V4 hybrid, so what it shares with deepseek_v41.c (the safetensors reader, the FP8 trunk
 * read as the checkpoint stores it, the MXFP4 experts streamed into an LRU of slots and multiplied by quant.h's
 * matmul_mxfp4, the window ring and the compressor of the HCA layers, the indexer's top-k, mHC's Sinkhorn) is
 * that engine's code. What differs is ERNIE's, and docs/ernie55-port-notes.md lists it:
 *
 *   HCA layers     q-LoRA MQA with a 512-wide K=V head, per-head query RMS, a sliding window and every
 *                  compressed latent (ratio 128, with APE); one YaRN table at compress_rope_theta; a sigmoid
 *                  output gate from the q latent; VHA's head mix, folded at load
 *   DSA layers     absorbed MLA over the indexer's top-k plus the window, plain RoPE at rope_theta; the indexer
 *                  keys come from the raw hidden through a LayerNorm with bias and NEOX RoPE on their head
 *   mHC            the pre-norm factor 1/(sqrt(mean)+eps), the current site's pre, a learned head at the end
 *   latent MoE     two sigmoid routers summed, bias picks only, a learnable scale per expert, experts in a
 *                  2048-wide latent space between fc1 and latent_norm + fc2; situ activations everywhere
 *   lm_head        multimax on the fp32 logits
 *
 * The reference this engine is held to is tools/ernie55_ref.py (torch, CPU), itself checked against llama.cpp.
 *
 * Not here yet: the DSpark draft head (model.mtp.*: skipped at load), the Vulkan and CUDA paths (a VK=1 or
 * CUDA build runs this on the CPU and says so), the tokenizer and chat template, and the serve protocol. The
 * engine takes token ids, as the reference does.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <errno.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "cpu_check.h"   /* the processor runs what this build assumes, or it says so */
#include "cli_args.h"
#include "compat.h"
#include "json.h"
#include "st.h"
#include "quant.h"
#include "sparse_attn.h"
#include "omp_tune.h"
#include "hyper_connections.h"
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define E55_MAX_LAYERS 128
#define E55_MAX_HC 8
#define E55_MAX_MIX ((2 + E55_MAX_HC) * E55_MAX_HC)
#define MOE_TOPK_MAX 64

/* ---------------------------------------------------------------- config ---- */

typedef struct {
    int vocab, dim, n_layers, window, max_positions;
    /* HCA attention */
    int n_heads, head_dim, rope_dim, q_lora, o_lora, o_groups;
    int compress_ratio[E55_MAX_LAYERS];   /* <= 0 marks a DSA layer (config.py is_dsa_layer) */
    float compress_rope_theta, rope_theta, rope_factor;
    int hca_yarn, original_seq_len, beta_fast, beta_slow;
    /* DSA attention and its indexer */
    int mla_heads, mla_q_lora, mla_kv_lora, mla_nope, mla_rope, mla_v;
    int index_n_heads, index_head_dim, index_topk;
    /* FFN */
    int inter, first_dense, moe_inter, moe_latent, latent_norm;
    int n_routed, n_activated, n_shared, norm_topk_prob;
    float situ_beta, situ_lbeta, norm_eps;
    /* mHC */
    int hc_mult, hc_iters;
    float hc_eps;
} Cfg;

static double jnum(jval *o, const char *key, double fallback) {
    jval *v = o ? json_get(o, key) : NULL;
    return (v && v->t == J_NUM) ? v->num : fallback;
}

static int jints(jval *o, const char *key, int *out, int cap) {
    jval *v = o ? json_get(o, key) : NULL;
    if (!v || v->t != J_ARR) return 0;
    int n = v->len < cap ? v->len : cap;
    for (int i = 0; i < n; i++) out[i] = (int)v->kids[i]->num;
    return n;
}

static void cfg_die(const char *what) { fprintf(stderr, "[cfg] %s\n", what); exit(1); }

static void cfg_load(Cfg *c, const char *snap) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/config.json", snap);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[cfg] %s: %s\n", path, strerror(errno)); exit(1); }
    fseek(f, 0, SEEK_END); long size = ftell(f); fseek(f, 0, SEEK_SET);
    char *text = malloc((size_t)size + 1);
    if (!text || fread(text, 1, (size_t)size, f) != (size_t)size) {
        fprintf(stderr, "[cfg] short read on %s\n", path); exit(1); }
    text[size] = 0; fclose(f);
    char *arena = NULL;
    jval *t = json_parse(text, &arena);
    if (!t) { fprintf(stderr, "[cfg] %s is not valid JSON\n", path); exit(1); }

    memset(c, 0, sizeof(*c));
    c->vocab       = (int)jnum(t, "vocab_size", 0);
    c->dim         = (int)jnum(t, "hidden_size", 0);
    c->n_layers    = (int)jnum(t, "num_hidden_layers", 0);
    c->window      = (int)jnum(t, "sliding_window", 128);
    c->max_positions = (int)jnum(t, "max_position_embeddings", 4096);
    c->n_heads     = (int)jnum(t, "num_attention_heads", 0);
    c->head_dim    = (int)jnum(t, "head_dim", 0);
    c->rope_dim    = (int)jnum(t, "qk_rope_head_dim", 0);
    c->q_lora      = (int)jnum(t, "q_lora_rank", 0);
    c->o_lora      = (int)jnum(t, "o_lora_rank", 0);
    c->o_groups    = (int)jnum(t, "o_groups", 1);
    c->compress_rope_theta = (float)jnum(t, "compress_rope_theta", 160000.0);
    c->rope_theta  = (float)jnum(t, "rope_theta", 10000.0);
    c->mla_heads   = (int)jnum(t, "hybrid_mla_num_attention_heads", c->n_heads);
    c->mla_q_lora  = (int)jnum(t, "hybrid_mla_q_lora_rank", c->q_lora);
    c->mla_kv_lora = (int)jnum(t, "hybrid_mla_kv_lora_rank", 0);
    c->mla_nope    = (int)jnum(t, "hybrid_mla_qk_nope_head_dim", 0);
    c->mla_rope    = (int)jnum(t, "hybrid_mla_qk_rope_head_dim", 0);
    c->mla_v       = (int)jnum(t, "hybrid_mla_v_head_dim", 0);
    c->index_n_heads  = (int)jnum(t, "index_n_heads", 0);
    c->index_head_dim = (int)jnum(t, "index_head_dim", 0);
    c->index_topk  = (int)jnum(t, "index_topk", 0);
    c->inter       = (int)jnum(t, "intermediate_size", 0);
    c->first_dense = (int)jnum(t, "first_k_dense_replace", 0);
    c->moe_inter   = (int)jnum(t, "moe_intermediate_size", 0);
    c->moe_latent  = (int)jnum(t, "moe_latent_size", 0);
    c->latent_norm = (int)jnum(t, "latent_moe_use_norm", 1);
    c->n_routed    = (int)jnum(t, "n_routed_experts", 0);
    c->n_activated = (int)jnum(t, "num_experts_per_tok", 0);
    c->n_shared    = (int)jnum(t, "n_shared_experts", 1);
    c->norm_topk_prob = (int)jnum(t, "norm_topk_prob", 1);
    c->situ_beta   = (float)jnum(t, "activation_situ_beta", 4.0);
    c->situ_lbeta  = (float)jnum(t, "activation_situ_linear_beta", 25.0);
    c->norm_eps    = (float)jnum(t, "rms_norm_eps", 1e-6);
    c->hc_mult     = (int)jnum(t, "hc_mult", 1);
    c->hc_iters    = (int)jnum(t, "hc_sinkhorn_iters", 20);
    c->hc_eps      = (float)jnum(t, "hc_eps", 1e-6);
    /* YaRN is the HCA layers' only (ernie55_ref.py: one table at compress_rope_theta, always on, magnitude
     * scaling off); without rope_scaling, or with hca_rope_type other than yarn, that table is plain RoPE */
    jval *scaling = json_get(t, "rope_scaling");
    jval *hca_type = json_get(t, "hca_rope_type");
    int yarn_named = !hca_type || hca_type->t != J_STR || !strcmp(hca_type->str, "yarn");
    c->rope_factor = 1.0f;
    if (scaling && scaling->t == J_OBJ && yarn_named) {
        c->hca_yarn = 1;
        c->rope_factor = (float)jnum(scaling, "factor", 1.0);
        c->beta_fast = (int)jnum(scaling, "beta_fast", 32);
        c->beta_slow = (int)jnum(scaling, "beta_slow", 1);
        c->original_seq_len = (int)jnum(scaling, "original_max_position_embeddings", 0);
    }
    /* CTX caps the context and every buffer sized from it (the rope tables, the DSA caches). */
    const char *ctx_env = getenv("CTX");
    if (ctx_env && *ctx_env) {
        int ctx = atoi(ctx_env);
        if (ctx >= 2 && ctx < c->max_positions) c->max_positions = ctx;
        else if (ctx >= 2)
            fprintf(stderr, "[ernie55] CTX=%d is at or above the checkpoint's own ceiling of %d positions; "
                            "keeping the ceiling\n", ctx, c->max_positions);
        else fprintf(stderr, "[ernie55] CTX=%d is below the 2-position minimum; ignored\n", ctx);
    }

    if (c->n_layers < 1 || c->n_layers > E55_MAX_LAYERS) cfg_die("num_hidden_layers out of range");
    int nr = jints(t, "compress_ratios", c->compress_ratio, E55_MAX_LAYERS);
    if (nr < c->n_layers) cfg_die("compress_ratios has fewer entries than layers");
    if (c->hc_mult < 1 || c->hc_mult > E55_MAX_HC) cfg_die("hc_mult out of range");
    if (c->dim < 1 || c->vocab < 1 || c->window < 1) cfg_die("hidden_size, vocab_size or sliding_window missing");
    if (c->rope_dim < 0 || (c->rope_dim & 1) || c->rope_dim > c->head_dim)
        cfg_die("qk_rope_head_dim does not fit head_dim in pairs");
    if (c->o_groups < 1 || (c->n_heads * c->head_dim) % c->o_groups)
        cfg_die("o_groups does not divide the flattened attention heads");
    if ((c->mla_rope & 1) || c->mla_rope > c->index_head_dim)
        cfg_die("hybrid_mla_qk_rope_head_dim does not fit index_head_dim in pairs");
    if (c->n_activated < 1 || c->n_activated > MOE_TOPK_MAX || c->n_activated > c->n_routed)
        cfg_die("num_experts_per_tok out of range");
    if (c->moe_latent % 32 || c->moe_inter % 32)
        cfg_die("moe_latent_size and moe_intermediate_size must be multiples of 32");
    for (int i = 0; i < c->n_layers; i++)
        if (c->compress_ratio[i] == 1) cfg_die("compress ratio 1 is not an ERNIE 5.5 layer kind");
    json_free(t); free(arena); free(text);
}

/* ------------------------------------------------------- weights in RAM ---- */

static void *xmalloc(size_t bytes, const char *what) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) { fprintf(stderr, "OOM allocating %s (%zu bytes)\n", what, bytes); exit(1); }
    return p;
}
static void *xcalloc(size_t count, size_t size, const char *what) {
    void *p = calloc(count ? count : 1, size ? size : 1);
    if (!p) { fprintf(stderr, "OOM allocating %s (%zu x %zu bytes)\n", what, count, size); exit(1); }
    return p;
}

static double now_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* A dense matrix in the checkpoint's own format, decoded as it multiplies: e4m3 with one fp32 scale per bo x bi
 * block (128 x 128 in the release; the block is read off the scale tensor's shape), bf16, or f32. */
enum { WM_BF16, WM_F32, WM_FP8 };
typedef struct {
    void *w;
    float *s;            /* FP8: [ceil(O/bo), si] */
    int fmt, O, I, bo, bi, si;
} WM;
typedef struct { float *w; int64_t n; } WF;

static void tensor_shape_check(const st_tensor *t, const char *name, int O, int I) {
    if (t->rank != 2 || t->shape[0] != O || t->shape[1] != I) {
        fprintf(stderr, "%s: shape [", name);
        for (int i = 0; i < t->rank; i++) fprintf(stderr, "%s%lld", i ? ", " : "", (long long)t->shape[i]);
        fprintf(stderr, "], expected [%d, %d]\n", O, I);
        exit(1);
    }
}

/* The block side that cuts `n` into exactly `blocks` pieces, the last possibly short. */
static int block_side(int n, int blocks) {
    int side = blocks > 0 ? (n + blocks - 1) / blocks : 0;
    return side > 0 && (n + side - 1) / side == blocks ? side : 0;
}

/* `name` is the full tensor name; its scale is `name` + "_scale_inv" whether or not it ends in ".weight"
 * (`linear_o_group_proj` has no suffix: its scale is `linear_o_group_proj_scale_inv`). */
static void wm_load(shards *S, WM *w, const char *name, int O, int I) {
    st_tensor *t = st_find(S, name);
    if (!t) st_die_missing(S, name);
    tensor_shape_check(t, name, O, I);
    memset(w, 0, sizeof(*w));
    w->O = O; w->I = I;
    const int64_t n = (int64_t)O * I;
    if (t->dtype == 4) {
        char scale_name[512];
        snprintf(scale_name, sizeof(scale_name), "%s_scale_inv", name);
        st_tensor *st = st_find(S, scale_name);
        if (!st) st_die_missing(S, scale_name);
        int so = st->rank == 2 ? (int)st->shape[0] : 0, si = st->rank == 2 ? (int)st->shape[1] : 0;
        w->bo = block_side(O, so); w->bi = block_side(I, si); w->si = si;
        if (!w->bo || !w->bi) {
            fprintf(stderr, "%s: a [%d, %d] scale grid does not block a [%d, %d] matrix\n", scale_name, so, si, O, I);
            exit(1);
        }
        w->fmt = WM_FP8;
        w->w = xmalloc((size_t)n, name);
        st_read_raw_cap(S, name, w->w, n, 0);
        w->s = xmalloc((size_t)so * si * sizeof(float), scale_name);
        st_read_scale_f32(S, scale_name, w->s, (int64_t)so * si, 0);
    } else if (t->dtype == 0) {
        w->fmt = WM_BF16;
        w->w = xmalloc((size_t)n * 2, name);
        st_read_raw_cap(S, name, w->w, n * 2, 0);
    } else if (t->dtype == 1 || t->dtype == 2) {
        w->fmt = WM_F32;
        w->w = xmalloc((size_t)n * sizeof(float), name);
        st_read_f32_cap(S, name, w->w, n, 0);
    } else {
        fprintf(stderr, "%s: dtype %s is not a dense matrix format this engine reads\n", name, st_dtype_name(t->dtype));
        exit(1);
    }
}

static void wf_load(shards *S, WF *w, const char *name, int64_t n) {
    w->n = n;
    w->w = xmalloc((size_t)n * sizeof(float), name);
    if (st_read_f32_cap(S, name, w->w, n, 0) != n) {
        fprintf(stderr, "%s: expected %lld floats\n", name, (long long)n); exit(1); }
}

#define WM_CHUNK 256
#define MV_ROWS_MAX 32

/* Columns [c0, c0 + len) of row o as f32: a pointer into the matrix itself for f32, else decoded into buf.
 * The FP8 block scale is not applied here (wm_rows applies it per block). */
static const float *wm_decode(const WM *w, int o, int c0, int len, float *buf) {
    const size_t at = (size_t)o * w->I + c0;
    if (w->fmt == WM_F32) return (const float *)w->w + at;
    int i = 0;
    if (w->fmt == WM_BF16) {
        const uint16_t *src = (const uint16_t *)w->w + at;
#if defined(__AVX2__)
        for (; i + 8 <= len; i += 8) _mm256_storeu_ps(buf + i, bf16_decode8(src + i));
#endif
        for (; i < len; i++) buf[i] = bf16_to_f32(src[i]);
    } else {
        const uint8_t *src = (const uint8_t *)w->w + at;
#if defined(__AVX2__)
        for (; i + 8 <= len; i += 8) _mm256_storeu_ps(buf + i, e4m3_decode8(src + i));
#endif
        for (; i < len; i++) buf[i] = e4m3_decode(src[i]);
    }
    return buf;
}

static inline float dotf(const float *a, const float *b, int n) {
    int i = 0;
    float sum = 0.0f;
#if defined(__AVX2__)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), a1);
    }
    for (; i + 8 <= n; i += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), a0);
    sum = hsum256(_mm256_add_ps(a0, a1));
#endif
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

/* y[p][o - r0] = W[o] . x[p] for rows o in [r0, r0 + nr) and n positions; x and y strided. A block of
 * positions crosses each decoded weight chunk, so the matrix is read once per block and not per position.
 * Never called from inside a parallel region: it opens its own. */
static void wm_rows(float *y, int ystride, const WM *w, int r0, int nr, const float *x, int xstride, int n) {
    const int I = w->I, tile = w->fmt == WM_FP8 ? w->bi : I;
    for (int p0 = 0; p0 < n; p0 += MV_ROWS_MAX) {
        const int np = n - p0 < MV_ROWS_MAX ? n - p0 : MV_ROWS_MAX;
        const int64_t work = (int64_t)nr * I * np;
        #pragma omp parallel for schedule(static) if (work > 65536)
        for (int o = r0; o < r0 + nr; o++) {
            float sum[MV_ROWS_MAX], part[MV_ROWS_MAX], buf[WM_CHUNK];
            for (int r = 0; r < np; r++) sum[r] = 0.0f;
            for (int t0 = 0; t0 < I; t0 += tile) {
                const int t1 = t0 + tile < I ? t0 + tile : I;
                for (int r = 0; r < np; r++) part[r] = 0.0f;
                for (int c0 = t0; c0 < t1; c0 += WM_CHUNK) {
                    const int len = t1 - c0 < WM_CHUNK ? t1 - c0 : WM_CHUNK;
                    const float *wr = wm_decode(w, o, c0, len, buf);
                    for (int r = 0; r < np; r++) part[r] += dotf(wr, x + (size_t)(p0 + r) * xstride + c0, len);
                }
                const float scale = w->fmt == WM_FP8 ? w->s[(size_t)(o / w->bo) * w->si + t0 / w->bi] : 1.0f;
                for (int r = 0; r < np; r++) sum[r] += part[r] * scale;
            }
            for (int r = 0; r < np; r++) y[(size_t)(p0 + r) * ystride + (o - r0)] = sum[r];
        }
    }
}

/* the whole matrix, packed rows */
static void wm_mul(float *y, const WM *w, const float *x, int n) {
    wm_rows(y, w->O, w, 0, w->O, x, w->I, n);
}

/* Row o as f32, block scales applied: the embedding's lookup, and kv_b_proj's split at load. */
static void wm_row_f32(const WM *w, int64_t o, float *out) {
    for (int c0 = 0; c0 < w->I; c0 += WM_CHUNK) {
        const int len = w->I - c0 < WM_CHUNK ? w->I - c0 : WM_CHUNK;
        const float *src = wm_decode(w, (int)o, c0, len, out + c0);
        for (int i = 0; i < len; i++) {
            float v = src[i];
            if (w->fmt == WM_FP8) v *= w->s[(size_t)(o / w->bo) * w->si + (c0 + i) / w->bi];
            out[c0 + i] = v;
        }
    }
}

/* ------------------------------------------------------------ rope --------- */

static double rope_correction_dim(double rotations, int dim, double base, int max_seq) {
    return dim * log(max_seq / (rotations * 2.0 * M_PI)) / (2.0 * log(base));
}

/* cos/sin pairs [seqlen][dim/2]. YaRN (vLLM DeepseekScalingRotaryEmbedding._compute_inv_freq, mscale 1) when
 * `yarn`, with no condition on the sequence length: ERNIE's HCA table always has it. */
static float *rope_table(int dim, int seqlen, float base, int yarn, float factor, int original,
                         int beta_fast, int beta_slow) {
    int half = dim / 2;
    float *freqs = xmalloc((size_t)(half ? half : 1) * sizeof(float), "rope freqs");
    for (int i = 0; i < half; i++) freqs[i] = 1.0f / powf(base, (float)(2 * i) / (float)dim);
    if (yarn && original > 0) {
        double low = floor(rope_correction_dim(beta_fast, dim, base, original));
        double high = ceil(rope_correction_dim(beta_slow, dim, base, original));
        if (low < 0) low = 0;
        if (high > dim - 1) high = dim - 1;
        if (low == high) high += 0.001;
        for (int i = 0; i < half; i++) {
            float ramp = ((float)i - (float)low) / (float)(high - low);
            if (ramp < 0) ramp = 0;
            if (ramp > 1) ramp = 1;
            freqs[i] = freqs[i] / factor * ramp + freqs[i] * (1.0f - ramp);
        }
    }
    float *table = xmalloc((size_t)seqlen * (half ? half : 1) * 2 * sizeof(float), "rope table");
    for (int pos = 0; pos < seqlen; pos++)
        for (int i = 0; i < half; i++) {
            float angle = (float)pos * freqs[i];
            table[((size_t)pos * half + i) * 2 + 0] = cosf(angle);
            table[((size_t)pos * half + i) * 2 + 1] = sinf(angle);
        }
    free(freqs);
    return table;
}

/* GPT-J pairs (v[2i], v[2i+1]) of the `rope_dim` floats at v; `inverse` rotates back. */
static void rope_apply(float *v, const float *table, int pos, int rope_dim, int inverse) {
    int half = rope_dim / 2;
    const float *row = table + (size_t)pos * half * 2;
    for (int i = 0; i < half; i++) {
        float cosine = row[i * 2 + 0], sine = row[i * 2 + 1];
        if (inverse) sine = -sine;
        float a = v[2 * i], b = v[2 * i + 1];
        v[2 * i]     = a * cosine - b * sine;
        v[2 * i + 1] = a * sine   + b * cosine;
    }
}

/* NEOX halves (v[i], v[i + rope_dim/2]): the indexer's rotation (vLLM rotate_neox). */
static void rope_neox(float *v, const float *table, int pos, int rope_dim) {
    int half = rope_dim / 2;
    const float *row = table + (size_t)pos * half * 2;
    for (int i = 0; i < half; i++) {
        float cosine = row[i * 2 + 0], sine = row[i * 2 + 1];
        float a = v[i], b = v[i + half];
        v[i]        = a * cosine - b * sine;
        v[i + half] = b * cosine + a * sine;
    }
}

static void rms_into(float *out, const float *x, const float *weight, int n, float eps) {
    double square = 0.0;
    for (int i = 0; i < n; i++) square += (double)x[i] * x[i];
    float inverse = 1.0f / sqrtf((float)(square / n) + eps);
    for (int i = 0; i < n; i++) out[i] = (weight ? weight[i] : 1.0f) * (x[i] * inverse);
}

/* torch LayerNorm over n floats, biased variance (attention.py Ernie5_5Indexer k_norm, eps 1e-6) */
static void layer_norm_into(float *out, const float *x, const float *weight, const float *bias, int n, float eps) {
    double mean = 0.0, var = 0.0;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= n;
    for (int i = 0; i < n; i++) var += ((double)x[i] - mean) * ((double)x[i] - mean);
    var /= n;
    float inverse = 1.0f / sqrtf((float)var + eps);
    for (int i = 0; i < n; i++) out[i] = (x[i] - (float)mean) * inverse * weight[i] + bias[i];
}

static inline float sigmoidf(float x) { return coli_hc_sigmoid(x); }

/* vLLM SituAndMul: beta tanh(g / beta) sigmoid(g) times linear_beta tanh(u / linear_beta), the up clamp only
 * with linear_beta > 0. */
static inline float situ_one(float g, float u, float beta, float lbeta) {
    float gate = beta * tanhf(g / beta) * sigmoidf(g);
    if (lbeta > 0.0f) u = lbeta * tanhf(u / lbeta);
    return gate * u;
}

static void situ_into(const Cfg *c, float *gate, const float *up, int64_t count) {
    #pragma omp parallel for schedule(static) if (count >= 65536)
    for (int64_t i = 0; i < count; i++) gate[i] = situ_one(gate[i], up[i], c->situ_beta, c->situ_lbeta);
}

/* --------------------------------------------------------- expert cache ---- */

#define E55_EXPERT_TENSORS 6

/* One routed expert in a cache slot, in the checkpoint's MXFP4 packing and UE8M0 group scales, which
 * matmul_mxfp4 reads as they are. base[] are the windows the six pointers are carved from: an O_DIRECT read
 * lands at the tensor's offset within its first block, so a payload begins some way into its window. */
typedef struct {
    int eid;
    uint8_t *w1, *w3, *w2, *s1, *s3, *s2;
    uint8_t *base[E55_EXPERT_TENSORS];
    uint64_t used;
} Slot;

static uint8_t **slot_part(Slot *s, int part) {
    switch (part) {
    case 0: return &s->w1;
    case 1: return &s->s1;
    case 2: return &s->w3;
    case 3: return &s->s3;
    case 4: return &s->w2;
    default: return &s->s2;
    }
}

typedef struct { Slot *slot; int n, cap; } LCache;

/* ------------------------------------------------------------- the model -- */

typedef struct {
    int dsa;
    WF attn_norm, ffn_norm;
    /* mHC mixers as stored, [hc * dim][mix]: hc_mix reads them in that order, so no transpose is needed */
    WF hc_attn_fn, hc_attn_base, hc_ffn_fn, hc_ffn_base;
    float hc_attn_scale[3], hc_ffn_scale[3];
    float *vha;                 /* [heads][heads] = I + V U^T */
    WM gate_o, wo;              /* self_attn.gate_proj, self_attn.o_proj */
    WF sink;                    /* core_attention.attn_sink (HCA) or softmax_offset (DSA) */
    /* HCA */
    WM wq_a, wq_b, wkv, wo_a, comp_wkv, comp_wgate;
    WF q_norm, kv_norm, comp_norm, comp_ape;
    float *window;              /* [window][head_dim] ring of rotated KV */
    int *window_pos;            /* the position each ring slot holds, -1 none */
    float *ckv;                 /* [max_pos / ratio][head_dim] rotated latents */
    float *cstate_kv, *cstate_score;   /* the group still filling, [ratio][head_dim]; scores carry the APE */
    /* DSA */
    WM q_a, q_b, kv_a, idx_wq_b, idx_wk, idx_wproj;
    WF q_a_norm, kv_a_norm, idx_knorm_w, idx_knorm_b;
    float *k_b, *v_b;           /* kv_b_proj per head: [h][nope][kv_lora], [h][v][kv_lora] */
    float *mla_cache;           /* [max_pos][kv_lora + rope]: normalized latent, rotated k_pe */
    float *idx_key;             /* [max_pos][index_head_dim] */
    /* FFN */
    WM mlp_gate, mlp_up, mlp_down;
    WM router0, router1, fc1, fc2, sh_w1, sh_w3, sh_w2;
    WF e_bias, e_scale, latent_norm;
} Layer;

typedef struct {
    Cfg c;
    shards S;
    Layer *L;
    WM embed, head;
    WF norm, hc_head_fn, hc_head_base, hc_head_scale, mm_ranges, mm_ts;
    LCache *cache;
    int ecap;
    uint64_t clock, hits, miss, expert_bytes;
    double t_disk, t_expert, t_attn;
    float *rope_hca, *rope_mla;
    int pos;
} Model;

/* -------------------------------------------------------- expert reads ---- */

static int64_t expert_part_bytes(const Cfg *c, int part) {
    switch (part) {
    case 0: case 2: return (int64_t)c->moe_inter * c->moe_latent / 2;      /* w1, w3 [inter, latent] */
    case 1: case 3: return (int64_t)c->moe_inter * (c->moe_latent / 32);   /* their scales */
    case 4: return (int64_t)c->moe_latent * c->moe_inter / 2;              /* w2 [latent, inter] */
    default: return (int64_t)c->moe_latent * (c->moe_inter / 32);          /* its scale */
    }
}

typedef struct { const st_tensor *t; Slot *slot; int part; } ExpertRead;

/* How many expert tensors are in flight at once (E55_READ_DEPTH, default 8): one blocking pread at a time
 * leaves most of an NVMe drive idle. */
static int expert_read_depth(void) {
    static int depth = -1;
    if (depth < 0) {
        const char *env = getenv("E55_READ_DEPTH");
        depth = env ? atoi(env) : 8;
        if (depth < 1) depth = 1;
    }
    return depth;
}

/* O_DIRECT for the expert reads (E55_DIRECT=0: buffered): an expert is read once and dropped from the page
 * cache after, so a buffered read pays for its bytes twice. */
static int expert_direct(void) {
    static int on = -1;
    if (on < 0) on = getenv("E55_DIRECT") ? atoi(getenv("E55_DIRECT")) : 1;
    return on != 0;
}

static int expert_read_list(Model *m, int layer, int eid, Slot *s, ExpertRead *out) {
    static const char *const mat[3] = {"w1", "w3", "w2"};
    static const char *const leaf[2] = {"weight", "weight_scale_inv"};
    char name[192];
    int n = 0;
    for (int i = 0; i < 3; i++)
        for (int f = 0; f < 2; f++) {
            snprintf(name, sizeof(name), "model.layers.%d.block_sparse_moe.experts.%d.%s.%s", layer, eid, mat[i],
                     leaf[f]);
            const st_tensor *t = st_find(&m->S, name);
            if (!t) st_die_missing(&m->S, name);
            const int part = 2 * i + f;
            /* the slot's window is sized from the config: a tensor that declares other bytes is refused */
            if (t->nbytes != expert_part_bytes(&m->c, part)) {
                fprintf(stderr, "%s: %lld bytes, the slot holds %lld (moe_intermediate_size x moe_latent_size "
                                "in MXFP4) -- refusing\n", name, (long long)t->nbytes,
                        (long long)expert_part_bytes(&m->c, part));
                exit(1);
            }
            out[n].t = t; out[n].slot = s; out[n].part = part;
            n++;
        }
    return n;
}

/* Read n reserved experts together; the slots name their experts only once every read has landed. */
static void expert_fetch(Model *m, int layer, Slot *const *slot, const int *eid, int n) {
    if (n <= 0) return;
    ExpertRead *list = xmalloc((size_t)n * E55_EXPERT_TENSORS * sizeof(ExpertRead), "expert read list");
    int total = 0;
    for (int i = 0; i < n; i++) total += expert_read_list(m, layer, eid[i], slot[i], list + total);
    double started = now_s();
    int threads = expert_read_depth() < total ? expert_read_depth() : total;
    uint64_t bytes = 0;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(+:bytes)
    for (int i = 0; i < total; i++) {
        const ExpertRead *r = &list[i];
        int64_t pad = r->t->off % ST_DIRECT_ALIGN;
        st_read_range_rep(&m->S, r->t->fd, 0, r->t->off, r->t->nbytes, r->slot->base[r->part] + pad,
                          r->t->nbytes, 1, expert_direct(), "pread expert");
        bytes += (uint64_t)r->t->nbytes;
    }
    for (int i = 0; i < total; i++)
        *slot_part(list[i].slot, list[i].part) = list[i].slot->base[list[i].part] + list[i].t->off % ST_DIRECT_ALIGN;
    for (int i = 0; i < n; i++) slot[i]->eid = eid[i];
    m->expert_bytes += bytes;
    m->t_disk += now_s() - started;
    free(list);
}

/* The least recently used slot this step has not touched (used <= step0). */
static Slot *take_slot(Model *m, LCache *cache, uint64_t step0) {
    Slot *s = NULL;
    if (cache->n < cache->cap) s = &cache->slot[cache->n++];
    else {
        for (int i = 0; i < cache->n; i++) {
            Slot *c = &cache->slot[i];
            if (c->used <= step0 && (!s || c->used < s->used)) s = c;
        }
        if (!s) { fprintf(stderr, "[ernie55] expert cache: no slot left for a step\n"); exit(1); }
    }
    s->used = ++m->clock;
    s->eid = -1;
    return s;
}

/* Slots for k distinct experts (k <= the cache's cap): hits first, so a miss reserved earlier cannot evict an
 * expert a later one of this step finds, then the misses read in one batch. */
static void expert_slots(Model *m, LCache *cache, int layer, const int *eids, int k, Slot **out) {
    Slot *miss_slot[MOE_TOPK_MAX];
    int miss_eid[MOE_TOPK_MAX], misses = 0;
    uint64_t step0 = m->clock;
    for (int j = 0; j < k; j++) {
        out[j] = NULL;
        for (int i = 0; i < cache->n && !out[j]; i++)
            if (cache->slot[i].eid == eids[j]) out[j] = &cache->slot[i];
        if (out[j]) { out[j]->used = ++m->clock; m->hits++; }
    }
    for (int j = 0; j < k; j++) {
        if (out[j]) continue;
        m->miss++;
        out[j] = take_slot(m, cache, step0);
        miss_slot[misses] = out[j];
        miss_eid[misses++] = eids[j];
    }
    expert_fetch(m, layer, miss_slot, miss_eid, misses);
}

static void *expert_window(size_t bytes) {
    void *window = NULL;
    if (posix_memalign(&window, ST_DIRECT_ALIGN, bytes) != 0) {
        fprintf(stderr, "OOM allocating an expert window (%zu bytes)\n", bytes); exit(1); }
    return window;
}

static void cache_init(Model *m, LCache *cache, int ecap) {
    cache->cap = ecap; cache->n = 0;
    cache->slot = xcalloc((size_t)ecap, sizeof(Slot), "expert slots");
    for (int k = 0; k < ecap; k++) {
        Slot *s = &cache->slot[k];
        s->eid = -1;
        /* ST_DIRECT_ALIGN of slack past the payload: st_read_range_rep reads from the enclosing block boundary */
        for (int part = 0; part < E55_EXPERT_TENSORS; part++) {
            s->base[part] = expert_window((size_t)expert_part_bytes(&m->c, part) + 2 * ST_DIRECT_ALIGN);
            *slot_part(s, part) = s->base[part];
        }
    }
}

/* ------------------------------------------------------------- loading ----- */

static float *vha_fold(shards *S, const char *prefix, int heads) {
    char name[256];
    snprintf(name, sizeof(name), "%svha_postmix_U", prefix);
    st_tensor *tu = st_find(S, name);
    if (!tu) st_die_missing(S, name);
    if (tu->rank != 2 || tu->shape[0] != heads) {
        fprintf(stderr, "%s: expected [%d, rank]\n", name, heads); exit(1); }
    int rank = (int)tu->shape[1];
    float *u = xmalloc((size_t)heads * rank * sizeof(float), "vha U");
    float *v = xmalloc((size_t)heads * rank * sizeof(float), "vha V");
    st_read_f32_cap(S, name, u, (int64_t)heads * rank, 0);
    snprintf(name, sizeof(name), "%svha_postmix_V", prefix);
    if (st_read_f32_cap(S, name, v, (int64_t)heads * rank, 0) != (int64_t)heads * rank) {
        fprintf(stderr, "%s: expected [%d, %d]\n", name, heads, rank); exit(1); }
    /* recomputed from U and V, never accumulated (VHAPostMix.fold) */
    float *mix = xmalloc((size_t)heads * heads * sizeof(float), "vha mix");
    for (int h = 0; h < heads; h++)
        for (int g = 0; g < heads; g++) {
            float sum = 0.0f;
            for (int r = 0; r < rank; r++) sum += v[(size_t)h * rank + r] * u[(size_t)g * rank + r];
            mix[(size_t)h * heads + g] = (h == g ? 1.0f : 0.0f) + sum;
        }
    free(u); free(v);
    return mix;
}

/* One hyper-connection site: mapping_proj stored [in, out], the three alphas packed into scale[3]. */
static void hc_site_load(shards *S, const Cfg *c, const char *prefix, WF *fn, WF *base, float scale[3]) {
    char name[256];
    const int hc = c->hc_mult, mix = (2 + hc) * hc;
    snprintf(name, sizeof(name), "%smapping_proj.weight", prefix);
    st_tensor *t = st_find(S, name);
    if (!t) st_die_missing(S, name);
    tensor_shape_check(t, name, hc * c->dim, mix);
    wf_load(S, fn, name, (int64_t)hc * c->dim * mix);
    snprintf(name, sizeof(name), "%sbias", prefix);
    wf_load(S, base, name, mix);
    static const char *const alpha[3] = {"alpha_pre", "alpha_post", "alpha_res"};
    for (int k = 0; k < 3; k++) {
        WF a;
        snprintf(name, sizeof(name), "%s%s", prefix, alpha[k]);
        wf_load(S, &a, name, 1);
        scale[k] = a.w[0];
        free(a.w);
    }
}

static void model_load(Model *m, const char *snap, int ecap) {
    Cfg *c = &m->c;
    cfg_load(c, snap);
    const char *extra_dirs = getenv("COLI_MODEL_DIRS");
    st_init_multi(&m->S, snap, (extra_dirs && *extra_dirs) ? extra_dirs : NULL);
    {   /* the DSpark head is not ported: its tensors are left on disk */
        int mtp = 0;
        for (int i = 0; i < m->S.n; i++) mtp += !strncmp(m->S.t[i].name, "model.mtp.", 10);
        if (mtp)
            fprintf(stderr, "[ernie55] DSpark (model.mtp.*, %d tensors) is not ported yet: the draft head is not "
                            "loaded and decoding runs one token at a time\n", mtp);
    }
    const int dim = c->dim, hc = c->hc_mult, flat = hc * dim, nh = c->n_heads, hd = c->head_dim;
    m->L = xcalloc((size_t)c->n_layers, sizeof(Layer), "layers");
    wm_load(&m->S, &m->embed, "model.embed_tokens.weight", c->vocab, dim);
    wm_load(&m->S, &m->head, "lm_head.weight", c->vocab, dim);
    wf_load(&m->S, &m->norm, "model.norm.weight", dim);
    {
        st_tensor *t = st_find(&m->S, "model.mhc_contract.hc_head_fn");
        if (!t) st_die_missing(&m->S, "model.mhc_contract.hc_head_fn");
        tensor_shape_check(t, "model.mhc_contract.hc_head_fn", flat, hc);   /* stored [in, out] */
        wf_load(&m->S, &m->hc_head_fn, "model.mhc_contract.hc_head_fn", (int64_t)flat * hc);
        wf_load(&m->S, &m->hc_head_base, "model.mhc_contract.hc_head_base", hc);
        wf_load(&m->S, &m->hc_head_scale, "model.mhc_contract.hc_head_scale", 1);
        wf_load(&m->S, &m->mm_ranges, "model.lm_head.multimax_ranges", 4);
        wf_load(&m->S, &m->mm_ts, "model.lm_head.multimax_ts", 4);
    }

    char name[256], prefix[160];
    #define NAME(fmt, ...) (snprintf(name, sizeof(name), "%s" fmt, prefix, __VA_ARGS__), name)
    #define NAME0(leaf) (snprintf(name, sizeof(name), "%s%s", prefix, leaf), name)
    for (int i = 0; i < c->n_layers; i++) {
        Layer *l = &m->L[i];
        const int ratio = c->compress_ratio[i];
        l->dsa = ratio <= 0;
        snprintf(prefix, sizeof(prefix), "model.layers.%d.", i);
        wf_load(&m->S, &l->attn_norm, NAME0("input_layernorm.weight"), dim);
        wf_load(&m->S, &l->ffn_norm, NAME0("post_attention_layernorm.weight"), dim);
        snprintf(prefix, sizeof(prefix), "model.layers.%d.self_attention_hyper_connection.", i);
        hc_site_load(&m->S, c, prefix, &l->hc_attn_fn, &l->hc_attn_base, l->hc_attn_scale);
        snprintf(prefix, sizeof(prefix), "model.layers.%d.mlp_hyper_connection.", i);
        hc_site_load(&m->S, c, prefix, &l->hc_ffn_fn, &l->hc_ffn_base, l->hc_ffn_scale);

        snprintf(prefix, sizeof(prefix), "model.layers.%d.self_attn.", i);
        if (!l->dsa) {
            wm_load(&m->S, &l->wq_a, NAME0("linear_q_down_proj.weight"), c->q_lora, dim);
            wf_load(&m->S, &l->q_norm, NAME0("q_layernorm.weight"), c->q_lora);
            wm_load(&m->S, &l->wq_b, NAME0("linear_q_up_proj.weight"), nh * hd, c->q_lora);
            wm_load(&m->S, &l->wkv, NAME0("linear_kv_proj.weight"), hd, dim);
            wf_load(&m->S, &l->kv_norm, NAME0("kv_layernorm.weight"), hd);
            wm_load(&m->S, &l->wo_a, NAME0("linear_o_group_proj"), c->o_groups * c->o_lora, nh * hd / c->o_groups);
            wm_load(&m->S, &l->gate_o, NAME0("gate_proj.weight"), c->o_groups * c->o_lora, c->q_lora);
            wm_load(&m->S, &l->wo, NAME0("o_proj.weight"), dim, c->o_groups * c->o_lora);
            wf_load(&m->S, &l->sink, NAME0("core_attention.attn_sink"), nh);
            l->vha = vha_fold(&m->S, prefix, nh);
            wm_load(&m->S, &l->comp_wkv, NAME0("core_attention.compressor.linear_wkv.weight"), hd, dim);
            wm_load(&m->S, &l->comp_wgate, NAME0("core_attention.compressor.linear_wgate.weight"), hd, dim);
            wf_load(&m->S, &l->comp_norm, NAME0("core_attention.compressor.norm.weight"), hd);
            {   /* stored [ratio, head_dim] */
                st_tensor *t = st_find(&m->S, NAME0("core_attention.compressor.ape"));
                if (!t) st_die_missing(&m->S, name);
                tensor_shape_check(t, name, ratio, hd);
                wf_load(&m->S, &l->comp_ape, name, (int64_t)ratio * hd);
            }
            l->window = xcalloc((size_t)c->window * hd, sizeof(float), "window ring");
            l->window_pos = xmalloc((size_t)c->window * sizeof(int), "window positions");
            for (int k = 0; k < c->window; k++) l->window_pos[k] = -1;
            l->ckv = xcalloc((size_t)(c->max_positions / ratio + 1) * hd, sizeof(float), "compressed kv");
            l->cstate_kv = xcalloc((size_t)ratio * hd, sizeof(float), "compressor group");
            l->cstate_score = xcalloc((size_t)ratio * hd, sizeof(float), "compressor scores");
        } else {
            const int H = c->mla_heads, L = c->mla_kv_lora, nope = c->mla_nope, rd = c->mla_rope, vd = c->mla_v;
            const int ihd = c->index_head_dim, inh = c->index_n_heads;
            wm_load(&m->S, &l->q_a, NAME0("q_a_proj.weight"), c->mla_q_lora, dim);
            wf_load(&m->S, &l->q_a_norm, NAME0("q_a_layernorm.weight"), c->mla_q_lora);
            wm_load(&m->S, &l->q_b, NAME0("q_b_proj.weight"), H * (nope + rd), c->mla_q_lora);
            wm_load(&m->S, &l->kv_a, NAME0("kv_a_proj_with_mqa.weight"), L + rd, dim);
            wf_load(&m->S, &l->kv_a_norm, NAME0("kv_a_layernorm.weight"), L);
            wm_load(&m->S, &l->gate_o, NAME0("gate_proj.weight"), H * vd, c->mla_q_lora);
            wm_load(&m->S, &l->wo, NAME0("o_proj.weight"), dim, H * vd);
            wf_load(&m->S, &l->sink, NAME0("core_attention.softmax_offset"), H);
            l->vha = vha_fold(&m->S, prefix, H);
            {   /* per head [qk_nope rows | v rows] x kv_lora, split once and kept in f32 */
                WM kvb;
                wm_load(&m->S, &kvb, NAME0("kv_b_proj.weight"), H * (nope + vd), L);
                l->k_b = xmalloc((size_t)H * nope * L * sizeof(float), "k_b");
                l->v_b = xmalloc((size_t)H * vd * L * sizeof(float), "v_b");
                for (int h = 0; h < H; h++) {
                    for (int r = 0; r < nope; r++)
                        wm_row_f32(&kvb, (int64_t)h * (nope + vd) + r, l->k_b + ((size_t)h * nope + r) * L);
                    for (int r = 0; r < vd; r++)
                        wm_row_f32(&kvb, (int64_t)h * (nope + vd) + nope + r, l->v_b + ((size_t)h * vd + r) * L);
                }
                free(kvb.w); free(kvb.s);
            }
            wm_load(&m->S, &l->idx_wq_b, NAME0("core_attention.indexer.wq_b.weight"), inh * ihd, c->mla_q_lora);
            wm_load(&m->S, &l->idx_wk, NAME0("core_attention.indexer.wk.weight"), ihd, dim);
            wf_load(&m->S, &l->idx_knorm_w, NAME0("core_attention.indexer.k_norm.weight"), ihd);
            wf_load(&m->S, &l->idx_knorm_b, NAME0("core_attention.indexer.k_norm.bias"), ihd);
            wm_load(&m->S, &l->idx_wproj, NAME0("core_attention.indexer.weights_proj.weight"), inh, dim);
            /* xcalloc: untouched pages cost no RAM, so the context costs what a sequence uses */
            l->mla_cache = xcalloc((size_t)c->max_positions * (L + rd), sizeof(float), "MLA cache");
            l->idx_key = xcalloc((size_t)c->max_positions * ihd, sizeof(float), "index keys");
        }

        if (i < c->first_dense) {
            snprintf(prefix, sizeof(prefix), "model.layers.%d.mlp.", i);
            wm_load(&m->S, &l->mlp_gate, NAME0("gate_proj.weight"), c->inter, dim);
            wm_load(&m->S, &l->mlp_up, NAME0("up_proj.weight"), c->inter, dim);
            wm_load(&m->S, &l->mlp_down, NAME0("down_proj.weight"), dim, c->inter);
        } else {
            const int sh = c->moe_inter * c->n_shared;
            snprintf(prefix, sizeof(prefix), "model.layers.%d.block_sparse_moe.", i);
            wm_load(&m->S, &l->router0, NAME0("gate.weight"), c->n_routed, dim);
            wm_load(&m->S, &l->router1, NAME0("gate.weight_1"), c->n_routed, dim);
            wf_load(&m->S, &l->e_bias, NAME0("e_score_correction_bias"), c->n_routed);
            wf_load(&m->S, &l->e_scale, NAME0("gate.routed_scaling_factor_param"), c->n_routed);
            wm_load(&m->S, &l->fc1, NAME0("fc1_latent_proj.weight"), c->moe_latent, dim);
            wm_load(&m->S, &l->fc2, NAME0("fc2_latent_proj.weight"), dim, c->moe_latent);
            if (c->latent_norm) wf_load(&m->S, &l->latent_norm, NAME0("latent_norm.weight"), c->moe_latent);
            wm_load(&m->S, &l->sh_w1, NAME0("shared_experts.w1.weight"), sh, dim);
            wm_load(&m->S, &l->sh_w3, NAME0("shared_experts.w3.weight"), sh, dim);
            wm_load(&m->S, &l->sh_w2, NAME0("shared_experts.w2.weight"), dim, sh);
        }
    }
    #undef NAME0
    #undef NAME

    m->ecap = ecap;
    m->cache = xcalloc((size_t)c->n_layers, sizeof(LCache), "expert caches");
    for (int i = c->first_dense; i < c->n_layers; i++) cache_init(m, &m->cache[i], ecap);
    m->rope_hca = rope_table(c->rope_dim, c->max_positions, c->compress_rope_theta, c->hca_yarn, c->rope_factor,
                             c->original_seq_len, c->beta_fast, c->beta_slow);
    m->rope_mla = rope_table(c->mla_rope, c->max_positions, c->rope_theta, 0, 1.0f, 0, 0, 0);
    m->pos = 0;
}

/* ---------------------------------------------------------------- mHC ------ */

/* mhc_kernels mhc_pre_big_fuse_with_norm_tilelang, one position, the default (unshifted) path: the mixes with
 * ERNIE's factor 1/(sqrt(mean) + eps), Sinkhorn, the streams collapsed by THIS site's pre, then the block's
 * RMSNorm. post and comb go to the matching coli_hc_post. */
static void hc_pre_row(const Cfg *c, const WF *fn, const WF *base, const float scale[3], const WF *norm,
                       const float *stream, float *post, float *comb, float *out) {
    const int hc = c->hc_mult, dim = c->dim, flat = hc * dim, mix = (2 + hc) * hc;
    double square = 0.0;
    for (int i = 0; i < flat; i++) square += (double)stream[i] * stream[i];
    const float factor = 1.0f / (sqrtf((float)(square / flat)) + c->norm_eps);
    float mixes[E55_MAX_MIX], pre[E55_MAX_HC];
    for (int r = 0; r < mix; r++) mixes[r] = 0.0f;
    for (int i = 0; i < flat; i++) {
        const float x = stream[i], *w = fn->w + (size_t)i * mix;
        for (int r = 0; r < mix; r++) mixes[r] += w[r] * x;
    }
    for (int r = 0; r < mix; r++) mixes[r] *= factor;
    if (coli_hc_split_sinkhorn(pre, post, comb, mixes, scale, base->w, hc, c->hc_iters, c->hc_eps) != 0) {
        fprintf(stderr, "[hc] sinkhorn refused its arguments\n"); exit(1); }
    for (int i = 0; i < dim; i++) {
        float sum = 0.0f;
        for (int j = 0; j < hc; j++) sum += pre[j] * stream[(size_t)j * dim + i];
        out[i] = sum;
    }
    rms_into(out, out, norm->w, dim, c->norm_eps);
}

static void hc_pre_rows(const Cfg *c, const WF *fn, const WF *base, const float scale[3], const WF *norm,
                        const float *h, float *post, float *comb, float *out, int n) {
    const int hc = c->hc_mult, dim = c->dim;
    #pragma omp parallel for schedule(static) if (n > 1)
    for (int t = 0; t < n; t++)
        hc_pre_row(c, fn, base, scale, norm, h + (size_t)t * hc * dim, post + (size_t)t * hc,
                   comb + (size_t)t * hc * hc, out + (size_t)t * dim);
}

/* mhc post: streams' = comb^T-mixed residual + post * block output, every position */
static void hc_post_rows(const Cfg *c, float *h, const float *branch, const float *residual, const float *post,
                         const float *comb, int n) {
    const int hc = c->hc_mult, dim = c->dim;
    #pragma omp parallel for schedule(static) if (n > 1)
    for (int t = 0; t < n; t++)
        coli_hc_post(h + (size_t)t * hc * dim, branch + (size_t)t * dim, residual + (size_t)t * hc * dim,
                     post + (size_t)t * hc, comb + (size_t)t * hc * hc, hc, dim);
}

/* hc_head_fuse_tilelang, the trunk's learned head: the V4 factor rsqrt(mean + eps), sigmoid weights, no
 * Sinkhorn. */
static void hc_head_row(const Model *m, const float *stream, float *out) {
    const Cfg *c = &m->c;
    const int hc = c->hc_mult, dim = c->dim, flat = hc * dim;
    double square = 0.0;
    for (int i = 0; i < flat; i++) square += (double)stream[i] * stream[i];
    const float factor = 1.0f / sqrtf((float)(square / flat) + c->norm_eps);
    float mixes[E55_MAX_HC], pre[E55_MAX_HC];
    for (int j = 0; j < hc; j++) mixes[j] = 0.0f;
    for (int i = 0; i < flat; i++) {
        const float x = stream[i], *w = m->hc_head_fn.w + (size_t)i * hc;
        for (int j = 0; j < hc; j++) mixes[j] += w[j] * x;
    }
    for (int j = 0; j < hc; j++)
        pre[j] = sigmoidf(mixes[j] * factor * m->hc_head_scale.w[0] + m->hc_head_base.w[j]) + c->hc_eps;
    for (int i = 0; i < dim; i++) {
        float sum = 0.0f;
        for (int j = 0; j < hc; j++) sum += pre[j] * stream[(size_t)j * dim + i];
        out[i] = sum;
    }
}

/* ------------------------------------------------------------ HCA ---------- */

/* Ring slots query `t` reads, oldest first, -1 for nothing (deepseek_v41.c window_idxs). With start_pos 0 the
 * chunk itself is the window (row i is position i); otherwise the ring, by the position each slot holds. */
static int window_idxs(const Cfg *c, const Layer *l, int n, int start_pos, int t, int *out) {
    const int win = c->window;
    if (start_pos == 0) {
        const int width = n < win ? n : win;
        int first = t - win + 1;
        if (first < 0) first = 0;
        for (int i = 0; i < width; i++) out[i] = first + i > t ? -1 : first + i;
        return width;
    }
    const int pos = start_pos + t, oldest = pos % win + 1;
    int at = 0;
    for (int k = 0; k < win; k++) {
        const int slot = (oldest + k) % win, held = l->window_pos[slot];
        out[at++] = held >= 0 && held <= pos && held > pos - win ? slot : -1;
    }
    return win;
}

/* v4 DeepseekCompressor, ratio-sized groups with no overlap: per dim, softmax over the group's slots of
 * (wgate x + ape[slot]) weighting wkv x; RMSNorm; RoPE on the tail at the group's first position. The latents
 * this chunk completes go straight to l->ckv. */
static void compressor_run(Model *m, int layer, const float *x, int n, int start_pos) {
    const Cfg *c = &m->c;
    Layer *l = &m->L[layer];
    const int hd = c->head_dim, ratio = c->compress_ratio[layer], rd = c->rope_dim;
    float *kv = xmalloc((size_t)n * hd * sizeof(float), "compressor kv");
    float *score = xmalloc((size_t)n * hd * sizeof(float), "compressor scores");
    wm_mul(kv, &l->comp_wkv, x, n);
    wm_mul(score, &l->comp_wgate, x, n);
    for (int t = 0; t < n; t++) {
        const float *ape = l->comp_ape.w + (size_t)((start_pos + t) % ratio) * hd;
        for (int i = 0; i < hd; i++) score[(size_t)t * hd + i] += ape[i];
    }
    float *pooled = xmalloc((size_t)hd * sizeof(float), "pooled latent");
    for (int t = 0; t < n; t++) {
        const int pos = start_pos + t, slot = pos % ratio;
        memcpy(l->cstate_kv + (size_t)slot * hd, kv + (size_t)t * hd, (size_t)hd * sizeof(float));
        memcpy(l->cstate_score + (size_t)slot * hd, score + (size_t)t * hd, (size_t)hd * sizeof(float));
        if ((pos + 1) % ratio) continue;
        for (int i = 0; i < hd; i++) {
            float best = -INFINITY;
            for (int k = 0; k < ratio; k++) {
                const float v = l->cstate_score[(size_t)k * hd + i];
                if (v > best) best = v;
            }
            float total = 0.0f, mixed = 0.0f;
            for (int k = 0; k < ratio; k++) {
                const float w = expf(l->cstate_score[(size_t)k * hd + i] - best);
                total += w;
                mixed += w * l->cstate_kv[(size_t)k * hd + i];
            }
            pooled[i] = mixed / total;
        }
        const int g = pos / ratio;
        float *dest = l->ckv + (size_t)g * hd;
        rms_into(dest, pooled, l->comp_norm.w, hd, c->norm_eps);
        rope_apply(dest + hd - rd, m->rope_hca, g * ratio, rd, 0);
    }
    free(pooled); free(kv); free(score);
}

/* Ernie5_5HCAAttentionMixin over DeepseekV4Attention. `x` is the normalized block input [n, dim]. */
static void hca_run(Model *m, int layer, const float *x, int n, int start_pos, float *out) {
    const Cfg *c = &m->c;
    Layer *l = &m->L[layer];
    const int dim = c->dim, hd = c->head_dim, nh = c->n_heads, rd = c->rope_dim, ql = c->q_lora;
    const int ratio = c->compress_ratio[layer], win = c->window, G = c->o_groups, R = c->o_lora;
    const float *rope = m->rope_hca;

    float *qr = xmalloc((size_t)n * ql * sizeof(float), "q latent");
    float *q = xmalloc((size_t)n * nh * hd * sizeof(float), "queries");
    float *kv = xmalloc((size_t)n * hd * sizeof(float), "kv");
    wm_mul(qr, &l->wq_a, x, n);
    for (int t = 0; t < n; t++) rms_into(qr + (size_t)t * ql, qr + (size_t)t * ql, l->q_norm.w, ql, c->norm_eps);
    wm_mul(q, &l->wq_b, qr, n);
    wm_mul(kv, &l->wkv, x, n);
    #pragma omp parallel for schedule(static) if (n > 1)
    for (int t = 0; t < n; t++) {
        const int pos = start_pos + t;
        for (int h = 0; h < nh; h++) {   /* qk_norm_type per_head: RMS without a weight, then RoPE */
            float *qh = q + ((size_t)t * nh + h) * hd;
            rms_into(qh, qh, NULL, hd, c->norm_eps);
            rope_apply(qh + hd - rd, rope, pos, rd, 0);
        }
        float *kt = kv + (size_t)t * hd;
        rms_into(kt, kt, l->kv_norm.w, hd, c->norm_eps);
        rope_apply(kt + hd - rd, rope, pos, rd, 0);
    }

    /* the window: a prompt from position 0 reads its own rows, anything later the ring */
    const float *window_kv;
    int window_rows;
    if (start_pos == 0) {
        for (int p = n > win ? n - win : 0; p < n; p++) {
            memcpy(l->window + (size_t)(p % win) * hd, kv + (size_t)p * hd, (size_t)hd * sizeof(float));
            l->window_pos[p % win] = p;
        }
        window_kv = kv; window_rows = n;
    } else {
        window_kv = l->window; window_rows = win;
    }
    compressor_run(m, layer, x, n, start_pos);

    const int window_width = start_pos == 0 ? (n < win ? n : win) : win;
    const int compress_len = (start_pos + n) / ratio;
    const int total = window_width + compress_len;
    const float scale = 1.0f / sqrtf((float)hd);
    const int hblock = n < MV_ROWS_MAX ? n : MV_ROWS_MAX;
    float *heads = xmalloc((size_t)hblock * nh * hd * sizeof(float), "attention output");
    float *oa = xmalloc((size_t)hblock * G * R * sizeof(float), "grouped output");
    float *gate = xmalloc((size_t)hblock * G * R * sizeof(float), "attention gate");
    int *idx = xmalloc((size_t)hblock * (total > 0 ? total : 1) * sizeof(int), "attention indices");
    float *mixed = xmalloc((size_t)nh * hd * sizeof(float), "vha mix");
    for (int b0 = 0; b0 < n; b0 += hblock) {
        const int rows = n - b0 < hblock ? n - b0 : hblock;
        /* the ring is written one position at a time, each before its own query reads it: a later row of the
         * same step must not overwrite a slot an earlier row still reads */
        for (int r = 0; r < rows; r++) {
            const int t = b0 + r, pos = start_pos + t;
            int *row = idx + (size_t)r * total;
            if (start_pos > 0) {
                memcpy(l->window + (size_t)(pos % win) * hd, kv + (size_t)t * hd, (size_t)hd * sizeof(float));
                l->window_pos[pos % win] = pos;
            }
            const int count = window_idxs(c, l, n, start_pos, t, row);
            for (int k = count; k < window_width; k++) row[k] = -1;
            const int reach = (pos + 1) / ratio;   /* the groups closed at or before this position */
            for (int g = 0; g < compress_len; g++) row[window_width + g] = g < reach ? window_rows + g : -1;
            if (start_pos > 0 || rows == 1) {
                /* the ring is about to change under the next row: attend now */
                #pragma omp parallel if (nh > 1)
                {
#ifdef _OPENMP
                    const int nt = omp_get_num_threads(), id = omp_get_thread_num();
#else
                    const int nt = 1, id = 0;
#endif
                    const int h0 = (int)((int64_t)nh * id / nt), h1 = (int)((int64_t)nh * (id + 1) / nt);
                    float *score = xmalloc((size_t)(h1 - h0 + 1) * (total > 0 ? total : 1) * sizeof(float),
                                           "attention scores");
                    if (h0 < h1)
                        coli_sparse_attend_heads(heads + (size_t)r * nh * hd, q + (size_t)t * nh * hd, window_kv,
                                                 window_rows, l->ckv, row, total, hd, l->sink.w, scale, score, h0,
                                                 h1);
                    free(score);
                }
            }
        }
        if (start_pos == 0 && rows > 1) {
            #pragma omp parallel for schedule(dynamic, 1)
            for (int r = 0; r < rows; r++) {
                float *score = xmalloc((size_t)nh * (total > 0 ? total : 1) * sizeof(float), "attention scores");
                coli_sparse_attend_heads(heads + (size_t)r * nh * hd, q + (size_t)(b0 + r) * nh * hd, window_kv,
                                         window_rows, l->ckv, idx + (size_t)r * total, total, hd, l->sink.w, scale,
                                         score, 0, nh);
                free(score);
            }
        }
        /* inverse RoPE on the dims, then VHA's mix over the heads (the two commute) */
        for (int r = 0; r < rows; r++) {
            float *o = heads + (size_t)r * nh * hd;
            for (int h = 0; h < nh; h++) rope_apply(o + (size_t)h * hd + hd - rd, rope, start_pos + b0 + r, rd, 1);
            for (int h = 0; h < nh; h++) {
                float *dst = mixed + (size_t)h * hd;
                for (int i = 0; i < hd; i++) dst[i] = 0.0f;
                for (int g = 0; g < nh; g++) {
                    const float w = l->vha[(size_t)h * nh + g], *src = o + (size_t)g * hd;
                    for (int i = 0; i < hd; i++) dst[i] += w * src[i];
                }
            }
            memcpy(o, mixed, (size_t)nh * hd * sizeof(float));
        }
        /* grouped wo_a: the flattened heads cut into G equal slices, slice g through rows g*R.. of wo_a */
        const int per_group = nh * hd / G;
        for (int g = 0; g < G; g++)
            wm_rows(oa + (size_t)g * R, G * R, &l->wo_a, g * R, R, heads + (size_t)g * per_group, nh * hd, rows);
        wm_mul(gate, &l->gate_o, qr + (size_t)b0 * ql, rows);
        for (int64_t i = 0; i < (int64_t)rows * G * R; i++) oa[i] *= sigmoidf(gate[i]);
        wm_mul(out + (size_t)b0 * dim, &l->wo, oa, rows);
    }
    free(mixed); free(idx); free(gate); free(oa); free(heads);
    free(kv); free(q); free(qr);
}

/* ------------------------------------------------------------ DSA ---------- */

/* a ranks below b: a lower score, or the same score at a later position */
static int index_worse(const float *score, int a, int b) {
    return score[a] < score[b] || (score[a] == score[b] && a > b);
}

static int int_ascending(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

/* The best `topk` of score[0, len), ties to the earliest position, returned in position order (a min-heap of
 * the kept ones; deepseek_v41.c index_topk). */
static int index_topk(const float *score, int len, int topk, int *row) {
    int taken = 0;
    for (int j = 0; j < len; j++) {
        int at = -1;
        if (taken < topk) {
            at = taken++;
            while (at > 0 && index_worse(score, j, row[(at - 1) / 2])) {
                row[at] = row[(at - 1) / 2];
                at = (at - 1) / 2;
            }
        } else if (index_worse(score, row[0], j)) {
            at = 0;
            int kid = 1, settled = 0;
            while (!settled && kid < taken) {
                if (kid + 1 < taken && index_worse(score, row[kid + 1], row[kid])) kid++;
                if (index_worse(score, row[kid], j)) { row[at] = row[kid]; at = kid; kid = 2 * at + 1; }
                else settled = 1;
            }
        }
        if (at >= 0) row[at] = j;
    }
    qsort(row, (size_t)taken, sizeof(int), int_ascending);
    return taken;
}

/* The cache positions query `pos` attends: every one while seq - window <= index_topk, else the indexer's top-k
 * of the positions older than the window, then the window (the query included). qi, wi: its indexer query and
 * head weights, needed past the threshold only. par: the scoring may open a parallel region (a lone query). */
static int dsa_select(const Model *m, const Layer *l, int pos, const float *qi, const float *wi, int par, int *idx,
                      float *iscore) {
    const Cfg *c = &m->c;
    const int ihd = c->index_head_dim, inh = c->index_n_heads;
    const int older = pos + 1 - c->window;
    int count = 0;
    if (older > c->index_topk) {
        #pragma omp parallel for schedule(static) if (par && older > 256)
        for (int j = 0; j < older; j++) {
            const float *key = l->idx_key + (size_t)j * ihd;
            float sum = 0.0f;
            for (int h = 0; h < inh; h++) {
                const float dot = dotf(qi + (size_t)h * ihd, key, ihd);
                if (dot > 0.0f) sum += dot * wi[h];
            }
            iscore[j] = sum;
        }
        count = index_topk(iscore, older, c->index_topk, idx);
        for (int p = older; p <= pos; p++) idx[count++] = p;
    } else {
        for (int p = 0; p <= pos; p++) idx[count++] = p;
    }
    return count;
}

/* Absorbed MLA for heads [h0, h1) of one query over `idx`: q_abs = q_nope k_b beside the rotated q_pe, so one
 * row against the cache's [kv_c | k_pe] gives both dots; the attended latent through v_b into o (VHA and the
 * gate come after). qrow and lat are [heads][kv_lora + rope], score [h1 - h0][count]. */
static void dsa_heads(const Model *m, const Layer *l, int pos, const float *q, const int *idx, int count, int h0,
                      int h1, float *qrow, float *lat, float *score, float *o) {
    const Cfg *c = &m->c;
    const int L = c->mla_kv_lora, nope = c->mla_nope, rd = c->mla_rope, vd = c->mla_v, row = L + rd;
    for (int h = h0; h < h1; h++) {
        float *qa = qrow + (size_t)h * row;
        const float *qh = q + (size_t)h * (nope + rd);
        for (int i = 0; i < L; i++) qa[i] = 0.0f;
        for (int k = 0; k < nope; k++) {
            const float w = qh[k], *kb = l->k_b + ((size_t)h * nope + k) * L;
            for (int i = 0; i < L; i++) qa[i] += w * kb[i];
        }
        memcpy(qa + L, qh + nope, (size_t)rd * sizeof(float));
    }
    const float scale = 1.0f / sqrtf((float)(nope + rd));
    coli_sparse_attend_heads(lat, qrow, l->mla_cache, pos + 1, NULL, idx, count, row, l->sink.w, scale, score, h0,
                             h1);
    /* the attended k_pe columns of each head's row are not a value: only the latent half goes through v_b */
    for (int h = h0; h < h1; h++)
        for (int v = 0; v < vd; v++)
            o[(size_t)h * vd + v] = dotf(lat + (size_t)h * row, l->v_b + ((size_t)h * vd + v) * L, L);
}

/* Ernie5_5DSAAttention + Ernie5_5Indexer + merge_swa_topk + sparse MLA. `x` is the normalized block input. */
static void dsa_run(Model *m, int layer, const float *x, int n, int start_pos, float *out) {
    const Cfg *c = &m->c;
    Layer *l = &m->L[layer];
    const int dim = c->dim, H = c->mla_heads, L = c->mla_kv_lora, nope = c->mla_nope, rd = c->mla_rope;
    const int vd = c->mla_v, ql = c->mla_q_lora, row = L + rd, ihd = c->index_head_dim, inh = c->index_n_heads;
    const float *rope = m->rope_mla;

    float *qc = xmalloc((size_t)n * ql * sizeof(float), "q latent");
    float *gate = xmalloc((size_t)n * H * vd * sizeof(float), "attention gate");
    float *q = xmalloc((size_t)n * H * (nope + rd) * sizeof(float), "queries");
    float *kva = xmalloc((size_t)n * row * sizeof(float), "kv latent");
    float *ik = xmalloc((size_t)n * ihd * sizeof(float), "index keys");
    wm_mul(qc, &l->q_a, x, n);
    for (int t = 0; t < n; t++) rms_into(qc + (size_t)t * ql, qc + (size_t)t * ql, l->q_a_norm.w, ql, c->norm_eps);
    wm_mul(gate, &l->gate_o, qc, n);
    wm_mul(q, &l->q_b, qc, n);
    wm_mul(kva, &l->kv_a, x, n);
    wm_mul(ik, &l->idx_wk, x, n);
    #pragma omp parallel for schedule(static) if (n > 1)
    for (int t = 0; t < n; t++) {
        const int pos = start_pos + t;
        for (int h = 0; h < H; h++) rope_apply(q + ((size_t)t * H + h) * (nope + rd) + nope, rope, pos, rd, 0);
        float *cache = l->mla_cache + (size_t)pos * row;
        rms_into(cache, kva + (size_t)t * row, l->kv_a_norm.w, L, c->norm_eps);
        memcpy(cache + L, kva + (size_t)t * row + L, (size_t)rd * sizeof(float));
        rope_apply(cache + L, rope, pos, rd, 0);
        float *key = l->idx_key + (size_t)pos * ihd;
        layer_norm_into(key, ik + (size_t)t * ihd, l->idx_knorm_w.w, l->idx_knorm_b.w, ihd, 1e-6f);
        rope_neox(key, rope, pos, rd);   /* partial RoPE on the LEADING rope dims of the head */
    }
    free(ik); free(kva);

    /* the indexer's queries and head weights, only for rows past the dense threshold */
    int first_sparse = n;
    for (int t = 0; t < n && first_sparse == n; t++)
        if (start_pos + t + 1 - c->window > c->index_topk) first_sparse = t;
    const int ns = n - first_sparse;
    float *qi = NULL, *wi = NULL;
    if (ns > 0) {
        qi = xmalloc((size_t)ns * inh * ihd * sizeof(float), "indexer queries");
        wi = xmalloc((size_t)ns * inh * sizeof(float), "indexer weights");
        wm_mul(qi, &l->idx_wq_b, qc + (size_t)first_sparse * ql, ns);
        wm_mul(wi, &l->idx_wproj, x + (size_t)first_sparse * dim, ns);
        const float wscale = (1.0f / sqrtf((float)ihd)) * (1.0f / sqrtf((float)inh));
        #pragma omp parallel for schedule(static) if (ns > 1)
        for (int t = 0; t < ns; t++) {
            for (int h = 0; h < inh; h++)
                rope_neox(qi + ((size_t)t * inh + h) * ihd, rope, start_pos + first_sparse + t, rd);
            for (int h = 0; h < inh; h++) wi[(size_t)t * inh + h] *= wscale;
        }
    }

    float *o = xmalloc((size_t)n * H * vd * sizeof(float), "value heads");
    const int most = c->index_topk + c->window > start_pos + n ? start_pos + n : c->index_topk + c->window;
    const int span = start_pos + n;
    if (n == 1) {
        /* a lone query: the scoring spreads over the keys, the attention over the heads */
        int *idx = xmalloc((size_t)(most + 1) * sizeof(int), "attention indices");
        float *iscore = xmalloc((size_t)(span + 1) * sizeof(float), "indexer scores");
        float *qrow = xmalloc((size_t)H * row * sizeof(float), "absorbed queries");
        float *lat = xmalloc((size_t)H * row * sizeof(float), "attended latents");
        const int count = dsa_select(m, l, start_pos, qi, wi, 1, idx, iscore);
        #pragma omp parallel
        {
#ifdef _OPENMP
            const int nt = omp_get_num_threads(), id = omp_get_thread_num();
#else
            const int nt = 1, id = 0;
#endif
            const int h0 = (int)((int64_t)H * id / nt), h1 = (int)((int64_t)H * (id + 1) / nt);
            float *score = xmalloc((size_t)(h1 - h0 + 1) * count * sizeof(float), "attention scores");
            if (h0 < h1) dsa_heads(m, l, start_pos, q, idx, count, h0, h1, qrow, lat, score, o);
            free(score);
        }
        free(lat); free(qrow); free(iscore); free(idx);
    } else {
        #pragma omp parallel
        {
            int *idx = xmalloc((size_t)(most + 1) * sizeof(int), "attention indices");
            float *score = xmalloc((size_t)H * (most + 1) * sizeof(float), "attention scores");
            float *iscore = xmalloc((size_t)(span + 1) * sizeof(float), "indexer scores");
            float *qrow = xmalloc((size_t)H * row * sizeof(float), "absorbed queries");
            float *lat = xmalloc((size_t)H * row * sizeof(float), "attended latents");
            #pragma omp for schedule(dynamic, 1)
            for (int t = 0; t < n; t++) {
                const int sp = t - first_sparse;
                const int count = dsa_select(m, l, start_pos + t, sp >= 0 ? qi + (size_t)sp * inh * ihd : NULL,
                                             sp >= 0 ? wi + (size_t)sp * inh : NULL, 0, idx, iscore);
                dsa_heads(m, l, start_pos + t, q + (size_t)t * H * (nope + rd), idx, count, 0, H, qrow, lat, score,
                          o + (size_t)t * H * vd);
            }
            free(lat); free(qrow); free(iscore); free(score); free(idx);
        }
    }
    free(qi); free(wi);

    float *mixed = xmalloc((size_t)H * vd * sizeof(float), "vha mix");
    for (int t = 0; t < n; t++) {
        float *ot = o + (size_t)t * H * vd;
        for (int h = 0; h < H; h++) {
            float *dst = mixed + (size_t)h * vd;
            for (int i = 0; i < vd; i++) dst[i] = 0.0f;
            for (int g = 0; g < H; g++) {
                const float w = l->vha[(size_t)h * H + g], *src = ot + (size_t)g * vd;
                for (int i = 0; i < vd; i++) dst[i] += w * src[i];
            }
        }
        for (int i = 0; i < H * vd; i++) ot[i] = mixed[i] * sigmoidf(gate[(size_t)t * H * vd + i]);
    }
    wm_mul(out, &l->wo, o, n);
    free(mixed); free(o); free(q); free(gate); free(qc);
}

/* ------------------------------------------------------------------ FFN ---- */

/* situ GLU through three dense matrices: the dense layer's MLP and the shared expert */
static void glu_rows(const Cfg *c, const WM *w_gate, const WM *w_up, const WM *w_down, const float *x, int n,
                     float *out) {
    const int inter = w_gate->O;
    float *g = xmalloc((size_t)n * inter * sizeof(float), "glu gate");
    float *u = xmalloc((size_t)n * inter * sizeof(float), "glu up");
    wm_mul(g, w_gate, x, n);
    wm_mul(u, w_up, x, n);
    situ_into(c, g, u, (int64_t)n * inter);
    wm_mul(out, w_down, g, n);
    free(u); free(g);
}

/* _ernie5_5_routing_torch for one position: scores = sigmoid(router0 x) + sigmoid(router1 x); the experts by
 * scores + bias (ties to the lowest id), weighted by the plain scores, renormalized with clamp_min(1e-20), then
 * scaled by each expert's own factor. l0 and l1 hold the router logits. */
static void moe_route(const Cfg *c, const Layer *l, const float *l0, const float *l1, float *scores, int *chosen,
                      float *weights) {
    const int E = c->n_routed, K = c->n_activated;
    for (int e = 0; e < E; e++) scores[e] = sigmoidf(l0[e]) + sigmoidf(l1[e]);
    for (int k = 0; k < K; k++) {
        int best = -1;
        float best_v = 0.0f;
        for (int e = 0; e < E; e++) {
            int taken = 0;
            for (int u = 0; u < k && !taken; u++) taken = chosen[u] == e;
            if (taken) continue;
            const float v = scores[e] + l->e_bias.w[e];
            if (best < 0 || v > best_v) { best = e; best_v = v; }
        }
        chosen[k] = best;
        weights[k] = scores[best];
    }
    if (c->norm_topk_prob) {
        float total = 0.0f;
        for (int k = 0; k < K; k++) total += weights[k];
        if (total < 1e-20f) total = 1e-20f;
        for (int k = 0; k < K; k++) weights[k] /= total;
    }
    for (int k = 0; k < K; k++) weights[k] *= l->e_scale.w[chosen[k]];
}

/* One routed expert over `rows` latent rows: situ(w1 z, w3 z) through w2, all in the latent space. */
static void expert_rows(Model *m, const Slot *s, const float *z, int rows, float *down) {
    const Cfg *c = &m->c;
    const int inter = c->moe_inter, lat = c->moe_latent;
    float *g = xmalloc((size_t)rows * inter * sizeof(float), "expert gate");
    float *u = xmalloc((size_t)rows * inter * sizeof(float), "expert up");
    double started = now_s();
    matmul_mxfp4(g, z, s->w1, s->s1, rows, lat, inter);
    matmul_mxfp4(u, z, s->w3, s->s3, rows, lat, inter);
    situ_into(c, g, u, (int64_t)rows * inter);
    matmul_mxfp4(down, g, s->w2, s->s2, rows, inter, lat);
    m->t_expert += now_s() - started;
    free(u); free(g);
}

/* Experts multiplied per batch: at most the cache's slots, so a step's batch never evicts itself. */
#define MOE_EXPERT_BATCH 32
#define MOE_ROW_CHUNK 1024

/* Ernie5_5MoE: routing, fc1 into the latent space, the routed experts weighted and summed there, latent_norm
 * and fc2 after the sum (non-linear, so never per expert), plus the shared expert on the original hidden. */
static void moe_run(Model *m, int layer, const float *x, int n, float *out) {
    const Cfg *c = &m->c;
    Layer *l = &m->L[layer];
    LCache *cache = &m->cache[layer];
    const int dim = c->dim, E = c->n_routed, K = c->n_activated, lat = c->moe_latent;
    for (int r0 = 0; r0 < n; r0 += MOE_ROW_CHUNK) {
        const int rows = n - r0 < MOE_ROW_CHUNK ? n - r0 : MOE_ROW_CHUNK, draws = rows * K;
        const float *xc = x + (size_t)r0 * dim;
        float *outc = out + (size_t)r0 * dim;
        float *l0 = xmalloc((size_t)rows * E * sizeof(float), "router logits");
        float *l1 = xmalloc((size_t)rows * E * sizeof(float), "router logits");
        float *scores = xmalloc((size_t)rows * E * sizeof(float), "router scores");
        int *chosen = xmalloc((size_t)draws * sizeof(int), "routed experts");
        float *weights = xmalloc((size_t)draws * sizeof(float), "routing weights");
        wm_mul(l0, &l->router0, xc, rows);
        wm_mul(l1, &l->router1, xc, rows);
        #pragma omp parallel for schedule(static) if (rows > 1)
        for (int r = 0; r < rows; r++)
            moe_route(c, l, l0 + (size_t)r * E, l1 + (size_t)r * E, scores + (size_t)r * E, chosen + (size_t)r * K,
                      weights + (size_t)r * K);
        free(scores); free(l1); free(l0);
        float *z = xmalloc((size_t)rows * lat * sizeof(float), "latent input");
        wm_mul(z, &l->fc1, xc, rows);

        /* the distinct experts of the chunk, each with the draws that chose it */
        int *uniq = xmalloc((size_t)draws * sizeof(int), "routed expert set");
        int *head = xmalloc((size_t)draws * sizeof(int), "expert draw list");
        int *tail = xmalloc((size_t)draws * sizeof(int), "expert draw tail");
        int *count = xmalloc((size_t)draws * sizeof(int), "expert draw count");
        int *next = xmalloc((size_t)draws * sizeof(int), "expert draw chain");
        int n_uniq = 0;
        for (int d = 0; d < draws; d++) {
            int at = -1;
            for (int u = 0; u < n_uniq && at < 0; u++) if (uniq[u] == chosen[d]) at = u;
            next[d] = -1;
            if (at < 0) { at = n_uniq++; uniq[at] = chosen[d]; head[at] = d; count[at] = 0; }
            else next[tail[at]] = d;
            tail[at] = d;
            count[at]++;
        }
        float *contrib = xmalloc((size_t)draws * lat * sizeof(float), "expert contributions");
        int most = 1;
        for (int u = 0; u < n_uniq; u++) if (count[u] > most) most = count[u];
        float *gathered = xmalloc((size_t)most * lat * sizeof(float), "expert inputs");
        float *down = xmalloc((size_t)most * lat * sizeof(float), "expert outputs");
        const int step = cache->cap < MOE_EXPERT_BATCH ? cache->cap : MOE_EXPERT_BATCH;
        for (int u0 = 0; u0 < n_uniq; u0 += step) {
            const int ne = n_uniq - u0 < step ? n_uniq - u0 : step;
            Slot *slot[MOE_EXPERT_BATCH];
            expert_slots(m, cache, layer, uniq + u0, ne, slot);
            for (int u = 0; u < ne; u++) {
                int at = 0;
                for (int d = head[u0 + u]; d >= 0; d = next[d], at++)
                    memcpy(gathered + (size_t)at * lat, z + (size_t)(d / K) * lat, (size_t)lat * sizeof(float));
                expert_rows(m, slot[u], gathered, count[u0 + u], down);
                at = 0;
                for (int d = head[u0 + u]; d >= 0; d = next[d], at++) {
                    const float w = weights[d], *src = down + (size_t)at * lat;
                    float *dst = contrib + (size_t)d * lat;
                    for (int i = 0; i < lat; i++) dst[i] = w * src[i];
                }
                /* the draws after an expert's first found it resident */
                m->hits += (uint64_t)(count[u0 + u] - 1);
            }
        }
        /* each position's draws summed in rank order, then latent_norm */
        #pragma omp parallel for schedule(static) if (rows > 1)
        for (int r = 0; r < rows; r++) {
            float *zr = z + (size_t)r * lat;
            for (int i = 0; i < lat; i++) zr[i] = 0.0f;
            for (int k = 0; k < K; k++) {
                const float *src = contrib + ((size_t)r * K + k) * lat;
                for (int i = 0; i < lat; i++) zr[i] += src[i];
            }
            if (c->latent_norm) rms_into(zr, zr, l->latent_norm.w, lat, c->norm_eps);
        }
        wm_mul(outc, &l->fc2, z, rows);
        float *shared = xmalloc((size_t)rows * dim * sizeof(float), "shared expert");
        glu_rows(c, &l->sh_w1, &l->sh_w3, &l->sh_w2, xc, rows, shared);
        for (int64_t i = 0; i < (int64_t)rows * dim; i++) outc[i] += shared[i];
        free(shared); free(down); free(gathered); free(contrib);
        free(next); free(count); free(tail); free(head); free(uniq);
        free(z); free(weights); free(chosen);
    }
}

/* ---------------------------------------------------------------- forward -- */

/* Ernie5_5ParallelLMHead.multimax on fp32 logits, in the vendor kernel's op order and without fused
 * multiply-adds (enable_fp_fusion=False): y = x + t0 relu(r0 - x) + t1 relu(x - r1) + t2 relu(r2 - x)^2
 * + t3 relu(x - r3)^2, summed left to right. */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static void multimax_row(const Model *m, float *logits, int vocab) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const float *r = m->mm_ranges.w, *t = m->mm_ts.w;
    for (int i = 0; i < vocab; i++) {
        const float x = logits[i];
        const float a = r[0] - x > 0.0f ? r[0] - x : 0.0f, b = x - r[1] > 0.0f ? x - r[1] : 0.0f;
        const float d = r[2] - x > 0.0f ? r[2] - x : 0.0f, e = x - r[3] > 0.0f ? x - r[3] : 0.0f;
        const float ta = t[0] * a, tb = t[1] * b, d2 = d * d, e2 = e * e, td = t[2] * d2, te = t[3] * e2;
        float y = x + ta;
        y = y + tb;
        y = y + td;
        y = y + te;
        logits[i] = y;
    }
}

/* Continue the sequence by n tokens. logits: [n][vocab] with all_rows, else the last row only. */
static void forward(Model *m, const int *ids, int n, float *logits, int all_rows) {
    const Cfg *c = &m->c;
    const int dim = c->dim, hc = c->hc_mult, start_pos = m->pos;
    if (start_pos + n > c->max_positions) {
        fprintf(stderr, "CONTEXT_EXCEEDED %d %d\n", start_pos + n, c->max_positions); exit(1); }
    float *h = xmalloc((size_t)n * hc * dim * sizeof(float), "residual streams");
    float *residual = xmalloc((size_t)n * hc * dim * sizeof(float), "residual copy");
    float *branch_in = xmalloc((size_t)n * dim * sizeof(float), "sublayer input");
    float *branch_out = xmalloc((size_t)n * dim * sizeof(float), "sublayer output");
    float *post = xmalloc((size_t)n * hc * sizeof(float), "hc post");
    float *comb = xmalloc((size_t)n * hc * hc * sizeof(float), "hc comb");
    for (int t = 0; t < n; t++) {
        if (ids[t] < 0 || ids[t] >= c->vocab) { fprintf(stderr, "token id %d out of range\n", ids[t]); exit(1); }
        /* model.py: the first layer expands the embedding to hc_mult equal streams */
        float *row = h + (size_t)t * hc * dim;
        wm_row_f32(&m->embed, ids[t], row);
        for (int j = 1; j < hc; j++) memcpy(row + (size_t)j * dim, row, (size_t)dim * sizeof(float));
    }
    for (int layer = 0; layer < c->n_layers; layer++) {
        Layer *l = &m->L[layer];
        float *swap = residual; residual = h; h = swap;
        hc_pre_rows(c, &l->hc_attn_fn, &l->hc_attn_base, l->hc_attn_scale, &l->attn_norm, residual, post, comb,
                    branch_in, n);
        double started = now_s();
        if (l->dsa) dsa_run(m, layer, branch_in, n, start_pos, branch_out);
        else hca_run(m, layer, branch_in, n, start_pos, branch_out);
        m->t_attn += now_s() - started;
        hc_post_rows(c, h, branch_out, residual, post, comb, n);
        swap = residual; residual = h; h = swap;
        hc_pre_rows(c, &l->hc_ffn_fn, &l->hc_ffn_base, l->hc_ffn_scale, &l->ffn_norm, residual, post, comb,
                    branch_in, n);
        if (layer < c->first_dense) glu_rows(c, &l->mlp_gate, &l->mlp_up, &l->mlp_down, branch_in, n, branch_out);
        else moe_run(m, layer, branch_in, n, branch_out);
        hc_post_rows(c, h, branch_out, residual, post, comb, n);
    }
    const int t0 = all_rows ? 0 : n - 1, rows = n - t0;
    #pragma omp parallel for schedule(static) if (rows > 1)
    for (int t = t0; t < n; t++) {
        float *dst = branch_in + (size_t)(t - t0) * dim;
        hc_head_row(m, h + (size_t)t * hc * dim, dst);
        rms_into(dst, dst, m->norm.w, dim, c->norm_eps);
    }
    wm_mul(logits, &m->head, branch_in, rows);
    #pragma omp parallel for schedule(static) if (rows > 1)
    for (int t = 0; t < rows; t++) multimax_row(m, logits + (size_t)t * c->vocab, c->vocab);
    {   /* DUMP=<path>: every logits row this forward computed */
        static FILE *dump;
        static int dump_init;
        if (!dump_init) { const char *d = getenv("DUMP"); dump_init = 1; if (d && *d) dump = fopen(d, "wb"); }
        if (dump) { fwrite(logits, sizeof(float), (size_t)rows * c->vocab, dump); fflush(dump); }
    }
    m->pos += n;
    free(comb); free(post); free(branch_out); free(branch_in); free(residual); free(h);
}

/* the first of the highest logits: ties go to the lowest id */
static int argmax(const float *values, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (values[i] > values[best]) best = i;
    return best;
}

static int *load_ids(jval *root, const char *key, int *count) {
    jval *v = json_get(root, key);
    if (!v || v->t != J_ARR) return NULL;
    int *out = xmalloc((size_t)(v->len ? v->len : 1) * sizeof(int), key);
    for (int i = 0; i < v->len; i++) out[i] = (int)v->kids[i]->num;
    *count = v->len;
    return out;
}

/* E55_PREFILL_CHUNK=k: the prompt goes through in forwards of k rows (1: one token at a time, the decode path),
 * 0 or unset: one forward. */
static int prefill_chunk(void) {
    const char *e = getenv("E55_PREFILL_CHUNK");
    int k = e ? atoi(e) : 0;
    return k > 0 ? k : 0;
}

int main(int argc, char **argv) {
    coli_omp_tune_threads("ernie55");
#if defined(COLI_VULKAN) || defined(COLI_CUDA)
    fprintf(stderr, "[ernie55] this build has a GPU backend, but ERNIE 5.5's device path is not ported yet: "
                    "everything runs on the CPU\n");
#endif
    const char *snap = getenv("SNAP");
    if (!snap) { fprintf(stderr, "SNAP=<checkpoint dir> is required\n"); return 2; }
    if (getenv("SERVE") && atoi(getenv("SERVE"))) {
        fprintf(stderr, "[ernie55] SERVE=1: the serve protocol (and the tokenizer it needs) is not ported yet; "
                        "the engine takes token ids from a reference file\n");
        return 2;
    }
    int cap = argc > 1 ? coli_arg_int(argv[1], "cache/layer") : 16;
    const char *ref_path = argc > 2 ? argv[2] : NULL;
    if (!ref_path) {
        fprintf(stderr, "usage: SNAP=<dir> %s <cache slots per layer> <ref.json>\n"
                        "  ref.json: {\"prompt_ids\": [...], \"output_ids\": [...]}; the output ids are the greedy\n"
                        "  tokens to match. DUMP=<file> writes every logits row computed (f32), E55_PREFILL_CHUNK=k\n"
                        "  feeds the prompt k tokens a forward.\n", argv[0]);
        return 2;
    }
    if (cap < 1) { fprintf(stderr, "cache/layer must be at least 1\n"); return 2; }

    Model m;
    memset(&m, 0, sizeof(m));
    double started = now_s();
    model_load(&m, snap, cap);
    Cfg *c = &m.c;
    int dsa = 0;
    for (int i = 0; i < c->n_layers; i++) dsa += m.L[i].dsa;
    fprintf(stderr, "[ernie55] %d layers (%d HCA, %d DSA), %d experts/layer (%d routed), dim %d, hc %d, window %d, "
                    "%d expert slots/layer — loaded in %.2fs\n", c->n_layers, c->n_layers - dsa, dsa, c->n_routed,
            c->n_activated, c->dim, c->hc_mult, c->window, cap, now_s() - started);

    FILE *f = fopen(ref_path, "rb");
    if (!f) { fprintf(stderr, "%s: %s\n", ref_path, strerror(errno)); return 1; }
    fseek(f, 0, SEEK_END); long size = ftell(f); fseek(f, 0, SEEK_SET);
    char *text = xmalloc((size_t)size + 1, "reference");
    if (fread(text, 1, (size_t)size, f) != (size_t)size) { fprintf(stderr, "short read\n"); return 1; }
    text[size] = 0; fclose(f);
    char *arena = NULL;
    jval *root = json_parse(text, &arena);
    if (!root) { fprintf(stderr, "%s is not valid JSON\n", ref_path); return 1; }
    int n_prompt = 0, n_expected = 0;
    int *prompt = load_ids(root, "prompt_ids", &n_prompt);
    int *expected = load_ids(root, "output_ids", &n_expected);
    if (!prompt || !expected || n_prompt < 1) {
        fprintf(stderr, "%s lacks prompt_ids/output_ids\n", ref_path); return 1; }

    /* every prompt row's logits only when they are dumped */
    const int all_rows = getenv("DUMP") && *getenv("DUMP");
    const int chunk = prefill_chunk() ? prefill_chunk() : n_prompt;
    float *logits = xmalloc((size_t)(all_rows ? chunk : 1) * c->vocab * sizeof(float), "logits");
    double prefill_started = now_s();
    int rows_last = 1;
    for (int p0 = 0; p0 < n_prompt; p0 += chunk) {
        const int rows = n_prompt - p0 < chunk ? n_prompt - p0 : chunk;
        forward(&m, prompt + p0, rows, logits, all_rows);
        rows_last = all_rows ? rows : 1;
    }
    double prefill = now_s() - prefill_started;
    const float *last = logits + (size_t)(rows_last - 1) * c->vocab;

    int matched = 0;
    double decode_started = now_s();
    for (int step = 0; step < n_expected; step++) {
        int token = argmax(last, c->vocab);
        printf("%s%d", step ? " " : "", token);
        if (token == expected[step]) matched++;
        else fprintf(stderr, "\n[mismatch] step %d: got %d, reference %d\n", step, token, expected[step]);
        if (step + 1 < n_expected) { forward(&m, &token, 1, logits, 0); last = logits; }
    }
    double decode = now_s() - decode_started;
    printf("\n");
    fprintf(stderr, "Matching tokens: %d/%d\n", matched, n_expected);
    fprintf(stderr, "[ernie55] prefill %d tokens in %.2fs | decode %d in %.2fs | experts: %llu hits, %llu misses, "
                    "%.1f MB read | disk %.2fs, expert matmul %.2fs, attention %.2fs\n", n_prompt, prefill,
            n_expected, decode, (unsigned long long)m.hits, (unsigned long long)m.miss, m.expert_bytes / 1e6,
            m.t_disk, m.t_expert, m.t_attn);
    free(logits); free(prompt); free(expected); json_free(root); free(arena); free(text);
    return matched == n_expected ? 0 : 1;
}

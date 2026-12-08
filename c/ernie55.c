/* ernie55.c — Baidu ERNIE 5.5 Flash (`ernie5_5_moe`) on the CPU.
 *
 * ERNIE 5.5 is a DeepSeek-V4 hybrid, so what it shares with deepseek_v41.c (the safetensors reader, the FP8 trunk
 * read as the checkpoint stores it, the MXFP4 experts streamed through moe_expert_store.h's cache and multiplied by
 * quant.h's matmul_mxfp4, the window ring and the compressor of the HCA layers, the indexer's top-k, mHC's
 * Sinkhorn) is that engine's code. What differs is ERNIE's, and docs/ernie55-port-notes.md lists it:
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
 * CUDA build runs this on the CPU and says so) and several conversations at once (KV_SLOTS). The reference mode
 * takes token ids, as the reference does; SERVE=1 speaks the serve protocol through moe_serve.h, with ERNIE's
 * tokenizer.json (tok.h) and the checkpoints and state file of E55_* (moe_serve.h).
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <errno.h>
#include <time.h>
#ifdef __GLIBC__
#include <malloc.h>      /* malloc_trim: a freed trunk's heap pages back to the kernel */
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#include "cpu_check.h"   /* the processor runs what this build assumes, or it says so */
#include "cli_args.h"
#include "compat.h"
#include "json.h"
#include "st.h"
#include "quant.h"
#include "mxfp4_rows.h"        /* the routed experts the CPU computes in one region (E55_FP4_KERNEL) */
#include "sparse_attn.h"
#include "omp_tune.h"
#include "hyper_connections.h"
#include "vk_tier.h"           /* the routed experts on the device (vk_tier.c); its inline stubs without VK=1 */
#ifdef COLI_VULKAN
#include "backend_vulkan.h"
#include "vk_chain.h"
#include "route_trace.h"       /* the tier's expert history (.coli_usage), kept while it is on */
#endif
#if defined(COLI_VULKAN) && defined(__linux__)
#define MES_VRAMIO 1   /* the tier's reads from a drive into the device's memory (mes_raw_*, e55_tier_start) */
#endif
#include "moe_expert_store.h"   /* the routed experts' cache, reads, replicas and RAM guard */
#include "moe_serve.h"         /* the serve protocol, its checkpoints and the idle reply */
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

/* Every matrix wm_load read, by name (E55_HOST_TRUNK, e55_trunk_drop): one the dense chain holds on the device can
 * leave the RAM and come back from its file when the CPU needs it after all. */
typedef struct { WM *w; char name[192]; int gone; } E55Mat;
static E55Mat *g_mats;
static int g_nmats, g_cmats;
static void e55_mat_note(WM *w, const char *name) {
    for (int i = 0; i < g_nmats; i++)
        if (g_mats[i].w == w) return;
    if (g_nmats == g_cmats) {
        g_cmats = g_cmats ? 2 * g_cmats : 1024;
        g_mats = realloc(g_mats, (size_t)g_cmats * sizeof *g_mats);
        if (!g_mats) { fprintf(stderr, "OOM allocating the matrix list\n"); exit(1); }
    }
    g_mats[g_nmats].w = w;
    snprintf(g_mats[g_nmats].name, sizeof g_mats[g_nmats].name, "%s", name);
    g_mats[g_nmats++].gone = 0;
}

/* `name` is the full tensor name; its scale is `name` + "_scale_inv" whether or not it ends in ".weight"
 * (`linear_o_group_proj` has no suffix: its scale is `linear_o_group_proj_scale_inv`). */
static void wm_load(shards *S, WM *w, const char *name, int O, int I) {
    e55_mat_note(w, name);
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

/* One routed expert is six tensors: three matrices in the checkpoint's MXFP4 packing and their UE8M0 group scales,
 * which matmul_mxfp4 reads as they are. e55_locate names them in this order, their place in a slot (MesSlot.part);
 * the cache, its reads and the replicas they are split over are moe_expert_store.h's (Model.es). */
#define E55_EXPERT_TENSORS 6
enum { EW1, ES1, EW3, ES3, EW2, ES2 };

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
    MesStore es;                /* the routed experts: caches and reads */
    double t_expert, t_attn;
    /* disjoint from t_expert, t_attn and the store's t_disk: the FFN's dense matrices and mHC (t_dense), the final
     * collapse, norm, lm_head and multimax (t_head), the wait for the device tier's batch (t_tier) */
    double t_dense, t_head, t_tier;
    uint64_t forwards;
    uint64_t dec_routes, dec_dev;   /* a decode step's routed experts, and those the device tier computed */
    float *rope_hca, *rope_mla;
    int pos;
    int kv_hw;                  /* the highest position the caches were written for since a reset */
    kv_prefix kvp;              /* the ids the state was built from (moe_serve.h's prefix reuse) */
    /* the dense chain's in-frame steps (ernie55_chain.h) hold the tier's promotions (vkt_note) to the step's end:
     * a promotion may evict a resident that a frame already recorded reads by address */
    struct { int layer, eid; const MesSlot *s; } *notes;
    int nnotes, cnotes, note_hold;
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

/* MesStore.locate: the six tensors of one expert, each with the part of the slot it lands in. A part's window is
 * sized from the config (moe_intermediate_size x moe_latent_size in MXFP4): a tensor that declares other bytes is
 * refused. must = 0: 0 when one is missing. */
static int e55_locate(void *ctx, int layer, int eid, MesRead *out, int must) {
    static const char *const mat[3] = {"w1", "w3", "w2"};
    static const char *const leaf[2] = {"weight", "weight_scale_inv"};
    Model *m = ctx;
    char name[192];
    int n = 0, ok = 1;
    for (int i = 0; ok && i < 3; i++)
        for (int f = 0; ok && f < 2; f++) {
            snprintf(name, sizeof(name), "model.layers.%d.block_sparse_moe.experts.%d.%s.%s", layer, eid, mat[i],
                     leaf[f]);
            const st_tensor *t = st_find(&m->S, name);
            if (!t && must) st_die_missing(&m->S, name);
            ok = t != NULL;
            if (ok) {
                out[n] = (MesRead){.t = t, .part = 2 * i + f, .cap = expert_part_bytes(&m->c, 2 * i + f), .exact = 1,
                                   .tag = -1};
                n++;
            }
        }
    return ok ? n : 0;
}

/* The store's view of the device tier (vk_tier.h's stubs without VK=1): a slot whose expert the device holds goes
 * first, a guess the device computes is not read into RAM, and lazy reads wait while reads into the device's
 * memory are out. */
static int e55_ram_first(void *ctx, int layer, int eid) { (void)ctx; return vkt_ram_first(layer, eid); }
static void e55_ram_gave(void *ctx) { (void)ctx; vkt_ram_gave(); }
static int e55_tier_holds(void *ctx, int layer, int eid) { (void)ctx; return vkt_ready() && vkt_resident(layer, eid); }
static int e55_device_reads(void *ctx) { (void)ctx; return vkt_rd_busy(); }

/* The store for this checkpoint (E55_* settings): every layer's cache, the replicas (COLI_MODEL_MIRROR, before the
 * first expert read, so nothing is pulled from the primary by the time they exist), the readers, which route by
 * the replicas' split, and the heat. */
static void e55_store_open(Model *m, const char *snap) {
    MesStore *st = &m->es;
    st->env = "E55"; st->tag = "[ernie55]"; st->S = &m->S; st->ctx = m;
    st->n_layers = st->n_main = m->c.n_layers;
    st->n_experts = m->c.n_routed; st->topk = m->c.n_activated;
    for (int part = 0; part < E55_EXPERT_TENSORS; part++) st->part_bytes[part] = expert_part_bytes(&m->c, part);
    st->locate = e55_locate;
    st->ram_first = e55_ram_first; st->ram_gave = e55_ram_gave; st->elsewhere = e55_tier_holds;
    st->device_reads = e55_device_reads;
    mes_init(st);
    mes_mirror_setup(st, snap);
    mes_readers_start(st);
    mes_heat_alloc(st);
}

/* The host RAM a forward of n rows takes beside the weights and the cache: its own buffers a row (the streams and
 * their copy, a sublayer's input and output, the hc mixes) and a MoE step's over all of them (the latent and its
 * sum, each draw's contribution and the tier's row of it, as moe_latent and the dense chain's layer by layer hold
 * them); the sublayers' other scratch is not counted. */
static double e55_forward_bytes(const Cfg *c, int n) {
    const size_t hc = (size_t)c->hc_mult, row = 2 * hc * (size_t)c->dim + 2 * (size_t)c->dim + hc + hc * hc;
    const size_t moe = (2 + 2 * (size_t)c->n_activated) * (size_t)c->moe_latent + (size_t)c->dim + 2 * hc + hc * hc;
    return (double)n * (double)((row + moe) * sizeof(float));
}

/* The expert cache's slots a layer when the command line leaves it to the engine (0): the host RAM free once the
 * trunk is loaded (MemAvailable; with RAM_GB at most RAM_GB less what the process holds, mes_cap_room), less what
 * the engine still takes beside the cache (a prompt forward of E55_AUTO_ROWS rows with its sublayers' scratch,
 * about four times e55_forward_bytes, and E55_RAM_KEEP_GB for the rest: the KV caches as a context fills them, the
 * device's staging, other programs), into slots of every MoE layer; one token's route at least, every expert at
 * most. */
#define E55_AUTO_ROWS 2048
static int e55_cap_auto(Model *m) {
    const Cfg *c = &m->c;
    const char *e = getenv("E55_RAM_KEEP_GB");
    const double keep = (e && atof(e) >= 0 ? atof(e) : 4.0) * 1073741824.0;
    const double scratch = 4.0 * e55_forward_bytes(c, E55_AUTO_ROWS) + MES_CAP_KEEP;
    const double room = mes_cap_room(&m->es) - keep - scratch;
    const double per = (double)mes_slot_bytes(&m->es) * (double)(c->n_layers - c->first_dense);
    int cap = room > per ? (int)(room / per) : 0;
    if (cap < c->n_activated) cap = c->n_activated;
    if (cap > c->n_routed) cap = c->n_routed;
    fprintf(stderr, "[ernie55] expert cache sized from the free RAM: %d slots a layer (%.1f GiB free beside the "
                    "trunk, %.1f kept for a prompt's forward and E55_RAM_KEEP_GB=%.1f); a cap on the command line "
                    "overrides\n", cap, (room + keep + scratch) / 1073741824.0, scratch / 1073741824.0,
            keep / 1073741824.0);
    return cap;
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

/* A DSA layer's kv_b_proj per head [qk_nope rows | v rows] x kv_lora, split into k_b and v_b once and kept in f32. */
static void dsa_kvb_load(Model *m, int i) {
    const Cfg *c = &m->c;
    Layer *l = &m->L[i];
    const int H = c->mla_heads, L = c->mla_kv_lora, nope = c->mla_nope, vd = c->mla_v;
    char name[192];
    snprintf(name, sizeof name, "model.layers.%d.self_attn.kv_b_proj.weight", i);
    WM kvb;
    wm_load(&m->S, &kvb, name, H * (nope + vd), L);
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

/* Returns the expert cache's slots a layer: ecap, or the free RAM's (e55_cap_auto) when ecap is 0. */
static int model_load(Model *m, const char *snap, int ecap) {
    Cfg *c = &m->c;
    cfg_load(c, snap);
    const char *extra_dirs = getenv("COLI_MODEL_DIRS");
    st_init_multi(&m->S, snap, (extra_dirs && *extra_dirs) ? extra_dirs : NULL);
    e55_store_open(m, snap);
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
            dsa_kvb_load(m, i);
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

    m->rope_hca = rope_table(c->rope_dim, c->max_positions, c->compress_rope_theta, c->hca_yarn, c->rope_factor,
                             c->original_seq_len, c->beta_fast, c->beta_slow);
    m->rope_mla = rope_table(c->mla_rope, c->max_positions, c->rope_theta, 0, 1.0f, 0, 0, 0);
    m->pos = 0;
    kv_prefix_alloc(&m->kvp, c->max_positions);
    if (ecap <= 0) ecap = e55_cap_auto(m);
    /* E55_CAP_DECODE: the slots past ecap are decode's (mes_cap_grow, at the first decode step) */
    for (int i = c->first_dense; i < c->n_layers; i++) {
        mes_cache_init(&m->es, i, mes_cap_top(&m->es, ecap), m->es.part_bytes);
        m->es.cache[i].cap = m->es.cache[i].base = ecap;
    }
    return ecap;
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
static void expert_rows(Model *m, const MesSlot *s, const float *z, int rows, float *down) {
    const Cfg *c = &m->c;
    const int inter = c->moe_inter, lat = c->moe_latent;
    float *g = xmalloc((size_t)rows * inter * sizeof(float), "expert gate");
    float *u = xmalloc((size_t)rows * inter * sizeof(float), "expert up");
    double started = now_s();
    matmul_mxfp4(g, z, s->part[EW1], s->part[ES1], rows, lat, inter);
    matmul_mxfp4(u, z, s->part[EW3], s->part[ES3], rows, lat, inter);
    situ_into(c, g, u, (int64_t)rows * inter);
    matmul_mxfp4(down, g, s->part[EW2], s->part[ES2], rows, inter, lat);
    m->t_expert += now_s() - started;
    free(u); free(g);
}

/* Experts multiplied per batch: at most the cache's slots, so a step's batch never evicts itself. */
#define MOE_EXPERT_BATCH 32
#define MOE_ROW_CHUNK 1024

/* E55_FP4_KERNEL (1 unless 0): the routed experts the CPU computes go through mxfp4_rows.h, as deepseek_v41's
 * V41_FP4_KERNEL, a batch's landed experts in one parallel region (gate and up rows with their SiTU-GLU, then the
 * down rows with the routing weight) instead of three regions an expert with the activation, the gather and the
 * weighting serial between them; an expert with several rows decodes its weights once for all of them. The values
 * are matmul_mxfp4's and situ_into's, bit for bit. */
static int e55_fp4_kernel(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("E55_FP4_KERNEL");
        on = !(e && *e == '0');
    }
    return on;
}
/* Rows a region's experts hold together at most: its gate and up scratch is 16 KB a row. */
#define E55_FP4_ROWS 256
/* Bytes of weights a one-row call asks for ahead of its position (deepseek_v41's V41_FP4_AHEAD default) */
#define E55_FP4_AHEAD 2048

/* The experts slot[order[j0 .. j1)] in one parallel region, each over the draws that chose it (head, next, count by
 * the batch's rank): contrib[d] = weights[d] x expert(z row of d), read where they lie and written where they go. */
static void experts_fp4(Model *m, MesSlot *const *slot, const int *order, int j0, int j1, const int *head,
                        const int *next, const int *count, const float *z, const float *weights, float *contrib) {
    const Cfg *c = &m->c;
    const int lat = c->moe_latent, inter = c->moe_inter, K = c->n_activated, ne = j1 - j0;
    const float beta = c->situ_beta, lbeta = c->situ_lbeta;
    /* per expert: its first row, and its first call of the gate/up and of the down loop */
    int at[MOE_EXPERT_BATCH + 1], gu[MOE_EXPERT_BATCH + 1], dn[MOE_EXPERT_BATCH + 1];
    at[0] = gu[0] = dn[0] = 0;
    for (int e = 0; e < ne; e++) {
        const int cnt = count[order[j0 + e]], step = mx4r_chunk(cnt);
        at[e + 1] = at[e] + cnt;
        gu[e + 1] = gu[e] + (inter + step - 1) / step;
        dn[e + 1] = dn[e] + (lat + step - 1) / step;
    }
    const int rows = at[ne];
    float *hid = xmalloc((size_t)rows * inter * 2 * sizeof(float), "expert gate and up");
    float **row = xmalloc((size_t)rows * 4 * sizeof(*row), "expert rows");
    float **hr = row, **ur = row + rows, **yr = row + 2 * rows;
    const float **xr = (const float **)(row + 3 * rows);
    float *wd = xmalloc((size_t)rows * sizeof(float), "expert row weights");
    for (int e = 0; e < ne; e++) {
        int r = at[e];
        for (int d = head[order[j0 + e]]; d >= 0; d = next[d], r++) {
            xr[r] = z + (size_t)(d / K) * lat;
            yr[r] = contrib + (size_t)d * lat;
            wd[r] = weights[d];
            hr[r] = hid + (size_t)r * inter;
            ur[r] = hid + (size_t)(rows + r) * inter;
        }
    }
    const double started = now_s();
    #pragma omp parallel
    {
        float acc[MX4R_ACC_FLOATS] __attribute__((aligned(32)));
        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < gu[ne]; i++) {
            int e = 0;
            while (gu[e + 1] <= i) e++;
            const MesSlot *s = slot[order[j0 + e]];
            const int cnt = at[e + 1] - at[e], step = mx4r_chunk(cnt);
            const int o0 = (i - gu[e]) * step, o1 = o0 + step < inter ? o0 + step : inter;
            mx4r_rows(hr + at[e], xr + at[e], s->part[EW1], s->part[ES1], cnt, lat, o0, o1, acc, E55_FP4_AHEAD);
            mx4r_rows(ur + at[e], xr + at[e], s->part[EW3], s->part[ES3], cnt, lat, o0, o1, acc, E55_FP4_AHEAD);
            for (int r = at[e]; r < at[e + 1]; r++)
                for (int o = o0; o < o1; o++) hr[r][o] = situ_one(hr[r][o], ur[r][o], beta, lbeta);
        }
        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < dn[ne]; i++) {
            int e = 0;
            while (dn[e + 1] <= i) e++;
            const MesSlot *s = slot[order[j0 + e]];
            const int cnt = at[e + 1] - at[e], step = mx4r_chunk(cnt);
            const int o0 = (i - dn[e]) * step, o1 = o0 + step < lat ? o0 + step : lat;
            mx4r_rows(yr + at[e], (const float *const *)hr + at[e], s->part[EW2], s->part[ES2], cnt, inter, o0, o1,
                      acc, E55_FP4_AHEAD);
            for (int r = at[e]; r < at[e + 1]; r++) {
                const float w = wd[r];
                for (int o = o0; o < o1; o++) yr[r][o] = w * yr[r][o];
            }
        }
    }
    m->t_expert += now_s() - started;
    free(wd); free(row); free(hid);
}

/* ------------------------------------------------- the device expert tier --
 * The routed experts on the Vulkan device (COLI_VULKAN=1 in a VK=1 build; vk_tier.h, the inline stubs without it):
 * the hottest experts resident in the device's memory, warm-started from the expert history (.coli_usage beside
 * the checkpoint, or COLI_USAGE), a big prompt step's cold ones streamed through its slots, and with COLI_VK_VRAMIO
 * read from the drives straight into them. An expert is the checkpoint's MXFP4 rows and UE8M0 scales as the cache
 * slot holds them (VKT_SRC_MXFP4_E8M0), in the 2048-wide latent space, with ERNIE's SiTU-GLU (VKT_ACT_SITU). */
static int g_vk_ready;              /* COLI_VULKAN=1 opened a device */
/* E55_STREAM_AHEAD (1 unless 0): a big prompt step's streamed experts are read ahead into the RAM cache in the order
 * the tier will ask for them (VktConfig.ready and .plan, mes_plan), while the device computes the ones before and,
 * layer by layer (ernie55_chain.h, e55c_ahead), while the layer's other chunks run; set once the tier is up */
static int g_e55_sa_on;
#ifdef COLI_VULKAN
static char g_e55_usage[2100];      /* the tier's history file; empty: none kept */
static void e55_usage_save(void) { if (g_e55_usage[0]) rt_save(g_e55_usage, 1); }
#endif

static VktExpertSrc e55_slot_src(const MesSlot *s) {
    return (VktExpertSrc){s->part[EW1], s->part[EW3], s->part[EW2], s->part[ES1], s->part[ES3], s->part[ES2]};
}

/* The tier's promotion of an expert the CPU computed from slot s, or kept for e55_notes_flush while m->note_hold. */
static void e55_note(Model *m, int layer, int eid, const MesSlot *s) {
    if (m->note_hold) {
        if (m->nnotes == m->cnotes) {
            const int nc = m->cnotes ? 2 * m->cnotes : 1024;
            void *n = realloc(m->notes, (size_t)nc * sizeof(*m->notes));
            if (!n) return;   /* a promotion skipped: the expert stays the CPU's */
            m->notes = n;
            m->cnotes = nc;
        }
        m->notes[m->nnotes].layer = layer;
        m->notes[m->nnotes].eid = eid;
        m->notes[m->nnotes++].s = s;
        return;
    }
    VktExpertSrc src = e55_slot_src(s);
    vkt_note(layer, eid, &src);
}
/* The promotions held, in their order, each while its slot still holds the expert (a later read may have taken it). */
static void e55_notes_flush(Model *m) {
    for (int i = 0; i < m->nnotes; i++)
        if (m->notes[i].s->eid == m->notes[i].eid) {
            VktExpertSrc src = e55_slot_src(m->notes[i].s);
            vkt_note(m->notes[i].layer, m->notes[i].eid, &src);
        }
    m->nnotes = 0;
}

/* The draws want[d] (NULL: every one) of `rows` latent rows z, expert-major from the cache's slots: contrib[d] =
 * weights[d] x expert(z row). Every expert the CPU computed passes its slot to the tier, which may take it. */
static void experts_cpu(Model *m, int layer, const float *z, int rows, const int *chosen, const float *weights,
                        const uint8_t *want, float *contrib) {
    const int K = m->c.n_activated, lat = m->c.moe_latent, draws = rows * K;
    /* the distinct experts, each with the draws that chose it */
    int *uniq = xmalloc((size_t)draws * 5 * sizeof(int), "routed expert set");
    int *head = uniq + draws, *tail = head + draws, *count = tail + draws, *next = count + draws;
    int n_uniq = 0;
    for (int d = 0; d < draws; d++) {
        int at = -1;
        if (want && !want[d]) continue;
        for (int u = 0; u < n_uniq && at < 0; u++) if (uniq[u] == chosen[d]) at = u;
        next[d] = -1;
        if (at < 0) { at = n_uniq++; uniq[at] = chosen[d]; head[at] = d; count[at] = 0; }
        else next[tail[at]] = d;
        tail[at] = d;
        count[at]++;
    }
    int most = 1;
    for (int u = 0; u < n_uniq; u++) if (count[u] > most) most = count[u];
    const int fp4 = e55_fp4_kernel() && mx4r_ok(lat) && mx4r_ok(m->c.moe_inter);
    float *gathered = fp4 ? NULL : xmalloc((size_t)most * lat * sizeof(float), "expert inputs");
    float *down = fp4 ? NULL : xmalloc((size_t)most * lat * sizeof(float), "expert outputs");
    /* at most the cache's slots a batch beside those reads still fill (a guess's, a plan's), so it never evicts
     * itself; the resident first, then the guesses still landing, then the misses as they land: only the wait
     * moves, each draw's contribution is the same */
    const MesCache *cache = &m->es.cache[layer];
    int busy = 0;
    for (int i = 0; i < cache->n; i++) busy += cache->slot[i].pf_pend > 0 || cache->slot[i].sa;
    int step = cache->cap - busy < MOE_EXPERT_BATCH ? cache->cap - busy : MOE_EXPERT_BATCH;
    if (step < 1) step = 1;
    const int async = mes_async(&m->es), tier = vkt_ready();
    for (int u0 = 0; u0 < n_uniq; u0 += step) {
        const int ne = n_uniq - u0 < step ? n_uniq - u0 : step;
        MesSlot *slot[MOE_EXPERT_BATCH];
        int pend[MOE_EXPERT_BATCH], state[MOE_EXPERT_BATCH], order[MOE_EXPERT_BATCH], no = 0;
        mes_slots(&m->es, layer, uniq + u0, ne, slot, async ? pend : NULL, state);
        for (int ready = 0; ready < 3; ready++)
            for (int u = 0; u < ne; u++)
                if ((async ? state[u] : 0) == ready) order[no++] = u;
        for (int j = 0, j1; j < ne; j = j1) {
            const int u = order[j];
            if (async && state[u] == 1) mes_prefetch_wait(&m->es, slot[u]);
            if (async && state[u] == 2) mes_wait(&m->es, pend, u);
            j1 = j + 1;
            if (fp4) {
                /* the experts after it whose bytes are there already join its region, in their order */
                int rows_in = count[u0 + u], more = 1;
                while (more && j1 < ne) {
                    const int v = order[j1];
                    more = rows_in + count[u0 + v] <= E55_FP4_ROWS &&
                           mes_landed(&m->es, slot[v], &pend[v], async ? state[v] : 0);
                    if (more) {
                        rows_in += count[u0 + v];
                        j1++;
                    }
                }
                experts_fp4(m, slot, order, j, j1, head + u0, next, count + u0, z, weights, contrib);
            } else {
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
            }
            for (int q = j; q < j1; q++) {
                const int v = order[q];
                /* the draws after an expert's first found it resident */
                m->es.hits += (uint64_t)(count[u0 + v] - 1);
                if (tier) e55_note(m, layer, uniq[u0 + v], slot[v]);
            }
        }
    }
    free(down); free(gathered); free(uniq);
}

/* COLI_VK_VRAMIO_KEEP (default 1), with COLI_VK_VRAMIO_DECODE, as deepseek_v41.c reads it: an expert the tier read
 * into a raw slot for a decode step is read into the RAM cache too, lazily behind the device's reads (1), at once
 * (2), only when the cache would keep it (3), or not at all (0); 4: one read an expert, the cache's when it would
 * keep it (the CPU computes it), else the device's alone. */
static int e55_rd_keep(void) {
    static int k = -1;
    if (k < 0) {
        const char *e = getenv("COLI_VK_VRAMIO_KEEP");
        k = !e || !*e ? 1 : *e >= '0' && *e <= '4' ? *e - '0' : 1;
    }
    return k;
}

/* The routed experts of `rows` latent rows z (draw d = r*K + k: chosen[d], weights[d]), summed per row in rank
 * order into zs, then latent_norm. The device tier takes the experts it holds (and a prompt step's it streams, a
 * decode step's it reads into raw slots) as one batch while the CPU computes the others; the shared expert of x
 * (when given) runs on the CPU meanwhile. The sum's order is the ranks' whoever computed a draw. */
static void moe_latent(Model *m, int layer, const float *z, int rows, const int *chosen, const float *weights,
                       const float *x, float *shared, float *zs) {
    const Cfg *c = &m->c;
    Layer *l = &m->L[layer];
    const int K = c->n_activated, lat = c->moe_latent, draws = rows * K;
    uint8_t *taken = xcalloc((size_t)draws * 3, 1, "device draws"), *want = taken + draws, *raw = want + draws;
    const float **dev = xcalloc((size_t)draws, sizeof(*dev), "device rows");
    float *contrib = xmalloc((size_t)draws * lat * sizeof(float), "expert contributions");
    const int tier = vkt_ready(), rd = tier && rows == 1 && vkt_rd_on();
    int ndev = 0;
    if (tier) {
        double t0 = now_s();
#ifdef COLI_VULKAN
        for (int r = 0; r < rows; r++) rt_count(layer, chosen + (size_t)r * K, K);
#endif
        ndev = vkt_issue(layer, z, rows, K, chosen, taken);
        m->t_tier += now_s() - t0;
        for (int d = 0; d < draws; d++) if (taken[d]) mes_mark(&m->es, layer, chosen[d]);
        /* E55_STREAM_AHEAD: the plan's slots the tier did not take are the cache's again (a read still in flight
         * lands as a guess's), so the CPU's experts below find them and take their victims as without a plan */
        if (m->es.plan.layer == layer) mes_plan_end(&m->es);
    }
    for (int d = 0; d < draws; d++) want[d] = !taken[d];
    if (rd && vkt_rd_take(layer, z, rows, K, chosen, NULL, want, raw)) {
        /* the cache's heat as after the CPU's route: its copy is not the coldest slot at the next eviction */
        for (int d = 0; d < draws; d++)
            if (raw[d]) {
                want[d] = 0; taken[d] = 1;
                mes_mark(&m->es, layer, chosen[d]); mes_heat_note(&m->es, layer, chosen[d]);
            }
    }
    experts_cpu(m, layer, z, rows, chosen, weights, want, contrib);
    if (rd) {   /* the second batch beside the shared expert when its reads are whole already */
        vkt_rd_cpu_done();
        if (vkt_rd_poll()) vkt_rd_issue(taken, 0);
    }
    if (shared) {
        double t0 = now_s();
        glu_rows(c, &l->sh_w1, &l->sh_w3, &l->sh_w2, x, rows, shared);
        m->t_dense += now_s() - t0;
    }
    if (rd) {
        int keep[MOE_TOPK_MAX], nkeep = 0, back = 0;
        const int how = e55_rd_keep();
        double t0 = now_s();
        vkt_rd_issue(taken, 1);
        m->t_tier += now_s() - t0;
        for (int d = 0; d < draws; d++) {
            if (raw[d] && taken[d] &&
                (how == 1 || how == 2 || (how == 3 && mes_ram_keeps(&m->es, layer, chosen[d], 1))))
                keep[nkeep++] = chosen[d];
            raw[d] = raw[d] && !taken[d];   /* its read failed: the CPU's */
            back += raw[d];
        }
        if (back) experts_cpu(m, layer, z, rows, chosen, weights, raw, contrib);
        if (nkeep) mes_prefetch(&m->es, layer, keep, nkeep, 0, how != 2);
    }
    ndev = 0;
    for (int d = 0; d < draws; d++) ndev += taken[d];
    if (rows == 1) m->dec_dev += (uint64_t)ndev;
    if (ndev) {
        double t0 = now_s();
        const int joined = vkt_join(dev);
        m->t_tier += now_s() - t0;
        if (!joined) {   /* a batch failed (the tier stops): those draws here */
            experts_cpu(m, layer, z, rows, chosen, weights, taken, contrib);
            memset(taken, 0, (size_t)draws);
        }
    }
    #pragma omp parallel for schedule(static) if (rows > 1)
    for (int r = 0; r < rows; r++) {
        float *zr = zs + (size_t)r * lat;
        for (int i = 0; i < lat; i++) zr[i] = 0.0f;
        for (int k = 0; k < K; k++) {
            const int d = r * K + k;
            if (taken[d]) {
                const float w = weights[d], *src = dev[d];
                for (int i = 0; i < lat; i++) { const float v = w * src[i]; zr[i] += v; }
            } else {
                const float *src = contrib + (size_t)d * lat;
                for (int i = 0; i < lat; i++) zr[i] += src[i];
            }
        }
        if (c->latent_norm) rms_into(zr, zr, l->latent_norm.w, lat, c->norm_eps);
    }
    free(contrib); free(dev); free(taken);
}

/* The routing of `rows` rows from the two routers' logits l0, l1 (row r at r * ls each). */
static void moe_route_rows(const Cfg *c, const Layer *l, const float *l0, const float *l1, int ls, int rows,
                           int *chosen, float *weights) {
    const int E = c->n_routed, K = c->n_activated;
    float *scores = xmalloc((size_t)rows * E * sizeof(float), "router scores");
    #pragma omp parallel for schedule(static) if (rows > 1)
    for (int r = 0; r < rows; r++)
        moe_route(c, l, l0 + (size_t)r * ls, l1 + (size_t)r * ls, scores + (size_t)r * E, chosen + (size_t)r * K,
                  weights + (size_t)r * K);
    free(scores);
}

/* Ernie5_5MoE: routing, fc1 into the latent space, the routed experts weighted and summed there, latent_norm
 * and fc2 after the sum (non-linear, so never per expert), plus the shared expert on the original hidden. With
 * the tier streaming a prompt step's cold experts, the whole step is one block, so each expert's rows meet in one
 * GEMM. */
static void moe_run(Model *m, int layer, const float *x, int n, float *out) {
    const Cfg *c = &m->c;
    Layer *l = &m->L[layer];
    const int dim = c->dim, E = c->n_routed, K = c->n_activated, lat = c->moe_latent;
    const double wall0 = now_s(), expert0 = m->t_expert, disk0 = m->es.t_disk, tier0 = m->t_tier;
    const double dense0 = m->t_dense;
    const int block = vkt_ready() ? vkt_step_rows(n, MOE_ROW_CHUNK) : MOE_ROW_CHUNK;
    if (n == 1) m->dec_routes += (uint64_t)K;
    for (int r0 = 0; r0 < n; r0 += block) {
        const int rows = n - r0 < block ? n - r0 : block, draws = rows * K;
        const float *xc = x + (size_t)r0 * dim;
        float *outc = out + (size_t)r0 * dim;
        float *l0 = xmalloc((size_t)rows * E * sizeof(float), "router logits");
        float *l1 = xmalloc((size_t)rows * E * sizeof(float), "router logits");
        int *chosen = xmalloc((size_t)draws * sizeof(int), "routed experts");
        float *weights = xmalloc((size_t)draws * sizeof(float), "routing weights");
        wm_mul(l0, &l->router0, xc, rows);
        wm_mul(l1, &l->router1, xc, rows);
        moe_route_rows(c, l, l0, l1, E, rows, chosen, weights);
        free(l1); free(l0);
        float *z = xmalloc((size_t)rows * lat * sizeof(float), "latent input");
        float *zs = xmalloc((size_t)rows * lat * sizeof(float), "latent sum");
        float *shared = xmalloc((size_t)rows * dim * sizeof(float), "shared expert");
        wm_mul(z, &l->fc1, xc, rows);
        moe_latent(m, layer, z, rows, chosen, weights, xc, shared, zs);
        wm_mul(outc, &l->fc2, zs, rows);
        for (int64_t i = 0; i < (int64_t)rows * dim; i++) outc[i] += shared[i];
        free(shared); free(zs); free(z); free(weights); free(chosen);
    }
    /* the shared expert counted itself (moe_latent) */
    m->t_dense += (now_s() - wall0) - (m->t_expert - expert0) - (m->es.t_disk - disk0) - (m->t_tier - tier0) -
                  (m->t_dense - dense0);
}

#ifdef COLI_VULKAN
#include "ernie55_chain.h"   /* the layers on the device: e55c_forward, e55c_head */
#endif

/* ---------------------------------------------------------- the host trunk -- *
 * E55_HOST_TRUNK (1 unless 0): with every layer of the dense chain on the device, the CPU never multiplies the
 * trunk's matrices, yet their RAM copies held 10 GB beside the device's. They go (e55_trunk_drop), and the expert
 * cache takes the RAM (mes_cap_add): on 62 GB the cache held 95 slots a layer with them. A forward the CPU runs
 * after all (the chain declines it, the device is lost) reads them from their files again first, the cache giving
 * that RAM back (e55_trunk_back). */
static size_t g_trunk_gone;   /* bytes of matrices freed in RAM, to read again before the CPU multiplies them */
static size_t wm_bytes(const WM *w) {
    const size_t n = (size_t)w->O * (size_t)w->I;
    const size_t sc = w->bo && w->bi ? (size_t)((w->O + w->bo - 1) / w->bo) * (size_t)w->si * sizeof(float) : 0;
    return w->fmt == WM_FP8 ? n + sc : w->fmt == WM_BF16 ? 2 * n : 4 * n;
}
/* What was freed read again: `only` (the head for a CPU head), or NULL for every matrix (CPU layers). */
static void e55_trunk_back(Model *m, const WM *only) {
    if (!g_trunk_gone) return;
    const double t0 = now_s();
    size_t back = 0;
    for (int i = 0; i < g_nmats; i++)
        if (g_mats[i].gone && (!only || g_mats[i].w == only)) back += wm_bytes(g_mats[i].w);
    const size_t kvb = (size_t)m->c.mla_heads * (size_t)(m->c.mla_nope + m->c.mla_v) * (size_t)m->c.mla_kv_lora * 4;
    for (int i = 0; !only && i < m->c.n_layers; i++) back += m->L[i].dsa && !m->L[i].k_b ? kvb : 0;
    if (!back) return;
    mes_cap_give(&m->es, (double)back, 0);
    for (int i = 0; i < g_nmats; i++)
        if (g_mats[i].gone && (!only || g_mats[i].w == only)) {
            WM *w = g_mats[i].w;
            wm_load(&m->S, w, g_mats[i].name, w->O, w->I);
            g_mats[i].gone = 0;
        }
    for (int i = 0; !only && i < m->c.n_layers; i++)
        if (m->L[i].dsa && !m->L[i].k_b) dsa_kvb_load(m, i);
    fprintf(stderr, "[ernie55] host trunk: %.2f GiB of matrices read again for the CPU in %.1f s\n",
            back / 1073741824.0, now_s() - t0);
    g_trunk_gone = g_trunk_gone > back ? g_trunk_gone - back : 0;
}
#ifdef COLI_VULKAN
/* After the chain's start, before the tier's: the RAM copies of what the chain holds (its layers' matrices, DSA's
 * k_b and v_b, the head when the device has it) freed, their bytes the expert cache's. Returns the cache's slots a
 * layer, cap when nothing went. */
static int e55_trunk_drop(Model *m, int cap) {
    const char *e = getenv("E55_HOST_TRUNK");
    const E55Chain *ch = g_e55c;
    if ((e && *e == '0') || !ch || !ch->ok || ch->n < m->c.n_layers) return cap;
    const char *lo = (const char *)m->L, *hi = (const char *)(m->L + ch->n);
    size_t gone = 0;
    for (int i = 0; i < g_nmats; i++) {
        WM *w = g_mats[i].w;
        const int dev = ((const char *)w >= lo && (const char *)w < hi) || (w == &m->head && ch->head);
        if (!dev || !w->w) continue;
        gone += wm_bytes(w);
        free(w->w);
        free(w->s);
        w->w = NULL;
        w->s = NULL;
        g_mats[i].gone = 1;
    }
    const Cfg *c = &m->c;
    for (int i = 0; i < ch->n; i++)
        if (m->L[i].dsa && m->L[i].k_b) {
            gone += (size_t)c->mla_heads * (size_t)(c->mla_nope + c->mla_v) * (size_t)c->mla_kv_lora * sizeof(float);
            free(m->L[i].k_b);
            free(m->L[i].v_b);
            m->L[i].k_b = m->L[i].v_b = NULL;
        }
#ifdef __GLIBC__
    malloc_trim(0);   /* the heap's freed pages back to the kernel, the matrices below the mmap threshold's too */
#endif
    g_trunk_gone = gone;
    const int now = gone ? mes_cap_add(&m->es, (double)gone) : 0;
    fprintf(stderr, "[ernie55] host trunk: %.2f GiB of matrices the device holds freed in RAM (E55_HOST_TRUNK=0 "
                    "keeps them); the expert cache %d slots a layer, not %d\n", gone / 1073741824.0,
            now ? now : cap, cap);
    return now ? now : cap;
}
#endif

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

/* Continue the sequence by n tokens. logits: [n][vocab] with all_rows, else the last row only. A served prompt's
 * STOP or CANCEL (prompt_break.h, moe_serve.h ms_start) stops it between two layers: the position and the
 * kv_prefix record stay as they were, and the caller resets what the layers before the stop wrote. */
static void forward(Model *m, const int *ids, int n, float *logits, int all_rows) {
    const Cfg *c = &m->c;
    const int dim = c->dim, hc = c->hc_mult, start_pos = m->pos;
    if (start_pos + n > c->max_positions) {
        fprintf(stderr, "CONTEXT_EXCEEDED %d %d\n", start_pos + n, c->max_positions); exit(1); }
    if (start_pos + n > m->kv_hw) m->kv_hw = start_pos + n;
    /* E55_CAP_DECODE, E55_RAM_FREE_GB: a prompt's forward takes its host RAM from the expert cache's slots, a decode
     * step gives them back when other programs need the RAM, and the first step after either grows them again */
    if (n > 1) mes_cap_give(&m->es, e55_forward_bytes(c, n), n);
    else mes_decode_step(&m->es);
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
    /* the dense chain runs the layers it holds (all of them, or the first ones), the CPU the rest */
    int stopped = 0, first = 0;
#ifdef COLI_VULKAN
    first = e55c_forward(m, h, n, start_pos, all_rows);
    if (first < 0) { stopped = 1; first = c->n_layers; }
    else if (!first) e55c_lower(m, start_pos);   /* the CPU writes the state from start_pos */
#endif
    if (first < c->n_layers) e55_trunk_back(m, NULL);   /* CPU layers follow: their matrices back in RAM */
    for (int layer = first; layer < c->n_layers; layer++) {
        if (coli_prompt_break()) { stopped = 1; break; }
        Layer *l = &m->L[layer];
        float *swap = residual; residual = h; h = swap;
        double started = now_s();
        hc_pre_rows(c, &l->hc_attn_fn, &l->hc_attn_base, l->hc_attn_scale, &l->attn_norm, residual, post, comb,
                    branch_in, n);
        double mid = now_s();
        m->t_dense += mid - started;
        if (l->dsa) dsa_run(m, layer, branch_in, n, start_pos, branch_out);
        else hca_run(m, layer, branch_in, n, start_pos, branch_out);
        started = now_s();
        m->t_attn += started - mid;
        hc_post_rows(c, h, branch_out, residual, post, comb, n);
        swap = residual; residual = h; h = swap;
        hc_pre_rows(c, &l->hc_ffn_fn, &l->hc_ffn_base, l->hc_ffn_scale, &l->ffn_norm, residual, post, comb,
                    branch_in, n);
        if (layer < c->first_dense) glu_rows(c, &l->mlp_gate, &l->mlp_up, &l->mlp_down, branch_in, n, branch_out);
        m->t_dense += now_s() - started;
        if (layer >= c->first_dense) moe_run(m, layer, branch_in, n, branch_out);
        started = now_s();
        hc_post_rows(c, h, branch_out, residual, post, comb, n);
        m->t_dense += now_s() - started;
    }
    double head_started = now_s();
    const int t0 = all_rows ? 0 : n - 1, rows = stopped ? 0 : n - t0;
    #pragma omp parallel for schedule(static) if (rows > 1)
    for (int t = t0; t < t0 + rows; t++) {
        float *dst = branch_in + (size_t)(t - t0) * dim;
        hc_head_row(m, h + (size_t)t * hc * dim, dst);
        rms_into(dst, dst, m->norm.w, dim, c->norm_eps);
    }
    int on_device = 0;
#ifdef COLI_VULKAN
    on_device = rows && e55c_head(m, branch_in, rows, logits);
#endif
    if (rows && !on_device) {
        e55_trunk_back(m, &m->head);
        wm_mul(logits, &m->head, branch_in, rows);
    }
    #pragma omp parallel for schedule(static) if (rows > 1)
    for (int t = 0; t < rows; t++) multimax_row(m, logits + (size_t)t * c->vocab, c->vocab);
    m->t_head += now_s() - head_started;
    {   /* DUMP=<path>: every logits row this forward computed */
        static FILE *dump;
        static int dump_init;
        if (!dump_init) { const char *d = getenv("DUMP"); dump_init = 1; if (d && *d) dump = fopen(d, "wb"); }
        if (dump && rows) { fwrite(logits, sizeof(float), (size_t)rows * c->vocab, dump); fflush(dump); }
    }
    if (!stopped) {
        kv_prefix_record(&m->kvp, ids, start_pos, n);
        m->pos += n;
        m->forwards++;
#ifdef COLI_VULKAN
        if (n == 1) e55c_tier_step();
        else vkt_stream_lend();   /* decode streams nothing: the slots' room holds residents until the next prompt */
#endif
    }
    free(comb); free(post); free(branch_out); free(branch_in); free(residual); free(h);
}

static int *load_ids(jval *root, const char *key, int *count) {
    jval *v = json_get(root, key);
    if (!v || v->t != J_ARR) return NULL;
    int *out = xmalloc((size_t)(v->len ? v->len : 1) * sizeof(int), key);
    for (int i = 0; i < v->len; i++) out[i] = (int)v->kids[i]->num;
    *count = v->len;
    return out;
}

/* E55_PREFILL_CHUNK=k: the prompt goes through in forwards of k rows (1: one token at a time, the decode path; 0: one
 * forward). Unset: 16384, as deepseek_v41's V41_PREFILL_CHUNK on AMD: a forward's host RAM grows with its rows
 * (e55_forward_bytes, 0.4 MB a row), while the routed experts of a forward layer by layer are read once a layer, so
 * past a few thousand rows a longer forward saves little. */
static int prefill_chunk(void) {
    const char *e = getenv("E55_PREFILL_CHUNK");
    int k = e && *e ? atoi(e) : 16384;
    return k > 0 ? k : 0;
}

/* ---------------------------------------------------------------- serve ---- */

static void e55_forward(void *ctx, const int *ids, int n, float *logits) { forward(ctx, ids, n, logits, 0); }
static void e55_prefill_rows(void *ctx, const int *ids, int n, float *rows) { forward(ctx, ids, n, rows, 1); }

/* A served prompt, in E55_PREFILL_CHUNK's forwards; a STOP or CANCEL ends it at the forward it stopped in. */
static void e55_prefill(void *ctx, const int *ids, int n, float *logits) {
    const int step = prefill_chunk() ? prefill_chunk() : n;
    for (int at = 0; at < n && !coli_prompt_broken(); at += step)
        forward(ctx, ids + at, n - at < step ? n - at : step, logits, 0);
}

/* The state from nothing, as model_load leaves it: the rings empty, the compressor's groups zero, and every cache
 * row a sequence wrote zeroed (rows past the high-water mark never were). */
static void e55_reset(void *ctx, int rows) {
    Model *m = ctx;
    const Cfg *c = &m->c;
    const int hd = c->head_dim;
    for (int i = 0; i < c->n_layers; i++) {
        Layer *l = &m->L[i];
        const int ratio = c->compress_ratio[i];
        if (l->dsa) {
            memset(l->mla_cache, 0, (size_t)m->kv_hw * (c->mla_kv_lora + c->mla_rope) * sizeof(float));
            memset(l->idx_key, 0, (size_t)m->kv_hw * c->index_head_dim * sizeof(float));
        } else {
            memset(l->window, 0, (size_t)c->window * hd * sizeof(float));
            for (int k = 0; k < c->window; k++) l->window_pos[k] = -1;
            memset(l->ckv, 0, (size_t)(m->kv_hw / ratio) * hd * sizeof(float));
            memset(l->cstate_kv, 0, (size_t)ratio * hd * sizeof(float));
            memset(l->cstate_score, 0, (size_t)ratio * hd * sizeof(float));
        }
    }
    m->kv_hw = 0;
    m->pos = 0;
    /* paired with the reset: whoever drops the state also forgets what it was built from */
    kv_prefix_clear(&m->kvp);
#ifdef COLI_VULKAN
    e55c_lower(m, 0);   /* the device's copies follow the host's */
#endif
}

/* A checkpoint after `len` positions. An HCA layer: its window ring and the positions it holds, the latents of
 * the groups closed by then, and the compressor's group still filling, whose slots for the positions past the last
 * closed group the next positions complete (the group is pooled only when its last slot lands). A DSA layer: the
 * latent rows and the indexer keys of the first `len` positions. */
typedef struct {
    float **window, **ckv, **cstate_kv, **cstate_score, **mla, **ikey;
    int **window_pos;
} E55Ckpt;

static void e55_ckpt_free(const Cfg *c, E55Ckpt *k) {
    float **rows[6] = { k->window, k->ckv, k->cstate_kv, k->cstate_score, k->mla, k->ikey };
    for (int r = 0; r < 6; r++) {
        for (int i = 0; rows[r] && i < c->n_layers; i++) free(rows[r][i]);
        free(rows[r]);
    }
    for (int i = 0; k->window_pos && i < c->n_layers; i++) free(k->window_pos[i]);
    free(k->window_pos); free(k);
}

/* MsEngine.ckpt_new: sized from the config once, so a store is a copy; NULL when unaffordable. The pages a store
 * never reaches are never touched, so a checkpoint costs the rows it holds. */
static void *e55_ckpt_new(void *ctx) {
    const Model *m = ctx;
    const Cfg *c = &m->c;
    const int n = c->n_layers, hd = c->head_dim, P = c->max_positions;
    E55Ckpt *k = calloc(1, sizeof *k);
    if (!k) return NULL;
    k->window = calloc((size_t)n, sizeof(float *));
    k->window_pos = calloc((size_t)n, sizeof(int *));
    k->ckv = calloc((size_t)n, sizeof(float *));
    k->cstate_kv = calloc((size_t)n, sizeof(float *));
    k->cstate_score = calloc((size_t)n, sizeof(float *));
    k->mla = calloc((size_t)n, sizeof(float *));
    k->ikey = calloc((size_t)n, sizeof(float *));
    int ok = k->window && k->window_pos && k->ckv && k->cstate_kv && k->cstate_score && k->mla && k->ikey;
    for (int i = 0; ok && i < n; i++) {
        const int ratio = c->compress_ratio[i];
        if (m->L[i].dsa) {
            k->mla[i] = calloc((size_t)P * (c->mla_kv_lora + c->mla_rope), sizeof(float));
            k->ikey[i] = calloc((size_t)P * c->index_head_dim, sizeof(float));
            ok = k->mla[i] && k->ikey[i];
        } else {
            k->window[i] = calloc((size_t)c->window * hd, sizeof(float));
            k->window_pos[i] = calloc((size_t)c->window, sizeof(int));
            k->ckv[i] = calloc((size_t)(P / ratio + 1) * hd, sizeof(float));
            k->cstate_kv[i] = calloc((size_t)ratio * hd, sizeof(float));
            k->cstate_score[i] = calloc((size_t)ratio * hd, sizeof(float));
            ok = k->window[i] && k->window_pos[i] && k->ckv[i] && k->cstate_kv[i] && k->cstate_score[i];
        }
    }
    if (!ok) { e55_ckpt_free(c, k); k = NULL; }
    return k;
}

/* One routine for the three directions a checkpoint's bytes go: into it (0), out of it (1), through a state file
 * (2, io), so they cannot disagree on what a checkpoint holds. */
static void e55_ckpt_each(Model *m, E55Ckpt *k, int len, int dir, MsIo *io) {
    const Cfg *c = &m->c;
    const int hd = c->head_dim;
    for (int i = 0; i < c->n_layers; i++) {
        Layer *l = &m->L[i];
        const int ratio = c->compress_ratio[i];
        void *live[5], *kept[5];
        size_t bytes[5];
        int parts = 0;
        if (l->dsa) {
            live[0] = l->mla_cache; kept[0] = k->mla[i];
            bytes[0] = (size_t)len * (c->mla_kv_lora + c->mla_rope) * sizeof(float);
            live[1] = l->idx_key; kept[1] = k->ikey[i]; bytes[1] = (size_t)len * c->index_head_dim * sizeof(float);
            parts = 2;
        } else {
            live[0] = l->window; kept[0] = k->window[i]; bytes[0] = (size_t)c->window * hd * sizeof(float);
            live[1] = l->window_pos; kept[1] = k->window_pos[i]; bytes[1] = (size_t)c->window * sizeof(int);
            live[2] = l->ckv; kept[2] = k->ckv[i]; bytes[2] = (size_t)(len / ratio) * hd * sizeof(float);
            live[3] = l->cstate_kv; kept[3] = k->cstate_kv[i]; bytes[3] = (size_t)ratio * hd * sizeof(float);
            live[4] = l->cstate_score; kept[4] = k->cstate_score[i]; bytes[4] = bytes[3];
            parts = 5;
        }
        for (int p = 0; p < parts; p++) {
            if (dir == 0) memcpy(kept[p], live[p], bytes[p]);
            else if (dir == 1) memcpy(live[p], kept[p], bytes[p]);
            else ms_io(io, kept[p], bytes[p]);
        }
    }
}

static void e55_ckpt_store(void *ctx, void *k, int len) { e55_ckpt_each(ctx, k, len, 0, NULL); }

static void e55_ckpt_io(void *ctx, void *k, int len, MsIo *io) { e55_ckpt_each(ctx, k, len, 2, io); }

static void e55_ckpt_restore(void *ctx, const void *k, int len) {
    Model *m = ctx;
    const Cfg *c = &m->c;
    e55_ckpt_each(m, (E55Ckpt *)k, len, 1, NULL);
    /* rows the live state wrote past the checkpoint are zeroed, as e55_reset leaves them */
    for (int i = 0; i < c->n_layers && m->kv_hw > len; i++) {
        Layer *l = &m->L[i];
        const int ratio = c->compress_ratio[i], row = c->mla_kv_lora + c->mla_rope;
        if (l->dsa) {
            memset(l->mla_cache + (size_t)len * row, 0, (size_t)(m->kv_hw - len) * row * sizeof(float));
            memset(l->idx_key + (size_t)len * c->index_head_dim, 0,
                   (size_t)(m->kv_hw - len) * c->index_head_dim * sizeof(float));
        } else {
            memset(l->ckv + (size_t)(len / ratio) * c->head_dim, 0,
                   (size_t)(m->kv_hw / ratio - len / ratio) * c->head_dim * sizeof(float));
        }
    }
    m->pos = len;
    m->kv_hw = len;
#ifdef COLI_VULKAN
    e55c_lower(m, 0);   /* the restored rows may differ from the replaced state's at any position */
#endif
}

static uint64_t e55_fingerprint(void *ctx, uint64_t h) {
    const Cfg *c = &((Model *)ctx)->c;
    int geometry[8] = { c->n_layers, c->head_dim, c->window, c->max_positions, c->hc_mult, c->mla_kv_lora,
                        c->mla_rope, c->index_head_dim };
    h = ms_fnv(h, geometry, sizeof(geometry));
    return ms_fnv(h, c->compress_ratio, (size_t)c->n_layers * sizeof(int));
}

/* COLI_KV_PREFIX (default on, 0 turns it off): a prompt that extends the state held answers from it. Every layer
 * here reads only its own caches, and a position decoded writes the rows the same position prefilled writes, so
 * the reuse changes the time and not the answer (tests/test_ernie55_serve.py). */
static int e55_live_reuse(void) {
    const char *v = getenv("COLI_KV_PREFIX");
    return !v || *v != '0';
}

#ifdef COLI_VULKAN
/* Is the expert in this layer's slots now (the tier's balance asks)? With decode's raw slots also one the cache is
 * reading at once (a guess's read, not a lazy one): it stays the CPU's, and is not read twice. */
static int e55_in_ram(void *ctx, int layer, int e) {
    Model *m = ctx;
    return layer >= m->c.first_dense && layer < m->c.n_layers && mes_holds(&m->es, layer, e, vkt_rd_on());
}
/* VktConfig.ram_takes (COLI_VK_VRAMIO_KEEP=4): the cache would keep this expert, so its one read is the cache's */
static int e55_ram_takes(void *ctx, int layer, int e) {
    Model *m = ctx;
    return e55_rd_keep() == 4 && layer >= m->c.first_dense && layer < m->c.n_layers &&
           mes_ram_keeps(&m->es, layer, e, 0);
}
/* The tier's host pool took `bytes` of the RAM the expert cache was sized from: fewer slots a layer, top-k at
 * least (mes_ram_given). */
static void e55_ram_given(void *ctx, size_t bytes) {
    Model *m = ctx;
    int was = 0, now = 0;
    if (mes_ram_given(&m->es, bytes, mes_slot_bytes(&m->es), &was, &now))
        fprintf(stderr, "[ernie55] the tier's host pool took %.1f GiB of the RAM the expert cache was sized from: %d "
                        "slots a layer, not %d\n", bytes / 1073741824.0, now, was);
}
/* The tier's streaming (a big prompt step's cold experts on the device): a group of a layer's experts through its
 * cache as experts_cpu reads them (the misses fetched together), at most the cache's slots, valid until the next
 * read of the layer. With a read-ahead plan (E55_STREAM_AHEAD) from the slots it read them into, as far as it holds
 * them in order; one it does not hold is read beside it. */
static int e55_load_batch(void *ctx, int layer, const int *e, int n, VktExpertSrc *srcs, void **h) {
    Model *m = ctx;
    MesStore *st = &m->es;
    if (n > st->cache[layer].cap) n = st->cache[layer].cap;
    if (n > MES_STEP_MAX) n = MES_STEP_MAX;
    MesSlot *slot[MES_STEP_MAX];
    int got = 0;
    if (n > 0 && st->plan.layer == layer) {
        for (MesSlot *s; got < n && (s = mes_plan_take(st, layer, e[got], 1)) != NULL; got++) slot[got] = s;
        if (!got) {
            mes_plan_make_room(st, layer);
            n = 1;
        }
    }
    if (n > 0 && !got) {
        mes_slots(st, layer, e, n, slot, NULL, NULL);
        got = n;
    }
    for (int u = 0; u < got; u++) { srcs[u] = e55_slot_src(slot[u]); h[u] = slot[u]; }
    return got;
}
static int e55_load(void *ctx, int layer, int e, VktExpertSrc *src, void **h) {
    return e55_load_batch(ctx, layer, &e, 1, src, h) == 1;
}
/* A slot handed to the tier stays the cache's: it holds the expert's bytes until a later read of the layer takes
 * it, after the tier has uploaded them; a plan's slot goes back to the plan, which reads its next expert. */
static void e55_unhold(void *ctx, void *h) {
    if (h) mes_plan_release(&((Model *)ctx)->es, (MesSlot *)h);
}
/* The tier's read-ahead hooks (VktConfig.ready, .plan): what the plan holds, and a big step's order, the experts it
 * streams first and then those it leaves to the CPU. */
static int e55_ready(void *ctx, int layer, int e) { return mes_plan_ready(&((Model *)ctx)->es, layer, e); }
static void e55_plan(void *ctx, int layer, const int *ask, int na, const int *kept, int nk) {
    Model *m = ctx;
    int *ids = xmalloc((size_t)(na + nk + 1) * sizeof(int), "read-ahead plan");
    memcpy(ids, ask, (size_t)na * sizeof(int));
    memcpy(ids + na, kept, (size_t)nk * sizeof(int));
    mes_plan(&m->es, layer, ids, na + nk);
    free(ids);
}
#ifdef MES_VRAMIO
static int e55_raw_plan(void *ctx, int layer, int eid, VktRawPlan *p) {
    return mes_raw_plan(&((Model *)ctx)->es, layer, eid, p);
}
static int e55_raw_stripe(void *ctx, int layer, int eid, VktRawPlan *p) {
    return mes_raw_stripe(&((Model *)ctx)->es, layer, eid, p);
}
#endif

/* The tier, after the dense chain placed the trunk (dense: device bytes the engine still puts there after it;
 * chain: what the chain allocates at its first forward), with the cache's `cap` slots a layer: its history, its
 * start, and the warm start (COLI_VK_TIER_WARM=0: none, the tier fills as experts pass by). */
static void e55_tier_start(Model *m, const char *snap, int cap, size_t dense, size_t chain) {
    const Cfg *c = &m->c;
    if (!g_vk_ready || c->n_routed < 1 || !vkt_wanted()) return;
    /* No host pool unless COLI_VK_TIER_HOST asks: its RAM comes out of the expert cache (10 slots a layer, not 82, on
     * 64 GB), and on a Radeon RX 6900 XT the host step a layer ran 3.7-4.4 tok/s with it against 4.6-5.3 without;
     * with the routed experts in the chain's frame an 8 GiB pool (COLI_VK_HOST_POOL_IMPORT=0) lost the device in
     * two of three runs. */
    setenv("COLI_VK_TIER_HOST", "0", 0);
    if (c->situ_lbeta <= 0.0f) {
        fprintf(stderr, "[VK] tier ernie55: activation_situ_linear_beta %g: the device's SiTU-GLU clamps the up "
                        "projection always; the routed experts stay on the CPU\n", c->situ_lbeta);
        return;
    }
    const VktFmt f = {VKT_SRC_MXFP4_E8M0, 32};
    const size_t expert = mes_slot_bytes(&m->es), layers = (size_t)(c->n_layers - c->first_dense);
    /* the DSA layers' caches as a 64k context fills them: zeroed pages the free RAM does not count yet */
    size_t later = 0;
    const size_t ctx = c->max_positions < 65536 ? (size_t)c->max_positions : 65536;
    for (int i = 0; i < c->n_layers; i++)
        if (m->L[i].dsa) later += ctx * (size_t)(c->mla_kv_lora + c->mla_rope + c->index_head_dim) * sizeof(float);
    VktConfig vc = {.engine = "ernie55", .layers = c->n_layers, .experts = c->n_routed, .hidden = c->moe_latent,
                    .inter = c->moe_inter, .topk = c->n_activated, .gate_up = f, .down = f,
                    .act = VKT_ACT_SITU, .act_a = c->situ_beta, .act_b = c->situ_lbeta,
                    .max_rows = MOE_ROW_CHUNK * c->n_activated,
                    .ram_reserve = expert * (size_t)cap * layers, .ram_floor = expert * (size_t)c->n_activated * layers,
                    .ram_given = e55_ram_given, .ram_later = later, .dense_bytes = dense, .chain_bytes = chain,
                    .in_ram = e55_in_ram, .ram_takes = e55_ram_takes, .ram_ctx = m,
                    .load = e55_load, .release = e55_unhold, .load_ctx = m, .load_batch = e55_load_batch};
    const char *sa = getenv("E55_STREAM_AHEAD");
    g_e55_sa_on = !(sa && *sa == '0') && mes_async(&m->es);   /* the reader pool reads the plan */
    if (g_e55_sa_on) {
        vc.ready = e55_ready;
        vc.plan = e55_plan;
    }
#ifdef MES_VRAMIO
    if (mes_raw_start(&m->es)) {
        vc.raw_slot = m->es.raw.slot; vc.raw_plan = e55_raw_plan; vc.raw_stripe = e55_raw_stripe;
    }
#endif
    rt_init("ernie55", c->n_layers, c->n_routed);
    for (int i = 0; i < c->first_dense; i++) rt_drop_row(i);   /* a dense layer routes nothing */
    rt_drop_row(c->n_layers);
    const char *up = getenv("COLI_USAGE");
    if (up && *up) snprintf(g_e55_usage, sizeof g_e55_usage, "%s", up);
    else snprintf(g_e55_usage, sizeof g_e55_usage, "%s/.coli_usage", snap);
    int64_t h = rt_load(g_e55_usage);
    if (h > 0) fprintf(stderr, "[USAGE] expert history: %lld selections (%s)\n", (long long)h, g_e55_usage);
    if (!vkt_init(&vc, rt_counts_all())) { rt_destroy(); g_e55_usage[0] = 0; return; }
    atexit(vkt_shutdown);
    const int all = c->n_layers * c->n_routed;
    int *pl = malloc((size_t)all * sizeof(int)), *pe = malloc((size_t)all * sizeof(int));
    const char *warm = getenv("COLI_VK_TIER_WARM");
    const int n = pl && pe && !(warm && *warm == '0') ? vkt_plan(pl, pe, all) : 0;
    if (n > 0) {
        static const char *const mat[3] = {"w1", "w3", "w2"}, *const leaf[2] = {"weight", "weight_scale_inv"};
        const double t0 = now_s();
        #pragma omp parallel for schedule(dynamic, 4)
        for (int i = 0; i < n; i++) {
            uint8_t *buf = malloc(expert), *at = buf, *p[E55_EXPERT_TENSORS];
            if (buf) {
                for (int k = 0; k < E55_EXPERT_TENSORS; k++) {
                    char name[192];
                    snprintf(name, sizeof name, "model.layers.%d.block_sparse_moe.experts.%d.%s.%s", pl[i], pe[i],
                             mat[k / 2], leaf[k % 2]);
                    st_read_raw_cap(&m->S, name, at, expert_part_bytes(c, k), 0);
                    p[k] = at; at += expert_part_bytes(c, k);
                }
                VktExpertSrc src = {p[EW1], p[EW3], p[EW2], p[ES1], p[ES3], p[ES2]};
                vkt_put(pl[i], pe[i], &src);
            } else vkt_put(pl[i], pe[i], NULL);   /* no memory: the planned slot is given back */
            free(buf);
        }
        vkt_put_done();
        vkt_warm_report("ernie55", n, now_s() - t0);
    }
    free(pl); free(pe);
}
#endif

static void e55_turn_done(void *ctx, uint64_t hits, uint64_t miss) {
    (void)ctx; (void)hits; (void)miss;
#ifdef COLI_VULKAN
    if (vkt_ready()) { vkt_report("turn", hits, miss); e55_usage_save(); }
    e55c_turn();
#endif
}

static int e55_on_device(void *ctx, int layer, int expert) {
    (void)ctx;
    return vkt_ready() && vkt_resident(layer, expert);
}

/* E55_STATS=1: a turn's time on stderr, split into what the engine waited for and what it computed, so the turn
 * says whether the drives (disk), the CPU's experts, the attention or the rest bound it. The parts are disjoint
 * and sum with `other` to the wall; decode's line is the steps after the prompt alone. */
static int e55_stats(void) {
    static int on = -1;
    if (on < 0) on = getenv("E55_STATS") ? atoi(getenv("E55_STATS")) : 0;
    return on;
}

/* A turn's counters where its prompt began (p) and where its decode began (d). */
static struct { double p_dense, p_head, p_tier, d_dense, d_head, d_tier; uint64_t routes0, dev0; } g_e55_turn;

static void e55_prompt_begin(void *ctx) {
    const Model *m = ctx;
    g_e55_turn.p_dense = m->t_dense; g_e55_turn.p_head = m->t_head; g_e55_turn.p_tier = m->t_tier;
}

static void e55_turn_begin(void *ctx) {
    const Model *m = ctx;
    g_e55_turn.d_dense = m->t_dense; g_e55_turn.d_head = m->t_head; g_e55_turn.d_tier = m->t_tier;
    g_e55_turn.routes0 = m->dec_routes; g_e55_turn.dev0 = m->dec_dev;
}

static void e55_turn_end(void *ctx, const MsTurn *t) {
    Model *m = ctx;
    const MsReq *rq = &t->rq;
    if (!e55_stats()) return;
    const uint64_t bytes = m->es.expert_bytes - rq->ebytes0;
    mes_report_io(&m->es, m->es.miss - rq->miss0, bytes, m->es.t_disk - rq->disk0, t->prefill_bytes, t->prefill_disk,
                  t->prefill_expert, t->prefill_wall, rq->mir_bytes0, rq->mir_reads0);
    const double wall = now_s() - rq->turn_started, dk = m->es.t_disk - rq->disk0, ex = m->t_expert - rq->expert0;
    const double at = m->t_attn - rq->attn0, dn = m->t_dense - g_e55_turn.p_dense, hd = m->t_head - g_e55_turn.p_head;
    const double tw = m->t_tier - g_e55_turn.p_tier;
    fprintf(stderr, "[ernie55] time: %.2fs wall | disk %.2f | expert matmul %.2f | attention %.2f | dense %.2f | "
                    "head %.2f | tier wait %.2f | other %.2f\n", wall, dk, ex, at, dn, hd, tw,
            wall - dk - ex - at - dn - hd - tw);
    fprintf(stderr, "[ernie55] prefill: %d rows in %.2fs (%.1f tok/s, the first token after %.2fs)\n", rq->n_prompt,
            t->prefill_wall, t->prefill_wall > 0 ? rq->n_prompt / t->prefill_wall : 0.0, t->prefill_wall);
    const uint64_t steps = m->forwards - t->prefill_fwd;
    const double d_wall = wall - t->prefill_wall, d_dk = dk - t->prefill_disk, d_ex = ex - t->prefill_expert;
    const double d_at = at - t->prefill_attn, d_dn = m->t_dense - g_e55_turn.d_dense;
    const double d_hd = m->t_head - g_e55_turn.d_head, d_tw = m->t_tier - g_e55_turn.d_tier;
    if (steps)
        fprintf(stderr, "[ernie55] decode: %llu forwards in %.2fs (%.1f ms each, %.2f tok/s) | disk %.2f | expert "
                        "matmul %.2f | attention %.2f | dense %.2f | head %.2f | tier wait %.2f | other %.2f | %llu "
                        "misses, %.1f MB\n", (unsigned long long)steps, d_wall, 1e3 * d_wall / (double)steps,
                (double)steps / d_wall, d_dk, d_ex, d_at, d_dn, d_hd, d_tw,
                d_wall - d_dk - d_ex - d_at - d_dn - d_hd - d_tw,
                (unsigned long long)(m->es.miss - rq->miss0 - t->prefill_miss),
                (double)(bytes - t->prefill_bytes) / 1e6);
    if (m->dec_routes > g_e55_turn.routes0)
        fprintf(stderr, "[ernie55] VRAM tier in decode: %llu of %llu routes (%.1f%%)\n",
                (unsigned long long)(m->dec_dev - g_e55_turn.dev0),
                (unsigned long long)(m->dec_routes - g_e55_turn.routes0),
                100.0 * (double)(m->dec_dev - g_e55_turn.dev0) / (double)(m->dec_routes - g_e55_turn.routes0));
    fprintf(stderr, "[ernie55] memory: RSS %.1f GB (peak %.1f GB)", mes_rss_now() / 1e9, ms_rss_gb());
#ifdef COLI_VULKAN
    static double peak;   /* the most the driver counted in use at a turn's end */
    double used = 0, budget = 0;
    if (coli_vk_mem_budget(&used, &budget)) {
        if (used > peak) peak = used;
        fprintf(stderr, ", device %.2f of %.2f GB in use (peak %.2f)", used, budget, peak);
    }
#endif
    fprintf(stderr, "\n");
    if (m->es.heat) mes_concentration(&m->es);
}

static void e55_serve(Model *m, Tok *tokenizer, const char *snap) {
    const Cfg *c = &m->c;
    MsEngine e = {
        .ctx = m, .es = &m->es, .kvp = &m->kvp, .tag = "[ernie55]", .state_magic = "COLIE55S",
        .eos_extra = "generation_config.json",   /* <|ernie:im_end|> ends a reply; config.json names only id 2 */
        .vocab = c->vocab, .max_positions = c->max_positions, .emap_rows = c->n_layers, .emap_cols = c->n_routed,
        .slots = 1, .t_expert = &m->t_expert, .t_attn = &m->t_attn, .forwards = &m->forwards,
        .forward = e55_forward, .prefill = e55_prefill, .prefill_rows = e55_prefill_rows, .reset = e55_reset,
        .ckpt_new = e55_ckpt_new, .ckpt_store = e55_ckpt_store, .ckpt_restore = e55_ckpt_restore,
        .ckpt_io = e55_ckpt_io, .fingerprint = e55_fingerprint, .live_reuse = e55_live_reuse,
        .prompt_begin = e55_prompt_begin, .turn_begin = e55_turn_begin, .turn_end = e55_turn_end,
        .turn_done = e55_turn_done, .on_device = e55_on_device,
    };
    ms_serve(&e, tokenizer, snap);
}

int main(int argc, char **argv) {
    coli_omp_tune_threads("ernie55");
#if defined(COLI_CUDA) && !defined(COLI_VULKAN)
    fprintf(stderr, "[ernie55] this build has the CUDA backend only, and ERNIE 5.5's device path is Vulkan's (VK=1): "
                    "everything runs on the CPU\n");
#endif
    const char *snap = getenv("SNAP");
    if (!snap) { fprintf(stderr, "SNAP=<checkpoint dir> is required\n"); return 2; }
    const int serve = getenv("SERVE") && atoi(getenv("SERVE"));
    int cap = argc > 1 ? coli_arg_int(argv[1], "cache/layer") : 0;
    const char *ref_path = argc > 2 ? argv[2] : NULL;
    if (!ref_path && !serve) {
        fprintf(stderr, "usage: SNAP=<dir> %s <cache slots per layer> <ref.json>   (or SERVE=1 for the serve "
                        "protocol)\n"
                        "  cache slots 0: as many as the free RAM holds (RAM_GB caps it, E55_RAM_KEEP_GB leaves\n"
                        "  more free). ref.json: {\"prompt_ids\": [...], \"output_ids\": [...]}; the output ids are\n"
                        "  the greedy tokens to match. DUMP=<file> writes every logits row computed (f32),\n"
                        "  E55_PREFILL_CHUNK=k feeds the prompt k tokens a forward.\n", argv[0]);
        return 2;
    }
    if (cap < 0) { fprintf(stderr, "cache/layer must be 0 (sized from the RAM) or more\n"); return 2; }

    Model m;
    memset(&m, 0, sizeof(m));
    double started = now_s();
    cap = model_load(&m, snap, cap);
    Cfg *c = &m.c;
    int dsa = 0;
    for (int i = 0; i < c->n_layers; i++) dsa += m.L[i].dsa;
    fprintf(stderr, "[ernie55] %d layers (%d HCA, %d DSA), %d experts/layer (%d routed), dim %d, hc %d, window %d, "
                    "%d expert slots/layer — loaded in %.2fs\n", c->n_layers, c->n_layers - dsa, dsa, c->n_routed,
            c->n_activated, c->dim, c->hc_mult, c->window, cap, now_s() - started);
#ifdef COLI_VULKAN
    /* After the weights: the device is an option, never a requirement. The device goes before the drivers unload,
     * after the tier's and the chain's teardown (atexit runs last-registered first). */
    g_vk_ready = coli_vk_init_env_tier("ernie55", vkt_wanted() && c->n_routed > 0);
    if (g_vk_ready) {
        atexit(coli_vk_shutdown);
        /* The backend's window probe (backend_vulkan.c, vk_window_decide) allocates and frees 9/10 of the heap; the
         * driver's budget shows those blocks in use for a moment after (1.4 of 15.4 GB free right after the probe on
         * a Radeon RX 6900 XT, 14.3 100 ms later, all of it after 600 ms), and the chain's fit and the tier's budget
         * read it now: 700 ms, then until a reading grows by less than 1%, 2 s at most. */
        size_t was = coli_vk_free_bytes(), now = was;
        for (int i = 0; i < 20 && (i < 7 || now > was + was / 100); i++) {
            usleep(100000);
            was = now;
            now = coli_vk_free_bytes();
        }
    }
    e55c_start(&m);              /* the trunk on the device, before the tier sizes itself */
    cap = e55_trunk_drop(&m, cap);
    e55_tier_start(&m, snap, cap, 0, 0);
    e55c_atexit();               /* after the tier's: the chain goes before the device */
#endif
    if (serve) {
        const char *slots = getenv("KV_SLOTS");
        if (slots && atoi(slots) > 1)
            fprintf(stderr, "[ernie55] KV_SLOTS=%s: this engine decodes one conversation at a time\n", slots);
        char path[1024];
        snprintf(path, sizeof(path), "%s/tokenizer.json", snap);
        Tok tokenizer;
        tok_load(&tokenizer, path);
        const char *seed = getenv("SEED");
        srand(seed ? (unsigned)strtoul(seed, NULL, 10) : (unsigned)time(NULL));
        e55_serve(&m, &tokenizer, snap);
        return 0;
    }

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
        int token = ms_argmax(last, c->vocab);
        printf("%s%d", step ? " " : "", token);
        if (token == expected[step]) matched++;
        else fprintf(stderr, "\n[mismatch] step %d: got %d, reference %d\n", step, token, expected[step]);
        if (step + 1 < n_expected) { forward(&m, &token, 1, logits, 0); last = logits; }
    }
    double decode = now_s() - decode_started;
    printf("\n");
    fprintf(stderr, "Matching tokens: %d/%d\n", matched, n_expected);
    fprintf(stderr, "[ernie55] prefill %d tokens in %.2fs | decode %d in %.2fs | experts: %llu hits, %llu misses, "
                    "%.1f MB read | disk %.2fs, expert matmul %.2fs, attention %.2fs, dense %.2fs, head %.2fs, tier "
                    "wait %.2fs\n", n_prompt, prefill, n_expected, decode, (unsigned long long)m.es.hits,
            (unsigned long long)m.es.miss, m.es.expert_bytes / 1e6, m.es.t_disk, m.t_expert, m.t_attn, m.t_dense,
            m.t_head, m.t_tier);
    mes_mirror_report(&m.es, NULL, NULL);
#ifdef COLI_VULKAN
    if (vkt_ready()) { vkt_report("run", m.es.hits, m.es.miss); e55_usage_save(); }
#endif
    free(logits); free(prompt); free(expected); json_free(root); free(arena); free(text);
    return matched == n_expected ? 0 : 1;
}

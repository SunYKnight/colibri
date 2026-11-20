/* hy4f.c -- Tencent Hy4-flash (GGUF architecture hy_v4_flash), read in place.
 *
 * The model, as llama.cpp's src/models/hy-v4-flash.cpp computes it:
 *   - 4 hyper-connection streams per position: a sublayer reads their sigmoid-weighted sum and
 *     writes its output back into each stream with its own gate (no cross-stream mix);
 *   - gated MLA with attention sinks, one 576-wide key row per position (normed compressed KV
 *     and the rotated key part), k_b absorbed into the query and v_b applied after the mix;
 *   - sliding-window layers (window n_swa, more heads) and sparse layers, whose kpool indexer
 *     pools every kpool positions into one key and keeps the best-scoring groups plus the
 *     position's own open group once more than top_k positions are behind it;
 *   - Engram n-gram rows (one table, every module's hash heads in it) gated into the streams;
 *   - a dense first layer, then the latent MoE: a sigmoid router with a selection bias, top-k
 *     experts that run in the latent width (routed_down / routed_up around them), clamped
 *     SwiGLU, and one shared expert at full width;
 *   - the head: the streams reduced once more, normed, and the output matrix.
 *
 * Every matrix stays in the file's ggml blocks (ggml_quants.h). The dense weights are read
 * once into RAM; the routed experts are read from the GGUF on demand into a per-layer slot
 * cache (argv[1] slots a layer, least recently used out); the Engram table, 63 GB on the
 * published files, is read a row at a time through a small row cache.
 *
 * State per position: every layer's key row, every indexer layer's value|gate row and its
 * pooled keys. All of it is append-only and indexed by position, so a prefix of the held
 * sequence is a valid state by itself: a new prompt that shares one reuses it exactly.
 *
 * Environment: SNAP (model directory from tools/gguf_import.py), CTX (positions, default
 * 32768), HY4F_CHUNK (prompt rows per forward, default 512), HY4F_ABLATE / HY4F_ABLATE_SCALE
 * (refusal directions projected out of the streams), HY4F_STATE_FILE, HY4F_STATS, HY4F_DUMP,
 * HY4F_ENGRAM_ROWS, HY4F_ILV16. SERVE=1 speaks the gateway's protocol;
 * otherwise HY4F_IDS or HY4F_PROMPT with NGEN decodes greedily (tests/test_hy4f_tiny.py). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdarg.h>
#include <math.h>
#include <errno.h>
#include <time.h>
#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>
#include <omp.h>

#include "cpu_check.h"
#include "cli_args.h"
#include "compat.h"
#include "gguf.h"
#include "ggml_view.h"
#include "omp_tune.h"
#include "serve_codec.h"
#include "tok.h"
#include "route_trace.h"
#include "vk_tier.h"
#ifdef COLI_VULKAN
#include "backend_vulkan.h"
#endif

#define HY_MAXL 128
#define HY_HC 4
/* Epsilon of every Engram norm: the reference leaves it unset (FLT_EPSILON). */
#define HY_ENGRAM_EPS 1.1920929e-07f

typedef struct {
    int n_layer, n_embd, n_vocab, n_dense, n_expert, n_used, n_lat, n_ff_exp;
    int has_mtp;   /* the file has the draft layer blk.n_layer (nextn) and its geometry */
    int n_head[HY_MAXL];
    unsigned char swa[HY_MAXL];
    float clamp[HY_MAXL];
    int n_swa, key_len, val_len, kv_rank, n_rot, q_lora;
    float rope_base, rope_base_swa, eps, hc_eps, hc_mag, exp_scale;
    int exp_norm;
    /* sparse-layer indexer: positions per group, groups kept besides the open one */
    int kpool, idx_top, idx_nh, idx_hd;
    /* Engram: module of each layer (-1 none), hash geometry and tables */
    int eng_of[HY_MAXL], eng_n, eng_ngram, eng_hpn, eng_hd, eng_cols;
    uint64_t *eng_mult, *eng_off, *eng_prime;
    int64_t *eng_map;
    int eng_map_n;
    int64_t eng_pad;
    int n_stop, stop_ids[16];   /* sample.h's stop set */
} Cfg;

static float g_temp = 0.0f, g_nuc = 1.0f;
static float *falloc(int64_t n) {
    float *p = (float *)malloc((size_t)(n > 0 ? n : 1) * sizeof(float));
    if (!p) { fprintf(stderr, "[hy4f] out of memory (%lld floats)\n", (long long)n); exit(1); }
    return p;
}
#include "sample.h"

static void die(const char *fmt, ...) __attribute__((noreturn, format(printf, 1, 2)));
static void die(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fputs("[hy4f] ", stderr); vfprintf(stderr, fmt, ap); fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

static double now_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static double rss_gb(void) {
    FILE *f = fopen("/proc/self/statm", "r");
    long pages = 0, res = 0;
    if (f) { if (fscanf(f, "%ld %ld", &pages, &res) != 2) res = 0; fclose(f); }
    return (double)res * (double)sysconf(_SC_PAGESIZE) / 1e9;
}

static int env_int(const char *name, int def) {
    const char *e = getenv(name);
    return e && *e ? atoi(e) : def;
}

/* ---------------- weights ---------------- */

/* A matrix as held: rows of ggml type t (the file's, or its 16-row interleave). */
typedef struct { uint8_t *w; int t, rows, cols; int64_t rb; } Mat;

typedef struct { Mat f; float *base, *scale; } Hcw;

typedef struct {
    Mat k, value, gate, q_b, proj;
    float *k_norm, *ape, *comp_norm;
} Indexer;

typedef struct {
    Mat kv;
    float *gate, *hc_scale, *kv_b, *lookup_norm, *pre_gamma;
} EngramL;

typedef struct { int eid; uint64_t stamp; uint8_t *buf; } Slot;

typedef struct {
    int nh, swa, has_idx, moe;
    float *inv_freq;   /* the layer's rope, n_rot / 2 frequencies */
    Hcw hc_attn, hc_ffn;
    float *attn_norm, *q_a_norm, *kv_a_norm, *sinks, *post_attn_norm, *ffn_norm, *post_ffw_norm;
    Mat q_a, q_b, kv_a, k_b, v_b, gate, out;
    Indexer ix;
    EngramL en;
    Mat ffn_gate, ffn_up, ffn_down;                                  /* the dense layer */
    Mat gate_inp, routed_down, routed_up, sh_gate, sh_up, sh_down;  /* the MoE layers */
    float *exp_bias;
    const gguf_tensor *ex[3];   /* gate, up, down: [cols, rows, n_expert] */
    int ex_t[3], ex_rows[3], ex_cols[3];
    int64_t ex_bytes[3], ex_off[3], ex_total;
    /* the routed-expert slots */
    Slot *slot;
    int *where;   /* [n_expert]: slot or -1 */
    /* state, per position */
    float *keys;   /* [pos][kv_rank + n_rot] */
    float *vg;     /* [pos][2 * idx_hd]: indexer value | gate */
    float *pools;  /* [group][idx_hd] */
    int cap_pos;   /* positions the state arrays hold now */
} Layer;

typedef struct {
    float *v;   /* [n_layer + 1][4][k][n_embd] */
    int k;
    float scale;
} Ablate;

typedef struct {
    Cfg c;
    gguf_ctx g;
    Layer *L;
    Mat tok_embd, out_w;
    Hcw out_hc;
    float *out_norm;
    const gguf_tensor *eng_tab;
    int eng_type;
    int64_t eng_rb;
    /* Engram row cache: direct mapped */
    int64_t *ec_id;
    uint8_t *ec_data;
    int ec_mask;
    int ecap;      /* expert slots a layer */
    int max_ctx;
    int *toks;     /* the held sequence */
    int n_past;
    Ablate abl;
    uint64_t clock;
    /* counters */
    uint64_t ex_hits, ex_miss, ex_bytes, eng_hits, eng_miss;
    double t_attn, t_moe, t_eng, t_read, t_head, t_hc;
    long long forwards;
    size_t dense_bytes;
    /* the draft layer L[n_layer] (HY4F_MTP): a plain residual over eh_proj of the next token's
     * normed embedding and the trunk's final normed row; its own positions, the trunk's - 1 */
    int mtp, spec;        /* loaded (HY4F_MTP 1 or 2); its drafts verified (1) or only counted (2) */
    Mat eh_proj;
    float *enorm, *hnorm, *sh_norm;
    float *hlast;         /* the trunk's final normed row of its last position */
    float *hpend;         /* an accepted draft's row, for the draft layer with its token tpend */
    int tpend;
    int draft;            /* the draft of the token the decode picks next (-1: none) */
    double dconf, mtp_min;   /* the draft's probability; the least a verify is spent on */
    uint64_t mtp_drafts, mtp_hits;
    double t_mtp;
} Model;

static Model g_m;

static const gguf_tensor *tensor_need(Model *m, const char *name) {
    const gguf_tensor *t = gguf_find(&m->g, name);
    if (!t) die("GGUF has no tensor %s", name);
    return t;
}

static int type_decodable(int t) {
    return t == GQ_F32 || t == GQ_F16 || t == GQ_BF16 || t == GQ_F8_E4M3 || gq_blk_decoder(t);
}

/* A whole tensor into RAM as `rows` rows of `cols`; 16-row interleaved when `ilv` allows. */
static Mat mat_load(Model *m, const char *name, int cols, int rows, int ilv) {
    const gguf_tensor *t = tensor_need(m, name);
    int64_t numel = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
    if (t->ne[0] != cols || numel != (int64_t)cols * rows)
        die("%s: shape [%lld x %lld], expected %d columns x %d rows", name, (long long)t->ne[0],
            (long long)(numel / (t->ne[0] ? t->ne[0] : 1)), cols, rows);
    if (!type_decodable(t->type) || gq_row_bytes(t->type, cols) < 0)
        die("%s: ggml type %s is not supported", name, gq_type_name(t->type));
    Mat w = { NULL, t->type, rows, cols, gq_row_bytes(t->type, cols) };
    w.w = (uint8_t *)malloc((size_t)t->nbytes);
    if (!w.w) die("out of memory reading %s", name);
    if (gguf_read(&m->g, t, w.w, 0, t->nbytes)) die("read failed: %s", name);
    const int ht = ilv ? coli_ggml_held_type(t->type, rows, cols, "HY4F_ILV16") : t->type;
    if (ht != t->type) {
        const int64_t hb = gq_row_bytes(ht, cols);
        uint8_t *h = (uint8_t *)malloc((size_t)(hb * rows));
        if (!h) die("out of memory packing %s", name);
        #pragma omp parallel for schedule(static)
        for (int g = 0; g < rows / 16; g++) gq_r16_pack(ht, h + (int64_t)g * 16 * hb, w.w + (int64_t)g * 16 * w.rb, 16, cols);
        free(w.w);
        w.w = h; w.t = ht; w.rb = hb;
    }
    m->dense_bytes += (size_t)(w.rb * rows);
    return w;
}

static float *vec_load(Model *m, const char *name, int64_t n) {
    const gguf_tensor *t = tensor_need(m, name);
    int64_t numel = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
    if (numel != n) die("%s: %lld values, expected %lld", name, (long long)numel, (long long)n);
    float *v = falloc(n);
    if (gguf_read_f32(&m->g, t, v)) die("read failed: %s", name);
    m->dense_bytes += (size_t)n * sizeof(float);
    return v;
}

static Hcw hcw_load(Model *m, const char *prefix, int n_mix, int n_scale) {
    char a[256], b[256], c[256];
    snprintf(a, sizeof a, "%s_fn.weight", prefix);
    snprintf(b, sizeof b, "%s_base.weight", prefix);
    snprintf(c, sizeof c, "%s_scale.weight", prefix);
    Hcw h;
    h.f = mat_load(m, a, HY_HC * m->c.n_embd, n_mix, 0);
    h.base = vec_load(m, b, n_mix);
    h.scale = vec_load(m, c, n_scale);
    return h;
}

/* ---------------- metadata ---------------- */

static const gguf_kv *kv_need(Model *m, const char *key) {
    char k[256]; snprintf(k, sizeof k, "hy_v4_flash.%s", key);
    const gguf_kv *kv = gguf_get(&m->g, k);
    if (!kv) die("GGUF metadata lacks %s", k);
    return kv;
}

static int64_t kv_scalar_i(const gguf_kv *kv) {
    switch (kv->type) {
    case GGUF_T_U8: case GGUF_T_U16: case GGUF_T_U32: case GGUF_T_U64: case GGUF_T_BOOL: return (int64_t)kv->v.u;
    case GGUF_T_I8: case GGUF_T_I16: case GGUF_T_I32: case GGUF_T_I64: return kv->v.i;
    case GGUF_T_F32: case GGUF_T_F64: return (int64_t)kv->v.f;
    default: die("metadata %s is not a number", kv->key);
    }
}

static int64_t mi(Model *m, const char *key) { return kv_scalar_i(kv_need(m, key)); }

static double mf(Model *m, const char *key) {
    const gguf_kv *kv = kv_need(m, key);
    if (kv->type == GGUF_T_F32 || kv->type == GGUF_T_F64) return kv->v.f;
    return (double)kv_scalar_i(kv);
}

/* Element i of a numeric array (native widths, as gguf.h keeps them). */
static double arr_f(const gguf_kv *kv, uint64_t i) {
    const void *p = kv->arr;
    switch (kv->atype) {
    case GGUF_T_U8: case GGUF_T_BOOL: return ((const uint8_t *)p)[i];
    case GGUF_T_I8: return ((const int8_t *)p)[i];
    case GGUF_T_U16: return ((const uint16_t *)p)[i];
    case GGUF_T_I16: return ((const int16_t *)p)[i];
    case GGUF_T_U32: return ((const uint32_t *)p)[i];
    case GGUF_T_I32: return ((const int32_t *)p)[i];
    case GGUF_T_F32: return ((const float *)p)[i];
    case GGUF_T_U64: return (double)((const uint64_t *)p)[i];
    case GGUF_T_I64: return (double)((const int64_t *)p)[i];
    case GGUF_T_F64: return ((const double *)p)[i];
    default: die("metadata %s is not a numeric array", kv->key);
    }
}

/* Integer element i, exact for 64-bit values (the hash multipliers do not fit a double). */
static uint64_t arr_u(const gguf_kv *kv, uint64_t i) {
    if (kv->atype == GGUF_T_U64) return ((const uint64_t *)kv->arr)[i];
    if (kv->atype == GGUF_T_I64) return (uint64_t)((const int64_t *)kv->arr)[i];
    return (uint64_t)(int64_t)arr_f(kv, i);
}

static const gguf_kv *arr_need(Model *m, const char *key, uint64_t at_least) {
    const gguf_kv *kv = kv_need(m, key);
    if (kv->type != GGUF_T_ARRAY || kv->n < at_least)
        die("metadata hy_v4_flash.%s: an array of at least %llu values expected", key, (unsigned long long)at_least);
    return kv;
}

static void cfg_load(Model *m) {
    Cfg *c = &m->c;
    const char *arch = gguf_get_str(&m->g, "general.architecture");
    if (!arch || strcmp(arch, "hy_v4_flash")) die("GGUF architecture %s, not hy_v4_flash", arch ? arch : "(none)");
    const gguf_kv *nx = gguf_get(&m->g, "hy_v4_flash.nextn_predict_layers");
    c->n_layer = (int)(mi(m, "block_count") - (nx ? kv_scalar_i(nx) : 0));
    if (c->n_layer < 1 || c->n_layer > HY_MAXL) die("%d layers is outside 1..%d", c->n_layer, HY_MAXL);
    c->n_embd = (int)mi(m, "embedding_length");
    const gguf_tensor *emb = tensor_need(m, "token_embd.weight");
    c->n_vocab = (int)emb->ne[1];
    const gguf_kv *heads = arr_need(m, "attention.head_count", (uint64_t)c->n_layer);
    const gguf_kv *swa = arr_need(m, "attention.sliding_window_pattern", (uint64_t)c->n_layer);
    const gguf_kv *clamp = arr_need(m, "swiglu_clamp_exp", (uint64_t)c->n_layer);
    for (int i = 0; i < c->n_layer; i++) {
        c->n_head[i] = (int)arr_f(heads, (uint64_t)i);
        c->swa[i] = arr_f(swa, (uint64_t)i) != 0;
        c->clamp[i] = (float)arr_f(clamp, (uint64_t)i);
        c->eng_of[i] = -1;
    }
    /* the draft layer (blk.n_layer, nextn) where the arrays reach it: a sparse layer */
    if (nx && kv_scalar_i(nx) > 0 && c->n_layer < HY_MAXL && heads->n > (uint64_t)c->n_layer && clamp->n > (uint64_t)c->n_layer) {
        c->n_head[c->n_layer] = (int)arr_f(heads, (uint64_t)c->n_layer);
        c->clamp[c->n_layer] = (float)arr_f(clamp, (uint64_t)c->n_layer);
        c->eng_of[c->n_layer] = -1;
        c->has_mtp = 1;
    }
    if (mi(m, "hyper_connection.count") != HY_HC) die("only %d hyper-connection streams are supported", HY_HC);
    if (mi(m, "expert_gating_func") != 2 || mi(m, "expert_shared_count") != 1 || mi(m, "attention.head_count_kv") != 1)
        die("unsupported Hy4 variant (gating %lld, shared experts %lld, kv heads %lld)", (long long)mi(m, "expert_gating_func"),
            (long long)mi(m, "expert_shared_count"), (long long)mi(m, "attention.head_count_kv"));
    c->n_swa = (int)mi(m, "attention.sliding_window");
    c->key_len = (int)mi(m, "attention.key_length_mla");
    c->val_len = (int)mi(m, "attention.value_length_mla");
    c->kv_rank = (int)mi(m, "attention.kv_lora_rank");
    c->q_lora = (int)mi(m, "attention.q_lora_rank");
    c->n_rot = (int)mi(m, "rope.dimension_count");
    c->rope_base = (float)mf(m, "rope.freq_base");
    c->rope_base_swa = (float)mf(m, "rope.freq_base_swa");
    c->eps = (float)mf(m, "attention.layer_norm_rms_epsilon");
    c->hc_eps = (float)mf(m, "hyper_connection.epsilon");
    c->hc_mag = (float)mf(m, "hyper_connection.magnitude");
    c->n_expert = (int)mi(m, "expert_count");
    c->n_used = (int)mi(m, "expert_used_count");
    c->exp_scale = (float)mf(m, "expert_weights_scale");
    c->exp_norm = mi(m, "expert_weights_norm") != 0;
    c->n_dense = (int)mi(m, "leading_dense_block_count");
    c->n_lat = (int)mi(m, "expert_latent_length");
    c->n_ff_exp = (int)mi(m, "expert_feed_forward_length");
    if (c->key_len <= c->n_rot || c->n_rot % 2 || c->n_used < 1 || c->n_used > c->n_expert || c->n_swa < 1)
        die("inconsistent attention or expert geometry");
    if (gguf_get(&m->g, "hy_v4_flash.attention.indexer.top_k")) {
        c->kpool = (int)mi(m, "attention.indexer.kpool");
        int top = (int)mi(m, "attention.indexer.top_k");
        if (c->kpool < 2 || c->kpool > 64 || top % c->kpool || top / c->kpool < 2 || top / c->kpool > 1024)
            die("unsupported indexer pool size %d of top_k %d", c->kpool, top);
        const gguf_kv *tail = kv_need(m, "attention.indexer.kpool_select_tail");
        if (!kv_scalar_i(tail)) die("only the tail-selecting indexer is supported");
        c->idx_top = top / c->kpool - 1;   /* one group of the budget is the open tail group */
        c->idx_nh = (int)mi(m, "attention.indexer.head_count");
        c->idx_hd = (int)mi(m, "attention.indexer.key_length");
        if (c->idx_hd <= c->n_rot) die("indexer key length %d must exceed the rope dimension %d", c->idx_hd, c->n_rot);
    }
    if (gguf_get(&m->g, "hy_v4_flash.ple.layers")) {
        const gguf_kv *ly = kv_need(m, "ple.layers");
        c->eng_n = (int)ly->n;
        c->eng_ngram = (int)mi(m, "ple.ngram_size");
        c->eng_hpn = (int)mi(m, "ple.heads_per_ngram");
        c->eng_hd = (int)mi(m, "embedding_length_per_layer_input");
        c->eng_cols = (c->eng_ngram - 1) * c->eng_hpn;
        if (c->eng_ngram < 2 || c->eng_hpn < 1 || c->eng_hd < 1) die("engram geometry");
        for (int e = 0; e < c->eng_n; e++) {
            int l = (int)arr_f(ly, (uint64_t)e);
            if (l < 0 || l >= c->n_layer) die("engram layer %d is outside the trunk", l);
            c->eng_of[l] = e;
        }
        const gguf_kv *mu = arr_need(m, "ple.layer_multipliers", (uint64_t)(c->eng_n * c->eng_ngram));
        const gguf_kv *of = arr_need(m, "ple.head_offsets", (uint64_t)(c->eng_n * c->eng_cols));
        const gguf_kv *pr = arr_need(m, "ple.head_vocab_sizes", (uint64_t)(c->eng_n * c->eng_cols));
        c->eng_mult = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)(c->eng_n * c->eng_ngram));
        c->eng_off = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)(c->eng_n * c->eng_cols));
        c->eng_prime = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)(c->eng_n * c->eng_cols));
        if (!c->eng_mult || !c->eng_off || !c->eng_prime) die("out of memory");
        for (int i = 0; i < c->eng_n * c->eng_ngram; i++) c->eng_mult[i] = arr_u(mu, (uint64_t)i);
        for (int i = 0; i < c->eng_n * c->eng_cols; i++) {
            c->eng_off[i] = arr_u(of, (uint64_t)i);
            c->eng_prime[i] = arr_u(pr, (uint64_t)i);
            if (!c->eng_prime[i]) die("engram bucket count 0");
        }
        const gguf_kv *map = kv_need(m, "engram.token_map");
        if (map->type != GGUF_T_ARRAY) die("engram.token_map is not an array");
        c->eng_map_n = (int)map->n;
        c->eng_map = (int64_t *)malloc(sizeof(int64_t) * (size_t)(c->eng_map_n + 1));
        if (!c->eng_map) die("out of memory");
        for (int i = 0; i < c->eng_map_n; i++) c->eng_map[i] = (int64_t)arr_f(map, (uint64_t)i);
        int pad = (int)mi(m, "engram.pad_token_id");
        if (pad < 0 || pad >= c->eng_map_n || c->eng_map[pad] < 0) die("engram pad token is not mapped");
        c->eng_pad = c->eng_map[pad];
    }
}

static float *rope_freqs(float base, int n) {
    float *f = falloc(n / 2);
    for (int i = 0; i < n / 2; i++) f[i] = powf(base, -2.0f * (float)i / (float)n);
    return f;
}

/* Rotate the last n_rot values of v (consecutive pairs) to position pos. */
static void rope(float *v, int len, const float *inv, int n_rot, int pos) {
    float *r = v + len - n_rot;
    for (int i = 0; i < n_rot / 2; i++) {
        const float th = (float)pos * inv[i], c = cosf(th), s = sinf(th);
        const float a = r[2 * i], b = r[2 * i + 1];
        r[2 * i] = a * c - b * s;
        r[2 * i + 1] = a * s + b * c;
    }
}

/* Slots a layer from the room left once the dense weights are in: the free memory now
 * (MemAvailable), or with RAM_GB set at most RAM_GB less what the process holds.
 * row_bytes: a slot of every MoE layer (the draft layer's experts are bigger). */
static int expert_cap_auto(Model *m, int64_t row_bytes) {
    long long avail = 0;
    FILE *f = fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof line, f)) if (sscanf(line, "MemAvailable: %lld kB", &avail) == 1) break;
        fclose(f);
    }
    /* the state of a full context, the prompt's buffers and the OS */
    const Cfg *c = &m->c;
    double per_pos = 0;
    for (int il = 0; il < c->n_layer + m->mtp; il++)
        per_pos += 4.0 * (c->kv_rank + c->n_rot) + (m->L[il].has_idx ? 4.0 * c->idx_hd * (2.0 + 1.0 / c->kpool) : 0);
    const double reserve = 3e9 + per_pos * m->max_ctx;
    double room = (double)avail * 1024.0;
    const char *rg = getenv("RAM_GB");
    if (rg && atof(rg) > 0) {
        const double budget = atof(rg) * 1e9 - rss_gb() * 1e9;
        if (budget < room) room = budget;
        fprintf(stderr, "[hy4f] RAM_GB %s: %.1f GB for the expert cache and the state\n", rg, room / 1e9);
    }
    room -= reserve;
    int cap = room > 0 ? (int)(room / (double)row_bytes) : 0;
    if (cap < m->c.n_used) cap = m->c.n_used;
    return cap > m->c.n_expert ? m->c.n_expert : cap;
}

static void ablate_load(Model *m) {
    const char *path = getenv("HY4F_ABLATE");
    if (!path || !*path) return;
    FILE *f = fopen(path, "rb");
    if (!f) die("HY4F_ABLATE %s: %s", path, strerror(errno));
    int32_t d[4];
    if (fread(d, 4, 4, f) != 4) die("HY4F_ABLATE: file too short");
    const Cfg *c = &m->c;
    if (d[0] != c->n_layer + 1 || d[1] != HY_HC || d[3] != c->n_embd || d[2] < 1)
        die("HY4F_ABLATE: [%d, %d, %d, %d] does not fit this model ([%d, 4, k, %d])", d[0], d[1], d[2], d[3], c->n_layer + 1, c->n_embd);
    int64_t n = (int64_t)d[0] * d[1] * d[2] * d[3];
    m->abl.v = falloc(n);
    if (fread(m->abl.v, sizeof(float), (size_t)n, f) != (size_t)n) die("HY4F_ABLATE: size does not match its header");
    char extra;
    if (fread(&extra, 1, 1, f) == 1) die("HY4F_ABLATE: size does not match its header");
    fclose(f);
    m->abl.k = d[2];
    const char *s = getenv("HY4F_ABLATE_SCALE");
    m->abl.scale = s && *s ? (float)atof(s) : 1.0f;
    fprintf(stderr, "[hy4f] refusal directions from %s (%d per stream, scale %g)\n", path, m->abl.k, (double)m->abl.scale);
}

/* x: the 4 streams of one position at point l (layer l's input, n_layer: the head's). */
static void ablate_apply(const Model *m, int l, float *x) {
    const int n = m->c.n_embd, k = m->abl.k;
    for (int s = 0; s < HY_HC; s++) {
        float *xs = x + (int64_t)s * n;
        for (int j = 0; j < k; j++) {
            const float *v = m->abl.v + (((int64_t)l * HY_HC + s) * k + j) * n;
            float d = 0;
            for (int i = 0; i < n; i++) d += xs[i] * v[i];
            d *= m->abl.scale;
            if (d != 0.0f) for (int i = 0; i < n; i++) xs[i] -= d * v[i];
        }
    }
}

static void model_load(Model *m, const char *gguf_path, int cap, int max_ctx) {
    memset(m, 0, sizeof *m);
    if (gguf_open(&m->g, gguf_path)) die("GGUF: %s", m->g.err);
#ifdef POSIX_FADV_RANDOM
    /* experts and Engram rows are read where the router and the hash send them */
    for (int f = 0; f < m->g.n_files; f++) posix_fadvise(m->g.fds[f], 0, 0, POSIX_FADV_RANDOM);
#endif
    cfg_load(m);
    Cfg *c = &m->c;
    double t0 = now_s();
    const int n = c->n_embd, kw = c->kv_rank + c->n_rot, nope = c->key_len - c->n_rot;
    m->tok_embd = mat_load(m, "token_embd.weight", n, c->n_vocab, 0);
    m->out_w = mat_load(m, "output.weight", n, c->n_vocab, 1);
    m->out_norm = vec_load(m, "output_norm.weight", n);
    m->out_hc = hcw_load(m, "output_hc", HY_HC, 1);
    float *f_full = rope_freqs(c->rope_base, c->n_rot), *f_swa = rope_freqs(c->rope_base_swa, c->n_rot);
    const int mtp = env_int("HY4F_MTP", 0);
    m->mtp = c->has_mtp && (mtp == 1 || mtp == 2);
    m->spec = m->mtp && mtp == 1;
    m->draft = m->tpend = -1;
    {   /* HY4F_MTP_MIN: below it the verify's second row costs more than its expected token */
        const char *e = getenv("HY4F_MTP_MIN");
        m->mtp_min = e && *e ? atof(e) : 0.6;
    }
    m->L = (Layer *)calloc((size_t)c->n_layer + 1, sizeof(Layer));
    if (!m->L) die("out of memory");
    int64_t ex_max = 0, row_bytes = 0;
    int moe_layers = 0;
    for (int il = 0; il < c->n_layer + m->mtp; il++) {
        Layer *l = &m->L[il];
        const int mt = il == c->n_layer;   /* the draft layer: no hyper-connections, no Engram */
        char p[64], nm[160];
        snprintf(p, sizeof p, "blk.%d.", il);
#define NM(s) (snprintf(nm, sizeof nm, "%s%s", p, s), nm)
        const int nh = c->n_head[il];
        l->nh = nh; l->swa = c->swa[il];
        l->inv_freq = l->swa ? f_swa : f_full;
        if (!mt) {
            snprintf(nm, sizeof nm, "blk.%d.hc_attn", il); l->hc_attn = hcw_load(m, nm, 2 * HY_HC, 2);
            snprintf(nm, sizeof nm, "blk.%d.hc_ffn", il); l->hc_ffn = hcw_load(m, nm, 2 * HY_HC, 2);
        } else {
            m->eh_proj = mat_load(m, NM("nextn.eh_proj.weight"), 2 * n, n, 1);
            m->enorm = vec_load(m, NM("nextn.enorm.weight"), n);
            m->hnorm = vec_load(m, NM("nextn.hnorm.weight"), n);
            m->sh_norm = vec_load(m, NM("nextn.shared_head_norm.weight"), n);
            m->hlast = falloc(n); m->hpend = falloc(n);
        }
        l->attn_norm = vec_load(m, NM("attn_norm.weight"), n);
        l->q_a = mat_load(m, NM("attn_q_a.weight"), n, c->q_lora, 1);
        l->q_a_norm = vec_load(m, NM("attn_q_a_norm.weight"), c->q_lora);
        l->q_b = mat_load(m, NM("attn_q_b.weight"), c->q_lora, nh * c->key_len, 1);
        l->kv_a = mat_load(m, NM("attn_kv_a_mqa.weight"), n, kw, 1);
        l->kv_a_norm = vec_load(m, NM("attn_kv_a_norm.weight"), c->kv_rank);
        l->k_b = mat_load(m, NM("attn_k_b.weight"), nope, nh * c->kv_rank, 0);
        l->v_b = mat_load(m, NM("attn_v_b.weight"), c->kv_rank, nh * c->val_len, 0);
        l->sinks = vec_load(m, NM("attn_sinks.weight"), nh);
        l->gate = mat_load(m, NM("attn_gate.weight"), n, nh * c->val_len, 1);
        l->out = mat_load(m, NM("attn_output.weight"), nh * c->val_len, n, 1);
        l->post_attn_norm = vec_load(m, NM("post_attention_norm.weight"), n);
        l->ffn_norm = vec_load(m, NM("ffn_norm.weight"), n);
        l->post_ffw_norm = vec_load(m, NM("post_ffw_norm.weight"), n);
        if (c->kpool && gguf_find(&m->g, NM("indexer.attn_k.weight"))) {
            if (l->swa) die("layer %d: a sliding-window layer cannot own an indexer", il);
            Indexer *x = &l->ix;
            const int ih = c->idx_hd;
            l->has_idx = 1;
            x->k = mat_load(m, NM("indexer.attn_k.weight"), n, ih, 1);
            x->k_norm = vec_load(m, NM("indexer.k_norm.weight"), ih);
            x->value = mat_load(m, NM("indexer_compressor_value.weight"), ih, ih, 1);
            x->gate = mat_load(m, NM("indexer_compressor_gate.weight"), ih, ih, 1);
            x->ape = vec_load(m, NM("indexer_compressor_ape.weight"), (int64_t)c->kpool * ih);
            x->comp_norm = vec_load(m, NM("indexer_compressor_norm.weight"), ih);
            x->q_b = mat_load(m, NM("indexer.attn_q_b.weight"), c->q_lora, c->idx_nh * ih, 1);
            x->proj = mat_load(m, NM("indexer.proj.weight"), n, c->idx_nh, 1);
        }
        if (c->eng_of[il] >= 0) {
            EngramL *e = &l->en;
            e->gate = vec_load(m, NM("engram_gate.weight"), (int64_t)HY_HC * n);
            e->hc_scale = vec_load(m, NM("engram_hc_scale.weight"), (int64_t)HY_HC * n);
            e->kv = mat_load(m, NM("engram_kv.weight"), c->eng_cols * c->eng_hd, (HY_HC + 1) * n, 1);
            e->kv_b = vec_load(m, NM("engram_kv_b.weight"), (int64_t)(HY_HC + 1) * n);
            e->lookup_norm = vec_load(m, NM("engram_lookup_norm.weight"), (int64_t)c->eng_cols * c->eng_hd);
            e->pre_gamma = vec_load(m, NM("engram_pre_gamma.weight"), n);
        }
        if (il < c->n_dense) {
            const gguf_tensor *g = tensor_need(m, NM("ffn_gate.weight"));
            const int ff = (int)g->ne[1];
            l->ffn_gate = mat_load(m, NM("ffn_gate.weight"), n, ff, 1);
            l->ffn_up = mat_load(m, NM("ffn_up.weight"), n, ff, 1);
            l->ffn_down = mat_load(m, NM("ffn_down.weight"), ff, n, 1);
        } else {
            l->moe = 1; moe_layers += !mt;
            l->gate_inp = mat_load(m, NM("ffn_gate_inp.weight"), n, c->n_expert, 1);
            l->exp_bias = vec_load(m, NM("exp_probs_b.bias"), c->n_expert);
            l->routed_down = mat_load(m, NM("ffn_routed_down.weight"), n, c->n_lat, 1);
            l->routed_up = mat_load(m, NM("ffn_routed_up.weight"), c->n_lat, n, 1);
            const gguf_tensor *sg = tensor_need(m, NM("ffn_gate_shexp.weight"));
            const int sff = (int)sg->ne[1];
            l->sh_gate = mat_load(m, NM("ffn_gate_shexp.weight"), n, sff, 1);
            l->sh_up = mat_load(m, NM("ffn_up_shexp.weight"), n, sff, 1);
            l->sh_down = mat_load(m, NM("ffn_down_shexp.weight"), sff, n, 1);
            static const char *kinds[3] = { "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight" };
            l->ex_total = 0;
            for (int k = 0; k < 3; k++) {
                const gguf_tensor *t = tensor_need(m, NM(kinds[k]));
                const int cols = k < 2 ? c->n_lat : c->n_ff_exp, rows = k < 2 ? c->n_ff_exp : c->n_lat;
                if (t->ne[0] != cols || t->ne[1] != rows || t->ne[2] != c->n_expert)
                    die("%s: shape [%lld, %lld, %lld], expected [%d, %d, %d]", nm, (long long)t->ne[0], (long long)t->ne[1],
                        (long long)t->ne[2], cols, rows, c->n_expert);
                if (!gq_blk_decoder(t->type) && t->type != GQ_F32 && t->type != GQ_F16 && t->type != GQ_BF16)
                    die("%s: ggml type %s is not supported", nm, gq_type_name(t->type));
                l->ex[k] = t; l->ex_t[k] = t->type; l->ex_rows[k] = rows; l->ex_cols[k] = cols;
                l->ex_bytes[k] = gq_row_bytes(t->type, cols) * rows;
                l->ex_off[k] = l->ex_total;
                /* each part of a slot starts 64-byte aligned */
                l->ex_total += (l->ex_bytes[k] + 63) / 64 * 64;
            }
            if (l->ex_total > ex_max) ex_max = l->ex_total;
            row_bytes += l->ex_total;
        }
#undef NM
    }
    m->max_ctx = max_ctx;
    if (cap <= 0) cap = moe_layers ? expert_cap_auto(m, row_bytes) : 1;
    if (cap > c->n_expert) cap = c->n_expert;
    m->ecap = cap;
    for (int il = 0; il < c->n_layer + m->mtp; il++) {
        Layer *l = &m->L[il];
        if (!l->moe) continue;
        l->slot = (Slot *)calloc((size_t)cap, sizeof(Slot));
        l->where = (int *)malloc(sizeof(int) * (size_t)c->n_expert);
        if (!l->slot || !l->where) die("out of memory");
        for (int s = 0; s < cap; s++) l->slot[s].eid = -1;
        for (int e = 0; e < c->n_expert; e++) l->where[e] = -1;
    }
    /* A cache that holds every expert is filled now (HY4F_PRELOAD=0: as they are routed): the
     * first prompt and the decode after it then read none of them from the disk */
    if (cap == c->n_expert && moe_layers && env_int("HY4F_PRELOAD", 1)) {
        const double tp = now_s();
        const int E = c->n_expert;
        int bad = 0;
        #pragma omp parallel for schedule(dynamic, 1) reduction(|:bad)
        for (int64_t t = 0; t < (int64_t)(c->n_layer + m->mtp) * E; t++) {
            Layer *l = &m->L[t / E];
            const int e = (int)(t % E);
            Slot *sl = l->moe ? &l->slot[e] : NULL;
            if (sl && !(sl->buf = (uint8_t *)aligned_alloc(64, (size_t)l->ex_total))) bad = 1;
            if (sl && sl->buf) {
                for (int part = 0; part < 3; part++)
                    bad |= gguf_read(&m->g, l->ex[part], sl->buf + l->ex_off[part], (int64_t)e * l->ex_bytes[part], l->ex_bytes[part]) != 0;
                sl->eid = e; sl->stamp = 0;
                l->where[e] = e;
            }
        }
        if (bad) die("the expert preload could not read or hold every expert");
        fprintf(stderr, "[hy4f] every routed expert in RAM in %.1fs (%.1f GB; HY4F_PRELOAD=0: as they are routed)\n",
                now_s() - tp, (double)row_bytes * E / 1e9);
    }
    if (c->eng_n) {
        m->eng_tab = tensor_need(m, "per_layer_token_embd.weight");
        m->eng_type = m->eng_tab->type;
        if (m->eng_tab->ne[0] != c->eng_hd || !type_decodable(m->eng_type)) die("per_layer_token_embd: row width or type");
        m->eng_rb = gq_row_bytes(m->eng_type, c->eng_hd);
        int64_t rows = m->eng_tab->ne[1];
        for (int i = 0; i < c->eng_n * c->eng_cols; i++)
            if (c->eng_off[i] + c->eng_prime[i] > (uint64_t)rows) die("engram head %d reaches past the table's %lld rows", i, (long long)rows);
        int want = env_int("HY4F_ENGRAM_ROWS", 1 << 20), sz = 1;
        while (sz < want && sz < (1 << 28)) sz <<= 1;
        m->ec_mask = sz - 1;
        m->ec_id = (int64_t *)malloc(sizeof(int64_t) * (size_t)sz);
        m->ec_data = (uint8_t *)malloc((size_t)sz * (size_t)m->eng_rb);
        if (!m->ec_id || !m->ec_data) die("out of memory for the Engram row cache");
        for (int i = 0; i < sz; i++) m->ec_id[i] = -1;
    }
    m->toks = (int *)malloc(sizeof(int) * (size_t)max_ctx);
    if (!m->toks) die("out of memory");
    ablate_load(m);
    fprintf(stderr, "[hy4f] %d layers (%d MoE%s), %d experts top-%d, %d vocab; resident %.2f GB in %.1fs; "
            "experts %.2f MB each, %d slots a layer (%.1f GB at most); context %d\n",
            c->n_layer, moe_layers, m->mtp ? ", the draft layer" : "", c->n_expert, c->n_used, c->n_vocab,
            (double)m->dense_bytes / 1e9, now_s() - t0, (double)ex_max / 1e6, cap, (double)row_bytes * cap / 1e9, max_ctx);
}

/* ---------------- matrix products ---------------- */

/* y[S][rows] = W x[S][cols]. */
static void mm(float *y, const Mat *w, const float *x, int S) {
    if (gq_int_ok(w->t, w->cols)) {
        static gq_act a;
        if (gq_act_set(&a, x, S, w->cols)) die("out of memory (activations)");
        gq_matmul_act(y, &a, w->w, w->t, w->rows);
    } else if (gq_matmul_f32(y, x, w->w, w->t, S, w->cols, w->rows)) {
        die("matrix of type %s cannot be multiplied", gq_type_name(w->t));
    }
}

/* nh row groups of one matrix (file rows, no interleave), group h applied to the first
 * cols values at x + s*xs + h*hx: y[s][h][R]. */
static void gm(float *y, const Mat *w, int nh, const float *x, int xs, int hx, int S) {
    const int R = w->rows / nh, C = w->cols;
    if (gq_int_ok(w->t, C) && gq_r16_base(w->t) < 0) {
        static gq_act *acts; static int nacts;
        static float *buf; static int64_t nbuf;
        if (nacts < nh) {
            acts = (gq_act *)realloc(acts, sizeof(gq_act) * (size_t)nh);
            if (!acts) die("out of memory");
            memset(acts + nacts, 0, sizeof(gq_act) * (size_t)(nh - nacts));
            nacts = nh;
        }
        if (nbuf < (int64_t)nh * S * C) { free(buf); nbuf = (int64_t)nh * S * C; buf = falloc(nbuf); }
        int bad = 0;
        #pragma omp parallel for schedule(static) reduction(|:bad)
        for (int h = 0; h < nh; h++) {
            float *b = buf + (int64_t)h * S * C;
            for (int s = 0; s < S; s++) memcpy(b + (int64_t)s * C, x + (int64_t)s * xs + (int64_t)h * hx, sizeof(float) * (size_t)C);
            bad |= gq_act_set(&acts[h], b, S, C) != 0;
        }
        if (bad) die("out of memory (activations)");
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < nh * R; i++) {
            const int h = i / R;
            gq_row_all(y + i, nh * R, &acts[h], w->w + (int64_t)i * w->rb, w->t, C);
        }
        return;
    }
    #pragma omp parallel
    {
        float *row = falloc(C);
        #pragma omp for schedule(static)
        for (int i = 0; i < nh * R; i++) {
            const int h = i / R;
            gq_dequant_row(w->t, w->w + (int64_t)i * w->rb, row, C);
            for (int s = 0; s < S; s++) y[(int64_t)s * nh * R + i] = gq_dot_f32(row, x + (int64_t)s * xs + (int64_t)h * hx, C);
        }
        free(row);
    }
}

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

static void rmsnorm(float *o, const float *x, const float *w, int n, float eps) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    const float s = 1.0f / sqrtf(ss / (float)n + eps);
    if (w) for (int i = 0; i < n; i++) o[i] = x[i] * s * w[i];
    else for (int i = 0; i < n; i++) o[i] = x[i] * s;
}

/* ---------------- tracing ---------------- */

static const char *g_dump;
static void dump(const char *name, int il, const float *v, int64_t n) {
    if (!g_dump) return;
    char path[1024];
    if (il < 0) snprintf(path, sizeof path, "%s/%s.f32", g_dump, name);
    else snprintf(path, sizeof path, "%s/%s-%d.f32", g_dump, name, il);
    FILE *f = fopen(path, "ab");
    if (!f || fwrite(v, sizeof(float), (size_t)n, f) != (size_t)n) die("HY4F_DUMP: cannot write %s", path);
    fclose(f);
}

/* ---------------- state ---------------- */

static void state_grow(Model *m, int need) {
    const Cfg *c = &m->c;
    const int kw = c->kv_rank + c->n_rot;
    for (int il = 0; il < c->n_layer + m->mtp; il++) {
        Layer *l = &m->L[il];
        if (l->cap_pos >= need) continue;
        int cap = l->cap_pos ? l->cap_pos : 256;
        while (cap < need) cap *= 2;
        if (cap > m->max_ctx) cap = m->max_ctx;
        l->keys = (float *)realloc(l->keys, sizeof(float) * (size_t)cap * kw);
        if (!l->keys) die("out of memory for the key rows (%d positions)", cap);
        if (l->has_idx) {
            l->vg = (float *)realloc(l->vg, sizeof(float) * (size_t)cap * 2 * c->idx_hd);
            l->pools = (float *)realloc(l->pools, sizeof(float) * (size_t)(cap / c->kpool + 1) * c->idx_hd);
            if (!l->vg || !l->pools) die("out of memory for the indexer rows");
        }
        l->cap_pos = cap;
    }
}

/* ---------------- Engram ---------------- */

static int64_t eng_cid(const Cfg *c, int tok) {
    return tok >= 0 && tok < c->eng_map_n ? c->eng_map[tok] : -1;
}

/* Row ids of module e for the token at pos (the held sequence holds it and its context);
 * 0 when the token has no compressed id (no Engram signal at all). */
static int eng_ids(const Model *m, int e, int pos, int64_t *ids) {
    const Cfg *c = &m->c;
    const int ng = c->eng_ngram, nh = c->eng_hpn;
    const int64_t c0 = eng_cid(c, m->toks[pos]);
    if (c0 < 0) return 0;
    uint64_t toks[16];
    for (int s = 0; s < ng; s++) toks[s] = (uint64_t)c->eng_pad;
    toks[0] = (uint64_t)c0;
    for (int s = 1; s < ng && s <= pos; s++) {
        const int64_t ci = eng_cid(c, m->toks[pos - s]);
        if (ci >= 0) toks[s] = (uint64_t)ci;
    }
    const uint64_t *mult = c->eng_mult + (int64_t)e * ng;
    uint64_t rolling = toks[0] * mult[0];
    for (int o = 1; o < ng; o++) {
        rolling ^= toks[o] * mult[o];
        for (int h = 0; h < nh; h++) {
            const int col = (o - 1) * nh + h, k = e * c->eng_cols + col;
            ids[col] = (int64_t)(rolling % c->eng_prime[k] + c->eng_off[k]);
        }
    }
    return 1;
}

/* rows[e][s][col][hd] and live[e][s] for every Engram module and token of a forward at p0. */
static void eng_fetch(Model *m, int p0, int S, float *rows, unsigned char *live) {
    const Cfg *c = &m->c;
    const int cols = c->eng_cols, hd = c->eng_hd;
    const int64_t total = (int64_t)c->eng_n * S * cols;
    int64_t *ids = (int64_t *)malloc(sizeof(int64_t) * (size_t)total);
    int64_t *miss = (int64_t *)malloc(sizeof(int64_t) * (size_t)total);
    if (!ids || !miss) die("out of memory");
    for (int e = 0; e < c->eng_n; e++)
        for (int s = 0; s < S; s++) {
            int64_t *id = ids + ((int64_t)e * S + s) * cols;
            live[e * S + s] = (unsigned char)eng_ids(m, e, p0 + s, id);
            if (!live[e * S + s]) for (int k = 0; k < cols; k++) id[k] = -1;
        }
    int64_t nmiss = 0;
    for (int64_t i = 0; i < total; i++) {
        if (ids[i] < 0) { memset(rows + i * hd, 0, sizeof(float) * (size_t)hd); continue; }
        const int64_t slot = (int64_t)(((uint64_t)ids[i] * 0x9E3779B97F4A7C15ull) >> 20) & m->ec_mask;
        if (m->ec_id[slot] == ids[i]) {
            gq_dequant_row(m->eng_type, m->ec_data + slot * m->eng_rb, rows + i * hd, hd);
            m->eng_hits++;
        } else miss[nmiss++] = i;
    }
    if (nmiss) {
        uint8_t *raw = (uint8_t *)malloc((size_t)(nmiss * m->eng_rb));
        if (!raw) die("out of memory");
        double t0 = now_s();
        int bad = 0;
        /* the whole team reads: a smaller num_threads team between the compute regions
         * makes libgomp re-dock the pool each time (17x slower token by token at 24) */
        #pragma omp parallel for schedule(dynamic, 16) reduction(|:bad)
        for (int64_t k = 0; k < nmiss; k++)
            bad |= gguf_read(&m->g, m->eng_tab, raw + k * m->eng_rb, ids[miss[k]] * m->eng_rb, m->eng_rb) != 0;
        if (bad) die("Engram row read failed");
        m->t_read += now_s() - t0;
        for (int64_t k = 0; k < nmiss; k++) {
            const int64_t i = miss[k];
            gq_dequant_row(m->eng_type, raw + k * m->eng_rb, rows + i * hd, hd);
            const int64_t slot = (int64_t)(((uint64_t)ids[i] * 0x9E3779B97F4A7C15ull) >> 20) & m->ec_mask;
            m->ec_id[slot] = ids[i];
            memcpy(m->ec_data + slot * m->eng_rb, raw + k * m->eng_rb, (size_t)m->eng_rb);
        }
        m->eng_miss += (uint64_t)nmiss;
        free(raw);
    }
    free(ids); free(miss);
}

/* The Engram module of layer il on the streams x[S][4n] (rows/live of module e). */
static void engram_run(Model *m, int il, const float *rows, const unsigned char *live, float *x, int S) {
    const Cfg *c = &m->c;
    const EngramL *e = &m->L[il].en;
    const int n = c->n_embd, w = c->eng_cols * c->eng_hd, nk = (HY_HC + 1) * n;
    float *r = falloc((int64_t)S * w), *kv = falloc((int64_t)S * nk);
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < S; s++)
        for (int col = 0; col < c->eng_cols; col++) {
            const int64_t o = (int64_t)s * w + (int64_t)col * c->eng_hd;
            rmsnorm(r + o, rows + o, e->lookup_norm + (int64_t)col * c->eng_hd, c->eng_hd, HY_ENGRAM_EPS);
        }
    if (g_dump) for (int s = 0; s < S; s++) dump("engram_rows_normed", il, r + (int64_t)s * w, w);
    mm(kv, &e->kv, r, S);
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < S; s++) {
        float *k = kv + (int64_t)s * nk, *xs = x + (int64_t)s * HY_HC * n;
        for (int j = 0; j < nk; j++) k[j] += e->kv_b[j];
        if (!live[s]) continue;
        float *signal = falloc(n), *xn = falloc(n), *kn = falloc(n);
        rmsnorm(signal, k + HY_HC * n, e->pre_gamma, n, HY_ENGRAM_EPS);
        for (int st = 0; st < HY_HC; st++) {
            rmsnorm(xn, xs + (int64_t)st * n, NULL, n, HY_ENGRAM_EPS);
            rmsnorm(kn, k + (int64_t)st * n, NULL, n, HY_ENGRAM_EPS);
            float d = 0;
            for (int j = 0; j < n; j++) d += xn[j] * kn[j] * e->gate[(int64_t)st * n + j];
            d /= sqrtf((float)n);
            const float g = sigmoidf(copysignf(1.0f, d) * sqrtf(fmaxf(fabsf(d), 1e-6f)));
            for (int j = 0; j < n; j++) xs[(int64_t)st * n + j] += signal[j] * (g + e->hc_scale[(int64_t)st * n + j]);
        }
        free(signal); free(xn); free(kn);
    }
    free(r); free(kv);
}

/* ---------------- hyper-connections ---------------- */

/* For each position: the sublayer's normed input h[s][n] and the write-back gates post[s][4]. */
static void hc_in(Model *m, const Hcw *w, const float *norm, const float *x, int S, float *h, float *post, int il) {
    const Cfg *c = &m->c;
    const int n = c->n_embd, nm = w->f.rows;
    float *flat = falloc((int64_t)S * HY_HC * n), *mix = falloc((int64_t)S * nm);
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < S; s++) rmsnorm(flat + (int64_t)s * HY_HC * n, x + (int64_t)s * HY_HC * n, NULL, HY_HC * n, c->eps);
    mm(mix, &w->f, flat, S);
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < S; s++) {
        const float *mx = mix + (int64_t)s * nm, *xs = x + (int64_t)s * HY_HC * n;
        float pre[HY_HC];
        for (int i = 0; i < HY_HC; i++) pre[i] = sigmoidf(mx[i] * w->scale[0] + w->base[i]) + c->hc_eps;
        if (post) for (int i = 0; i < HY_HC; i++) post[s * HY_HC + i] = sigmoidf(mx[HY_HC + i] * w->scale[1] + w->base[HY_HC + i]) * c->hc_mag + c->hc_eps;
        float *cur = flat + (int64_t)s * HY_HC * n;   /* its own row is no longer needed */
        for (int j = 0; j < n; j++) {
            float a = 0;
            for (int i = 0; i < HY_HC; i++) a += xs[(int64_t)i * n + j] * pre[i];
            cur[j] = a;
        }
        rmsnorm(h + (int64_t)s * n, cur, norm, n, c->eps);
    }
    if (g_dump && il >= 0) for (int s = 0; s < S; s++) dump("hc_mixes", il, mix + (int64_t)s * nm, nm);
    free(flat); free(mix);
}

static void hc_out(float *x, const float *y, const float *post, int S, int n) {
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < S; s++)
        for (int i = 0; i < HY_HC; i++) {
            float *xs = x + ((int64_t)s * HY_HC + i) * n;
            const float *ys = y + (int64_t)s * n;
            const float p = post[s * HY_HC + i];
            for (int j = 0; j < n; j++) xs[j] += ys[j] * p;
        }
}

/* ---------------- attention ---------------- */

/* The key ranges position pos attends: [a, b) pairs, ascending. */
typedef struct { int n; int r[2 * 1024 + 4]; } Ranges;

/* Best score first; equal scores (the relu leaves 0 where every head is negative) by group,
 * the earliest first. */
static int idx_score_desc(const void *a, const void *b) {
    const float x = ((const float *)a)[0], y = ((const float *)b)[0];
    int ia, ib;
    memcpy(&ia, (const float *)a + 1, sizeof ia);
    memcpy(&ib, (const float *)b + 1, sizeof ib);
    return x < y ? 1 : x > y ? -1 : (ia > ib) - (ia < ib);
}

static int int_asc(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }

/* The groups a sparse layer keeps for position pos (more than idx_top complete groups behind
 * it): the idx_top best by the indexer's score, in ascending order. */
static int idx_select(const Cfg *c, const Layer *l, const float *q, const float *w, int npools, int *out) {
    const int n = c->idx_hd;
    float *sc = falloc(2 * (int64_t)npools);
    for (int p = 0; p < npools; p++) {
        const float *pk = l->pools + (int64_t)p * n;
        float s = 0;
        for (int h = 0; h < c->idx_nh; h++) {
            float d = gq_dot_f32(q + (int64_t)h * n, pk, n);
            s += w[h] * (d > 0 ? d : 0);
        }
        sc[2 * p] = s;
        memcpy(&sc[2 * p + 1], &p, sizeof(int));
    }
    qsort(sc, (size_t)npools, 2 * sizeof(float), idx_score_desc);
    for (int i = 0; i < c->idx_top; i++) memcpy(&out[i], &sc[2 * i + 1], sizeof(int));
    free(sc);
    qsort(out, (size_t)c->idx_top, sizeof(int), int_asc);
    return c->idx_top;
}

/* One position's attention over its key ranges, heads [h0, h1) of qcat [nh][kw], for the
 * keys from rank k0 to k1 of the ranges' concatenation: the partial softmax (max, sum,
 * unnormalized mix) of each head. */
static void attend_part(const float *keys, int kw, int kr, const Ranges *rg, int k0, int k1, const float *qcat, int nh,
                        float scale, float *pm, float *pl, float *po) {
    const int nk = k1 - k0;
    float *sc = falloc((int64_t)nh * (nk > 0 ? nk : 1));
    const float **row = (const float **)malloc(sizeof(float *) * (size_t)(nk > 0 ? nk : 1));
    if (!row) die("out of memory");
    int j = 0, rank = 0;
    for (int i = 0; i < rg->n && j < nk; i++) {
        const int a = rg->r[2 * i], b = rg->r[2 * i + 1];
        for (int p = a; p < b; p++, rank++)
            if (rank >= k0 && rank < k1) row[j++] = keys + (int64_t)p * kw;
    }
    for (int k = 0; k < nk; k++)
        for (int h = 0; h < nh; h++) sc[(int64_t)h * nk + k] = gq_dot_f32(row[k], qcat + (int64_t)h * kw, kw) * scale;
    for (int h = 0; h < nh; h++) {
        float *s = sc + (int64_t)h * nk, mx = -INFINITY, sum = 0;
        for (int k = 0; k < nk; k++) mx = s[k] > mx ? s[k] : mx;
        for (int k = 0; k < nk; k++) { s[k] = expf(s[k] - mx); sum += s[k]; }
        pm[h] = mx; pl[h] = sum;
        memset(po + (int64_t)h * kr, 0, sizeof(float) * (size_t)kr);
    }
    for (int k = 0; k < nk; k++) {
        const float *kv = row[k];
        for (int h = 0; h < nh; h++) {
            const float p = sc[(int64_t)h * nk + k];
            float *o = po + (int64_t)h * kr;
            for (int d = 0; d < kr; d++) o[d] += p * kv[d];
        }
    }
    free(sc); free(row);
}

static int ranges_len(const Ranges *rg) {
    int t = 0;
    for (int i = 0; i < rg->n; i++) t += rg->r[2 * i + 1] - rg->r[2 * i];
    return t;
}

/* Attention of layer il for S positions from p0 on the normed inputs h[S][n]: out[S][n]. */
static void attention(Model *m, int il, const float *h, int S, int p0, float *out) {
    const Cfg *c = &m->c;
    Layer *l = &m->L[il];
    const int n = c->n_embd, nh = l->nh, kl = c->key_len, kr = c->kv_rank, nr = c->n_rot, kw = kr + nr;
    const int nope = kl - nr, vl = c->val_len;
    float *qa = falloc((int64_t)S * c->q_lora), *q = falloc((int64_t)S * nh * kl), *kv = falloc((int64_t)S * kw);
    float *gt = falloc((int64_t)S * nh * vl);
    mm(qa, &l->q_a, h, S);
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < S; s++) rmsnorm(qa + (int64_t)s * c->q_lora, qa + (int64_t)s * c->q_lora, l->q_a_norm, c->q_lora, c->eps);
    if (g_dump) for (int s = 0; s < S; s++) dump("q_resid", il, qa + (int64_t)s * c->q_lora, c->q_lora);
    mm(q, &l->q_b, qa, S);
    mm(kv, &l->kv_a, h, S);
    mm(gt, &l->gate, h, S);
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < S; s++) {
        for (int hh = 0; hh < nh; hh++) rope(q + ((int64_t)s * nh + hh) * kl, kl, l->inv_freq, nr, p0 + s);
        float *k = l->keys + (int64_t)(p0 + s) * kw;
        const float *src = kv + (int64_t)s * kw;
        rmsnorm(k, src, l->kv_a_norm, kr, c->eps);
        memcpy(k + kr, src + kr, sizeof(float) * (size_t)nr);
        rope(k, kw, l->inv_freq, nr, p0 + s);
    }
    if (g_dump) for (int s = 0; s < S; s++) {
        dump("kv_cmpr", il, l->keys + (int64_t)(p0 + s) * kw, kr);
        dump("k_pe", il, l->keys + (int64_t)(p0 + s) * kw + kr, nr);
    }
    /* the key ranges of every position */
    Ranges *rg = (Ranges *)malloc(sizeof(Ranges) * (size_t)S);
    if (!rg) die("out of memory");
    if (l->has_idx) {
        const int ih = c->idx_hd, kp = c->kpool;
        float *ik = falloc((int64_t)S * ih), *iv = falloc((int64_t)S * ih), *ig = falloc((int64_t)S * ih);
        mm(ik, &l->ix.k, h, S);
        for (int s = 0; s < S; s++) rmsnorm(ik + (int64_t)s * ih, ik + (int64_t)s * ih, l->ix.k_norm, ih, c->eps);
        mm(iv, &l->ix.value, ik, S);
        mm(ig, &l->ix.gate, ik, S);
        for (int s = 0; s < S; s++) {
            float *d = l->vg + (int64_t)(p0 + s) * 2 * ih;
            memcpy(d, iv + (int64_t)s * ih, sizeof(float) * (size_t)ih);
            memcpy(d + ih, ig + (int64_t)s * ih, sizeof(float) * (size_t)ih);
        }
        /* the groups this forward completes, pooled */
        const int g0 = p0 / kp, g1 = (p0 + S) / kp;
        #pragma omp parallel for schedule(static)
        for (int g = g0; g < g1; g++) {
            float *pk = falloc(ih), lg[64];
            for (int d = 0; d < ih; d++) {
                float mx = -INFINITY, z = 0;
                for (int k = 0; k < kp; k++) {
                    lg[k] = l->vg[((int64_t)g * kp + k) * 2 * ih + ih + d] + l->ix.ape[(int64_t)k * ih + d];
                    mx = lg[k] > mx ? lg[k] : mx;
                }
                for (int k = 0; k < kp; k++) z += expf(lg[k] - mx);
                float a = 0;
                for (int k = 0; k < kp; k++) a += expf(lg[k] - mx) / z * l->vg[((int64_t)g * kp + k) * 2 * ih + d];
                pk[d] = a;
            }
            float *o = l->pools + (int64_t)g * ih;
            rmsnorm(o, pk, l->ix.comp_norm, ih, c->eps);
            rope(o, ih, l->inv_freq, nr, g * kp);
            free(pk);
        }
        /* the query side, only when some position has more than idx_top groups behind it */
        float *iq = NULL, *iw = NULL;
        if ((p0 + S - 1) / kp > c->idx_top) {
            iq = falloc((int64_t)S * c->idx_nh * ih); iw = falloc((int64_t)S * c->idx_nh);
            mm(iq, &l->ix.q_b, qa, S);
            mm(iw, &l->ix.proj, h, S);
        }
        #pragma omp parallel for schedule(dynamic, 1)
        for (int s = 0; s < S; s++) {
            const int pos = p0 + s, np = pos / kp;
            Ranges *r = &rg[s];
            if (np > c->idx_top) {
                float *qs = iq + (int64_t)s * c->idx_nh * ih;
                for (int hh = 0; hh < c->idx_nh; hh++) rope(qs + (int64_t)hh * ih, ih, l->inv_freq, nr, pos);
                int sel[1024];
                const int ns = idx_select(c, l, qs, iw + (int64_t)s * c->idx_nh, np, sel);
                r->n = 0;
                for (int i = 0; i < ns; i++) {
                    if (r->n && r->r[2 * r->n - 1] == sel[i] * kp) r->r[2 * r->n - 1] += kp;
                    else { r->r[2 * r->n] = sel[i] * kp; r->r[2 * r->n + 1] = sel[i] * kp + kp; r->n++; }
                }
                if (r->n && r->r[2 * r->n - 1] == np * kp) r->r[2 * r->n - 1] = pos + 1;
                else { r->r[2 * r->n] = np * kp; r->r[2 * r->n + 1] = pos + 1; r->n++; }
            } else {
                r->n = 1; r->r[0] = 0; r->r[1] = pos + 1;
            }
        }
        if (g_dump) for (int s = 0; s < S; s++) {
            const int pos = p0 + s;
            if (pos / kp <= c->idx_top) continue;
            float g[1024]; int ng = 0;
            for (int i = 0; i < rg[s].n; i++)
                for (int a = rg[s].r[2 * i]; a < rg[s].r[2 * i + 1] && a < pos / kp * kp; a += kp) g[ng++] = (float)(a / kp);
            dump("indexer_sel", il, g, ng);
        }
        free(ik); free(iv); free(ig); free(iq); free(iw);
    } else {
        for (int s = 0; s < S; s++) {
            const int pos = p0 + s, w0 = l->swa ? (pos + 1 - c->n_swa > 0 ? pos + 1 - c->n_swa : 0) : 0;
            rg[s].n = 1; rg[s].r[0] = w0; rg[s].r[1] = pos + 1;
        }
    }
    /* queries against the compressed rows: k_b absorbed, the rotated part appended */
    float *qn = falloc((int64_t)S * nh * kr), *qcat = falloc((int64_t)S * nh * kw);
    gm(qn, &l->k_b, nh, q, nh * kl, kl, S);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < S * nh; i++) {
        memcpy(qcat + (int64_t)i * kw, qn + (int64_t)i * kr, sizeof(float) * (size_t)kr);
        memcpy(qcat + (int64_t)i * kw + kr, q + (int64_t)i * kl + nope, sizeof(float) * (size_t)nr);
    }
    /* the keys of a position split in parts when there are fewer positions than threads */
    const int nt = omp_get_max_threads();
    int split = S >= nt ? 1 : (nt + S - 1) / S;
    float *att = falloc((int64_t)S * nh * kr);
    const float scale = 1.0f / sqrtf((float)kl);
    float *pm = falloc((int64_t)S * split * nh), *pl = falloc((int64_t)S * split * nh);
    float *po = falloc((int64_t)S * split * nh * kr);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int t = 0; t < S * split; t++) {
        const int s = t / split, part = t % split, nk = ranges_len(&rg[s]);
        const int k0 = (int)((int64_t)nk * part / split), k1 = (int)((int64_t)nk * (part + 1) / split);
        attend_part(l->keys, kw, kr, &rg[s], k0, k1, qcat + (int64_t)s * nh * kw, nh, scale,
                    pm + (int64_t)t * nh, pl + (int64_t)t * nh, po + (int64_t)t * nh * kr);
    }
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < S * nh; i++) {
        const int s = i / nh, hh = i % nh;
        float mx = l->sinks[hh];
        for (int part = 0; part < split; part++) {
            const float v = pm[((int64_t)s * split + part) * nh + hh];
            mx = v > mx ? v : mx;
        }
        float z = expf(l->sinks[hh] - mx);
        float *o = att + (int64_t)i * kr;
        memset(o, 0, sizeof(float) * (size_t)kr);
        for (int part = 0; part < split; part++) {
            const int64_t t = (int64_t)s * split + part;
            if (pl[t * nh + hh] == 0) continue;
            const float f = expf(pm[t * nh + hh] - mx);
            z += f * pl[t * nh + hh];
            const float *src = po + (t * nh + hh) * kr;
            for (int d = 0; d < kr; d++) o[d] += f * src[d];
        }
        for (int d = 0; d < kr; d++) o[d] /= z;
    }
    free(pm); free(pl); free(po); free(rg);
    float *a = falloc((int64_t)S * nh * vl);
    gm(a, &l->v_b, nh, att, nh * kr, kr, S);
    if (g_dump) for (int s = 0; s < S; s++) dump("attn_kqv", il, a + (int64_t)s * nh * vl, (int64_t)nh * vl);
    for (int64_t i = 0; i < (int64_t)S * nh * vl; i++) a[i] *= sigmoidf(gt[i]);
    mm(out, &l->out, a, S);
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < S; s++) rmsnorm(out + (int64_t)s * n, out + (int64_t)s * n, l->post_attn_norm, n, c->eps);
    if (g_dump) for (int s = 0; s < S; s++) dump("attn_out", il, out + (int64_t)s * n, n);
    free(qa); free(q); free(kv); free(gt); free(qn); free(qcat); free(att); free(a);
}

/* ---------------- experts ---------------- */

/* Slots for the n experts eids (n <= ecap) of layer il: hits stamped, misses read into the
 * least recently used slots this call does not hold. */
static void experts_fetch(Model *m, int il, const int *eids, int n, uint8_t **buf) {
    Layer *l = &m->L[il];
    const uint64_t now = ++m->clock;
    int *miss = (int *)malloc(sizeof(int) * (size_t)(n + 1)), nmiss = 0;
    if (!miss) die("out of memory");
    for (int i = 0; i < n; i++) {
        const int s = l->where[eids[i]];
        if (s >= 0) { l->slot[s].stamp = now; buf[i] = l->slot[s].buf; m->ex_hits++; }
        else miss[nmiss++] = i;
    }
    for (int k = 0; k < nmiss; k++) {
        /* a free slot first; RAM short: a slot whose expert the Vulkan tier holds
         * (vkt_ram_first), else the least recently used */
        int best = -1, rank = 0;
        for (int s = 0; s < m->ecap; s++) {
            if (l->slot[s].stamp == now) continue;
            const int r = l->slot[s].eid < 0 ? 2 : vkt_ram_first(il, l->slot[s].eid);
            if (best < 0 || r > rank || (r == rank && l->slot[s].stamp < l->slot[best].stamp)) { best = s; rank = r; }
        }
        if (rank == 1) vkt_ram_gave();
        if (best < 0) die("expert cache: no free slot (cap %d)", m->ecap);
        Slot *sl = &l->slot[best];
        if (sl->eid >= 0) l->where[sl->eid] = -1;
        if (!sl->buf) {
            sl->buf = (uint8_t *)aligned_alloc(64, (size_t)l->ex_total);
            if (!sl->buf) die("out of memory for expert slot %d of layer %d", best, il);
        }
        sl->eid = eids[miss[k]]; sl->stamp = now;
        l->where[sl->eid] = best;
        buf[miss[k]] = sl->buf;
    }
    if (nmiss) {
        double t0 = now_s();
        int bad = 0;
        #pragma omp parallel for schedule(dynamic, 1) reduction(|:bad)
        for (int t = 0; t < 3 * nmiss; t++) {
            const int k = t / 3, part = t % 3, i = miss[k];
            bad |= gguf_read(&m->g, l->ex[part], buf[i] + l->ex_off[part], (int64_t)eids[i] * l->ex_bytes[part], l->ex_bytes[part]) != 0;
        }
        if (bad) die("expert read failed (layer %d)", il);
        m->t_read += now_s() - t0;
        m->ex_miss += (uint64_t)nmiss;
        m->ex_bytes += (uint64_t)nmiss * (uint64_t)(l->ex_bytes[0] + l->ex_bytes[1] + l->ex_bytes[2]);
    }
    free(miss);
}

static inline float swiglu(float g, float u, float limit) {
    if (limit > 1e-6f) {
        g = g < limit ? g : limit;
        u = u < -limit ? -limit : u > limit ? limit : u;
    }
    return g / (1.0f + expf(-g)) * u;
}

/* Expert e (slot bytes b) on its rows X[n][nl] -> D[n][nl]. */
static void expert_rows(const Layer *l, const uint8_t *b, const float *X, int n, float clamp, float *G, float *U, float *D) {
    Mat g = { (uint8_t *)b + l->ex_off[0], l->ex_t[0], l->ex_rows[0], l->ex_cols[0], gq_row_bytes(l->ex_t[0], l->ex_cols[0]) };
    Mat u = { (uint8_t *)b + l->ex_off[1], l->ex_t[1], l->ex_rows[1], l->ex_cols[1], gq_row_bytes(l->ex_t[1], l->ex_cols[1]) };
    Mat d = { (uint8_t *)b + l->ex_off[2], l->ex_t[2], l->ex_rows[2], l->ex_cols[2], gq_row_bytes(l->ex_t[2], l->ex_cols[2]) };
    mm(G, &g, X, n);
    mm(U, &u, X, n);
    for (int64_t i = 0; i < (int64_t)n * g.rows; i++) G[i] = swiglu(G[i], U[i], clamp);
    mm(D, &d, G, n);
}

/* Experts of a batch with a few rows each (a decode step), all in one parallel region:
 * every expert's gate and up rows, each expert's SwiGLU and activation rows, then every
 * expert's down rows. A region each cost a team switch and left the middle serial: a
 * decode step has about ten experts a layer, under a millisecond of work. */
static void experts_fused(const Layer *l, uint8_t **buf, int ne, const float *const *X, const int *nr, float clamp, float **D) {
    const int nf = l->ex_rows[0], nl = l->ex_cols[0];
    static gq_act *a1, *a2; static int na;
    if (na < ne) {
        a1 = (gq_act *)realloc(a1, sizeof(gq_act) * (size_t)ne); a2 = (gq_act *)realloc(a2, sizeof(gq_act) * (size_t)ne);
        if (!a1 || !a2) die("out of memory");
        memset(a1 + na, 0, sizeof(gq_act) * (size_t)(ne - na)); memset(a2 + na, 0, sizeof(gq_act) * (size_t)(ne - na));
        na = ne;
    }
    int maxr = 0;
    for (int e = 0; e < ne; e++) maxr = nr[e] > maxr ? nr[e] : maxr;
    float *GU = falloc((int64_t)ne * 2 * maxr * nf);
    int bad = 0;
    for (int e = 0; e < ne; e++) bad |= gq_act_set(&a1[e], X[e], nr[e], nl) != 0;
    if (bad) die("out of memory (activations)");
    const int64_t rb0 = gq_row_bytes(l->ex_t[0], nl), rb1 = gq_row_bytes(l->ex_t[1], nl);
    const int nd = l->ex_rows[2];
    const int64_t rb2 = gq_row_bytes(l->ex_t[2], nf);
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (int i = 0; i < ne * 2 * nf; i++) {
            const int e = i / (2 * nf), k = i % (2 * nf), up = k >= nf, r = up ? k - nf : k;
            float *y = GU + ((int64_t)e * 2 * maxr) * nf + (up ? (int64_t)maxr * nf : 0) + r;
            const uint8_t *w = buf[e] + (up ? l->ex_off[1] + r * rb1 : l->ex_off[0] + r * rb0);
            gq_row_all(y, nf, &a1[e], w, l->ex_t[up], nl);
        }
        #pragma omp for schedule(static) reduction(|:bad)
        for (int e = 0; e < ne; e++) {
            float *G = GU + (int64_t)e * 2 * maxr * nf, *U = G + (int64_t)maxr * nf;
            for (int64_t i = 0; i < (int64_t)nr[e] * nf; i++) G[i] = swiglu(G[i], U[i], clamp);
            bad |= gq_act_set(&a2[e], G, nr[e], nf) != 0;
        }
        if (!bad) {
            #pragma omp for schedule(static)
            for (int i = 0; i < ne * nd; i++) {
                const int e = i / nd, r = i % nd;
                gq_row_all(D[e] + r, nd, &a2[e], buf[e] + l->ex_off[2] + r * rb2, l->ex_t[2], nf);
            }
        }
    }
    if (bad) die("out of memory (activations)");
    free(GU);
}

static int route_cmp_probs(const float *score, int a, int b) {
    return score[a] > score[b] || (score[a] == score[b] && a < b);
}

/* The routed pairs of S rows (sel[S][K]) the CPU computes (want[i] set; every pair when NULL)
 * into contrib[S][K][n_lat]: expert-major, each distinct expert once on every row that picked
 * it, in batches of the slot cache's size. Each expert computed goes to the Vulkan tier too,
 * which may promote it (vkt_note). */
static void experts_cpu(Model *m, int il, const float *rin, int S, const int *sel, const uint8_t *want, float *contrib) {
    const Cfg *c = &m->c;
    Layer *l = &m->L[il];
    const int E = c->n_expert, K = c->n_used, nl = c->n_lat, nf = c->n_ff_exp;
    int *cnt = (int *)calloc((size_t)E, sizeof(int)), *first = (int *)malloc(sizeof(int) * (size_t)(E + 1));
    int *ord = (int *)malloc(sizeof(int) * (size_t)S * K), *uniq = (int *)malloc(sizeof(int) * (size_t)E);
    uint8_t **buf = (uint8_t **)malloc(sizeof(uint8_t *) * (size_t)m->ecap);
    if (!cnt || !first || !ord || !uniq || !buf) die("out of memory");
    for (int i = 0; i < S * K; i++) if (!want || want[i]) cnt[sel[i]]++;
    int nu = 0;
    first[0] = 0;
    for (int e = 0; e < E; e++) { first[e + 1] = first[e] + cnt[e]; if (cnt[e]) uniq[nu++] = e; }
    for (int e = 0; e < E; e++) cnt[e] = 0;
    for (int i = 0; i < S * K; i++)
        if (!want || want[i]) ord[first[sel[i]] + cnt[sel[i]]++] = i;   /* (row, rank) by expert */
    const float clamp = c->clamp[il];
    for (int b0 = 0; b0 < nu; b0 += m->ecap) {
        const int nb = nu - b0 < m->ecap ? nu - b0 : m->ecap;
        experts_fetch(m, il, uniq + b0, nb, buf);
        int maxr = 0, total = 0;
        for (int i = 0; i < nb; i++) { const int e = uniq[b0 + i], r = first[e + 1] - first[e]; maxr = r > maxr ? r : maxr; total += r; }
        float *X = falloc((int64_t)total * nl), *D = falloc((int64_t)total * nl);
        float **xp = (float **)malloc(sizeof(float *) * (size_t)nb), **dp = (float **)malloc(sizeof(float *) * (size_t)nb);
        int *nr = (int *)malloc(sizeof(int) * (size_t)nb);
        if (!xp || !dp || !nr) die("out of memory");
        int at = 0;
        for (int i = 0; i < nb; i++) {
            const int e = uniq[b0 + i];
            nr[i] = first[e + 1] - first[e];
            xp[i] = X + (int64_t)at * nl; dp[i] = D + (int64_t)at * nl;
            for (int r = 0; r < nr[i]; r++) memcpy(xp[i] + (int64_t)r * nl, rin + (int64_t)(ord[first[e] + r] / K) * nl, sizeof(float) * (size_t)nl);
            at += nr[i];
        }
        int fused = maxr <= GQ_FUSED_ROWS;
        for (int k = 0; k < 3; k++) fused &= gq_int_ok(l->ex_t[k], l->ex_cols[k]);
        if (fused) {
            experts_fused(l, buf, nb, (const float *const *)xp, nr, clamp, dp);
        } else {
            float *G = falloc((int64_t)maxr * nf), *U = falloc((int64_t)maxr * nf);
            for (int i = 0; i < nb; i++) expert_rows(l, buf[i], xp[i], nr[i], clamp, G, U, dp[i]);
            free(G); free(U);
        }
        for (int i = 0; i < nb; i++) {
            const int e = uniq[b0 + i];
            for (int r = 0; r < nr[i]; r++)
                memcpy(contrib + (int64_t)ord[first[e] + r] * nl, dp[i] + (int64_t)r * nl, sizeof(float) * (size_t)nl);
            if (vkt_ready()) {   /* now, while the slot holds it: the next batch may reuse the slot */
                const VktExpertSrc src = { buf[i] + l->ex_off[0], buf[i] + l->ex_off[1], buf[i] + l->ex_off[2], NULL, NULL, NULL };
                vkt_note(il, e, &src);
            }
        }
        free(X); free(D); free(xp); free(dp); free(nr);
    }
    free(cnt); free(first); free(ord); free(uniq); free(buf);
}

/* mix[s] = the sum over k in rank order of wt[s][k] * rows[s * K + k] (n_lat floats each) */
static void mix_rows(const float *const *rows, const float *wt, int S, int K, int nl, float *mix) {
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < S; s++) {
        float *o = mix + (int64_t)s * nl;
        memset(o, 0, sizeof(float) * (size_t)nl);
        for (int k = 0; k < K; k++) {
            const float w = wt[(int64_t)s * K + k], *d = rows[(int64_t)s * K + k];
            for (int j = 0; j < nl; j++) o[j] += w * d[j];
        }
    }
}

static void hyc_start(Model *m);   /* hy4f_chain.h: the dense chain, before the tier sizes itself */
#include "hy4f_vk.h"

/* The routing and the routed experts of layer il from the router's logits[S][E] and the
 * latent rows rin[S][n_lat]: mix[S][n_lat], each row's experts summed in its rank order. */
static void moe_mix(Model *m, int il, const float *logits, const float *rin, int S, float *mix) {
    const Cfg *c = &m->c;
    Layer *l = &m->L[il];
    const int E = c->n_expert, K = c->n_used, nl = c->n_lat;
    if (g_dump) for (int s = 0; s < S; s++) dump("ffn_moe_logits", il, logits + (int64_t)s * E, E);
    int *sel = (int *)malloc(sizeof(int) * (size_t)S * K);
    float *wt = falloc((int64_t)S * K);
    if (!sel) die("out of memory");
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < S; s++) {
        float *pr = falloc(E), *sc = falloc(E);
        for (int e = 0; e < E; e++) { pr[e] = sigmoidf(logits[(int64_t)s * E + e]); sc[e] = pr[e] + l->exp_bias[e]; }
        /* the top K by score, ties to the lower index, in rank order: one pass, each
         * expert inserted into the sorted list when it beats its last */
        int *si = sel + (int64_t)s * K, cnt = 0;
        for (int e = 0; e < E; e++) {
            if (cnt == K && !route_cmp_probs(sc, e, si[K - 1])) continue;
            int at = cnt < K ? cnt++ : K - 1;
            while (at > 0 && route_cmp_probs(sc, e, si[at - 1])) { si[at] = si[at - 1]; at--; }
            si[at] = e;
        }
        float sum = 1.0f;
        if (c->exp_norm) {
            sum = 0;
            for (int k = 0; k < K; k++) sum += pr[si[k]];
            if (sum < 6.103515625e-5f) sum = 6.103515625e-5f;   /* llama.cpp clamps to the smallest F16 */
        }
        for (int k = 0; k < K; k++) wt[(int64_t)s * K + k] = pr[si[k]] / sum * c->exp_scale;
        free(pr); free(sc);
    }
    /* the draft layer's experts stay on the CPU and out of the history (the tier's layers) */
    if (il < c->n_layer) for (int s = 0; s < S; s++) rt_count(il, sel + (int64_t)s * K, K);   /* the history, when kept */
    if (vkt_ready() && il < c->n_layer) hy_vk_moe(m, il, rin, S, sel, wt, mix);
    else {
        float *contrib = falloc((int64_t)S * K * nl);
        const float **rows = (const float **)malloc(sizeof(float *) * (size_t)S * K);
        if (!rows) die("out of memory");
        experts_cpu(m, il, rin, S, sel, NULL, contrib);
        for (int64_t i = 0; i < (int64_t)S * K; i++) rows[i] = contrib + i * nl;
        mix_rows((const float *const *)rows, wt, S, K, nl, mix);
        free(contrib); free(rows);
    }
    if (g_dump) for (int s = 0; s < S; s++) dump("ffn_moe_out", il, mix + (int64_t)s * nl, nl);
    free(sel); free(wt);
}

/* The latent MoE of layer il on the normed inputs h[S][n]: out[S][n]. */
static void moe(Model *m, int il, const float *h, int S, float *out) {
    const Cfg *c = &m->c;
    Layer *l = &m->L[il];
    const int n = c->n_embd, E = c->n_expert, nl = c->n_lat;
    float *logits = falloc((int64_t)S * E), *rin = falloc((int64_t)S * nl), *mix = falloc((int64_t)S * nl);
    mm(logits, &l->gate_inp, h, S);
    mm(rin, &l->routed_down, h, S);
    moe_mix(m, il, logits, rin, S, mix);
    mm(out, &l->routed_up, mix, S);
    const int sf = l->sh_gate.rows;
    float *sg = falloc((int64_t)S * sf), *su = falloc((int64_t)S * sf), *sh = falloc((int64_t)S * n);
    mm(sg, &l->sh_gate, h, S);
    mm(su, &l->sh_up, h, S);
    for (int64_t i = 0; i < (int64_t)S * sf; i++) sg[i] = swiglu(sg[i], su[i], 0.0f);
    mm(sh, &l->sh_down, sg, S);
    for (int64_t i = 0; i < (int64_t)S * n; i++) out[i] += sh[i];
    free(logits); free(rin); free(mix); free(sg); free(su); free(sh);
}

static void dense_ffn(Model *m, int il, const float *h, int S, float *out) {
    Layer *l = &m->L[il];
    const int ff = l->ffn_gate.rows;
    float *g = falloc((int64_t)S * ff), *u = falloc((int64_t)S * ff);
    mm(g, &l->ffn_gate, h, S);
    mm(u, &l->ffn_up, h, S);
    for (int64_t i = 0; i < (int64_t)S * ff; i++) g[i] = swiglu(g[i], u[i], 0.0f);
    mm(out, &l->ffn_down, g, S);
    free(g); free(u);
}

#include "hy4f_chain.h"

/* ---------------- forward ---------------- */

/* S tokens at the end of the held sequence: logits[nlog][n_vocab] of the last nlog rows (NULL:
 * none; nlog <= HYC_HEAD_ROWS), hout[S][n_embd] every row's final normed state (NULL: none). */
static void forward(Model *m, const int *ids, int S, float *logits, int nlog, float *hout) {
    const Cfg *c = &m->c;
    const int n = c->n_embd, p0 = m->n_past;
    if (p0 + S > m->max_ctx) die("context full: %d + %d positions past %d", p0, S, m->max_ctx);
    for (int s = 0; s < S; s++) {
        if (ids[s] < 0 || ids[s] >= c->n_vocab) die("token id %d outside the vocabulary", ids[s]);
        m->toks[p0 + s] = ids[s];
    }
    state_grow(m, p0 + S);
    float *x = falloc((int64_t)S * HY_HC * n), *h = falloc((int64_t)S * n), *y = falloc((int64_t)S * n);
    float *post = falloc((int64_t)S * HY_HC);
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < S; s++) {
        float *xs = x + (int64_t)s * HY_HC * n;
        gq_dequant_row(m->tok_embd.t, m->tok_embd.w + (int64_t)ids[s] * m->tok_embd.rb, xs, n);
        for (int i = 1; i < HY_HC; i++) memcpy(xs + (int64_t)i * n, xs, sizeof(float) * (size_t)n);
    }
    float *erows = NULL;
    unsigned char *elive = NULL;
    if (c->eng_n) {
        double t0 = now_s();
        erows = falloc((int64_t)c->eng_n * S * c->eng_cols * c->eng_hd);
        elive = (unsigned char *)malloc((size_t)c->eng_n * S);
        if (!elive) die("out of memory");
        eng_fetch(m, p0, S, erows, elive);
        m->t_eng += now_s() - t0;
    }
    /* the layers the chain runs (hy4f_chain.h), from the first; the CPU the rest */
    int head = 0;
    const int il0 = hyc_forward(m, x, S, p0, erows, elive, logits, nlog, hout, &head);
    if (il0 == 0) hyc_lower(m, p0);   /* the CPU writes these positions' state */
    for (int il = il0; il < c->n_layer; il++) {
        Layer *l = &m->L[il];
        if (m->abl.v) for (int s = 0; s < S; s++) ablate_apply(m, il, x + (int64_t)s * HY_HC * n);
        if (c->eng_of[il] >= 0) {
            double t0 = now_s();
            const int e = c->eng_of[il];
            engram_run(m, il, erows + (int64_t)e * S * c->eng_cols * c->eng_hd, elive + (int64_t)e * S, x, S);
            if (g_dump) for (int s = 0; s < S; s++) dump("engram_out", il, x + (int64_t)s * HY_HC * n, (int64_t)HY_HC * n);
            m->t_eng += now_s() - t0;
        }
        double t0 = now_s();
        hc_in(m, &l->hc_attn, l->attn_norm, x, S, h, post, il);
        m->t_hc += now_s() - t0;
        if (g_dump) for (int s = 0; s < S; s++) dump("attn_norm", il, h + (int64_t)s * n, n);
        t0 = now_s();
        attention(m, il, h, S, p0, y);
        m->t_attn += now_s() - t0;
        hc_out(x, y, post, S, n);
        if (g_dump) for (int s = 0; s < S; s++) dump("hc_attn_out", il, x + (int64_t)s * HY_HC * n, (int64_t)HY_HC * n);
        t0 = now_s();
        hc_in(m, &l->hc_ffn, l->ffn_norm, x, S, h, post, il);
        m->t_hc += now_s() - t0;
        if (g_dump) for (int s = 0; s < S; s++) dump("ffn_norm", il, h + (int64_t)s * n, n);
        t0 = now_s();
        if (l->moe) moe(m, il, h, S, y);
        else dense_ffn(m, il, h, S, y);
        #pragma omp parallel for schedule(static)
        for (int s = 0; s < S; s++) rmsnorm(y + (int64_t)s * n, y + (int64_t)s * n, l->post_ffw_norm, n, c->eps);
        m->t_moe += now_s() - t0;
        if (g_dump) for (int s = 0; s < S; s++) dump("ffn_out", il, y + (int64_t)s * n, n);
        hc_out(x, y, post, S, n);
        if (g_dump) for (int s = 0; s < S; s++) dump("l_out", il, x + (int64_t)s * HY_HC * n, (int64_t)HY_HC * n);
    }
    m->n_past = p0 + S;
    m->forwards++;
    double t0 = now_s();
    if (!head && (logits || hout || g_dump)) {
        /* the head: only the rows asked for (every row while dumping or keeping them) */
        const int r0 = g_dump || hout ? 0 : S - nlog, nr = S - r0;
        float *xh = x + (int64_t)r0 * HY_HC * n;
        if (m->abl.v) for (int s = 0; s < nr; s++) ablate_apply(m, c->n_layer, xh + (int64_t)s * HY_HC * n);
        hc_in(m, &m->out_hc, m->out_norm, xh, nr, h, NULL, -1);
        if (g_dump) for (int s = 0; s < nr; s++) dump("result_norm", -1, h + (int64_t)s * n, n);
        if (hout) memcpy(hout, h, sizeof(float) * (size_t)S * n);
        if (logits) {
            float *lg = g_dump ? falloc((int64_t)nr * c->n_vocab) : logits;
            mm(lg, &m->out_w, g_dump ? h : h + (int64_t)(nr - nlog) * n, g_dump ? nr : nlog);
            if (g_dump) {
                memcpy(logits, lg + (int64_t)(nr - nlog) * c->n_vocab, sizeof(float) * (size_t)nlog * c->n_vocab);
                free(lg);
            }
        }
    }
    m->t_head += now_s() - t0;
    free(x); free(h); free(y); free(post); free(erows); free(elive);
}

/* ---------------- the draft layer (MTP) ---------------- */

/* The draft layer over T pairs at its positions p..p+T-1: tok[t] the token at trunk position
 * p + t + 1, hrow[t] the trunk's final normed row at p + t (llama.cpp's hy-v4-flash graph_mtp:
 * eh_proj of enorm(embedding) | hnorm(row), then a sparse layer with a plain residual). logits
 * (NULL: none): the trunk's head after shared_head_norm on the last pair, the draft of trunk
 * position p + T + 1. */
static void mtp_forward(Model *m, int p, const int *tok, const float *hrow, int T, float *logits) {
    const Cfg *c = &m->c;
    const int n = c->n_embd, il = c->n_layer;
    const Layer *l = &m->L[il];
    const double t0 = now_s();
    state_grow(m, p + T);
    float *cat = falloc((int64_t)T * 2 * n), *x = falloc((int64_t)T * n), *h = falloc((int64_t)T * n), *y = falloc((int64_t)T * n);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        float *e = cat + (int64_t)t * 2 * n;
        gq_dequant_row(m->tok_embd.t, m->tok_embd.w + (int64_t)tok[t] * m->tok_embd.rb, e, n);
        rmsnorm(e, e, m->enorm, n, c->eps);
        rmsnorm(e + n, hrow + (int64_t)t * n, m->hnorm, n, c->eps);
    }
    mm(x, &m->eh_proj, cat, T);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) rmsnorm(h + (int64_t)t * n, x + (int64_t)t * n, l->attn_norm, n, c->eps);
    attention(m, il, h, T, p, y);
    for (int64_t i = 0; i < (int64_t)T * n; i++) x[i] += y[i];
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) rmsnorm(h + (int64_t)t * n, x + (int64_t)t * n, l->ffn_norm, n, c->eps);
    moe(m, il, h, T, y);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        float *xs = x + (int64_t)t * n, *ys = y + (int64_t)t * n;
        rmsnorm(ys, ys, l->post_ffw_norm, n, c->eps);
        for (int i = 0; i < n; i++) xs[i] += ys[i];
    }
    if (logits) {
        rmsnorm(h, x + (int64_t)(T - 1) * n, m->sh_norm, n, c->eps);
        if (!hyc_head_row(m, h, logits)) mm(logits, &m->out_w, h, 1);
    }
    free(cat); free(x); free(h); free(y);
    m->t_mtp += now_s() - t0;
}

/* The draft of the token after nt, the token at position n_past (the trunk's last row is
 * m->hlast): the draft layer at position n_past - 1, after the pair a verify left for it
 * (its accepted draft's, at n_past - 2) when there is one. */
static int mtp_draft(Model *m, int nt) {
    const int n = m->c.n_embd, two = m->tpend >= 0;
    float *lg = falloc(m->c.n_vocab), *rows = falloc(2 * n);
    const int tok[2] = { two ? m->tpend : nt, nt };
    memcpy(rows, two ? m->hpend : m->hlast, sizeof(float) * (size_t)n);
    memcpy(rows + n, m->hlast, sizeof(float) * (size_t)n);
    mtp_forward(m, m->n_past - 1 - two, tok, rows, 1 + two, lg);
    const int d = argmax_v(lg, m->c.n_vocab);
    double z = 0;
    for (int i = 0; i < m->c.n_vocab; i++) z += exp((double)lg[i] - lg[d]);
    m->dconf = 1.0 / z;
    free(lg); free(rows);
    m->tpend = -1;
    m->mtp_drafts++;
    return d;
}

/* A prompt: forwards of HY4F_CHUNK positions, at most the chain's block when it runs the
 * layers (its block by default); logits after the last. HY4F_CHUNK_LOGITS=path: every
 * forward's last-row logits appended there (a prompt's predictions in the prompt's own
 * arithmetic, for comparing two builds position by position). With the draft layer, each
 * forward's rows and the tokens after them go through it too (its pairs but the last row's,
 * whose token the decode picks), in parts of HY_MTP_ROWS. */
#define HY_MTP_ROWS 1024
static void prefill(Model *m, const int *ids, int n, float *logits) {
    int chunk = env_int("HY4F_CHUNK", hyc_block(m, 512));
    if (hyc_block(m, chunk) < chunk) chunk = hyc_block(m, chunk);
    if (chunk < 1) chunk = 1;
    const char *cl = getenv("HY4F_CHUNK_LOGITS");
    FILE *cf = cl && *cl ? fopen(cl, "ab") : NULL;
    if (cl && *cl && !cf) die("HY4F_CHUNK_LOGITS %s: %s", cl, strerror(errno));
    const int ne = m->c.n_embd;
    float *hb = m->mtp ? falloc((int64_t)chunk * ne) : NULL;
    for (int at = 0; at < n; at += chunk) {
        const int k = n - at < chunk ? n - at : chunk, p = m->n_past;
        forward(m, ids + at, k, at + k == n || cf ? logits : NULL, 1, hb);
        if (cf && fwrite(logits, sizeof(float), (size_t)m->c.n_vocab, cf) != (size_t)m->c.n_vocab) die("HY4F_CHUNK_LOGITS: write failed");
        if (hb) {
            const int pairs = at + k < n ? k : k - 1;
            for (int t = 0; t < pairs; t += HY_MTP_ROWS)
                mtp_forward(m, p + t, ids + at + t + 1, hb + (int64_t)t * ne, pairs - t < HY_MTP_ROWS ? pairs - t : HY_MTP_ROWS, NULL);
            memcpy(m->hlast, hb + (int64_t)(k - 1) * ne, sizeof(float) * (size_t)ne);
        }
    }
    if (cf) fclose(cf);
    free(hb);
}

/* Keep the first len positions of the held sequence (every per-position array is indexed by
 * position, so nothing past len is read again). */
static void truncate_to(Model *m, int len) {
    if (len < m->n_past) m->n_past = len;
    m->tpend = -1;
    hyc_lower(m, len);
}

/* After nt (the token at position n_past, picked): the logits of the token after it. With
 * the draft layer and two (room for two more tokens, greedy): nt and the draft layer's guess
 * of the next token in one forward (HY4F_MTP=1); the guess is returned when the trunk's own
 * pick agrees (both are in the sequence then, the logits of the token after the guess), else
 * the guess's row is dropped and -1. A guess below HY4F_MTP_MIN (its probability, 0.6) gets
 * no verify: at 10.6k a verify's second row cost 43 ms against 77 a token, and guesses under
 * 0.6 held 30% of them. HY4F_MTP=2 only counts the guesses (mtp_count). */
static int decode_next(Model *m, int nt, float *logits, int two) {
    const int V = m->c.n_vocab, n = m->c.n_embd;
    if (!m->mtp) { forward(m, &nt, 1, logits, 1, NULL); return -1; }
    const int d = mtp_draft(m, nt);
    if (!two || !m->spec || m->dconf < m->mtp_min) {
        m->draft = d;
        forward(m, &nt, 1, logits, 1, m->hlast);
        return -1;
    }
    const int p = m->n_past, ids[2] = { nt, d };
    float *lg = falloc(2 * (int64_t)V), *hh = falloc(2 * (int64_t)n);
    forward(m, ids, 2, lg, 2, hh);
    const int ok = argmax_v(lg, V) == d;
    if (ok) {   /* the guess's pair goes to the draft layer with the next draft */
        memcpy(m->hpend, hh, sizeof(float) * (size_t)n);
        m->tpend = d;
        m->mtp_hits++;
    } else truncate_to(m, p + 1);
    memcpy(logits, lg + (int64_t)ok * V, sizeof(float) * (size_t)V);
    memcpy(m->hlast, hh + (int64_t)ok * n, sizeof(float) * (size_t)n);
    free(lg); free(hh);
    return ok ? d : -1;
}

static void mtp_count(Model *m, int nt) {
    if (m->draft >= 0) m->mtp_hits += nt == m->draft;
    m->draft = -1;
}

static void stats_line(Model *m, const char *what, double wall, int tokens) {
    if (!getenv("HY4F_STATS")) return;
    fprintf(stderr, "[hy4f] %s: %d tokens in %.2fs (%.2f tok/s); attention %.2fs, hc %.2fs, ffn %.2fs (expert reads %.2fs, "
            "%llu hits / %llu misses, %.1f MB), engram %.2fs (%llu hits / %llu misses), head %.2fs\n",
            what, tokens, wall, wall > 0 ? tokens / wall : 0.0, m->t_attn, m->t_hc, m->t_moe, m->t_read,
            (unsigned long long)m->ex_hits, (unsigned long long)m->ex_miss, (double)m->ex_bytes / 1e6, m->t_eng,
            (unsigned long long)m->eng_hits, (unsigned long long)m->eng_miss, m->t_head);
    if (m->mtp)
        fprintf(stderr, "[hy4f] %s: the draft layer %.2fs, %llu of %llu drafts the next token (%.1f%%)\n", what, m->t_mtp,
                (unsigned long long)m->mtp_hits, (unsigned long long)m->mtp_drafts,
                m->mtp_drafts ? 100.0 * (double)m->mtp_hits / (double)m->mtp_drafts : 0.0);
    m->t_mtp = 0; m->mtp_hits = m->mtp_drafts = 0;
    m->t_attn = m->t_hc = m->t_moe = m->t_read = m->t_eng = m->t_head = 0;
    m->ex_hits = m->ex_miss = m->ex_bytes = m->eng_hits = m->eng_miss = 0;
}

/* ---------------- state file ---------------- */

#define HY4F_STATE_MAGIC "COLIHY4S"
#define HY4F_STATE_VERSION 1u

static uint64_t fnv(uint64_t h, const void *data, size_t n) {
    const unsigned char *b = (const unsigned char *)data;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

/* A state belongs to one binary, one model file and one geometry. */
static uint64_t state_fingerprint(const Model *m, const char *gguf_path) {
    static const char build[] = __DATE__ " " __TIME__;
    uint64_t h = fnv(1469598103934665603ULL, build, sizeof build);
    h = fnv(h, gguf_path, strlen(gguf_path));
    const Cfg *c = &m->c;
    int geo[8] = { c->n_layer, c->n_embd, c->kv_rank, c->n_rot, c->kpool, c->idx_hd, c->n_vocab, m->max_ctx };
    h = fnv(h, geo, sizeof geo);
    for (int f = 0; f < m->g.n_files; f++) {
        struct stat st;
        if (!stat(m->g.paths[f], &st)) { int64_t sz = (int64_t)st.st_size; h = fnv(h, &sz, sizeof sz); }
    }
    if (m->abl.v) {
        h = fnv(h, &m->abl.k, sizeof m->abl.k);
        h = fnv(h, &m->abl.scale, sizeof m->abl.scale);
    }
    return h;
}

typedef struct { FILE *f; int writing, ok; } Io;
static void io(Io *s, void *p, size_t bytes) {
    if (s->ok && bytes) s->ok = (s->writing ? fwrite(p, 1, bytes, s->f) : fread(p, 1, bytes, s->f)) == bytes;
}

static void state_body(Model *m, Io *s) {
    const Cfg *c = &m->c;
    const int kw = c->kv_rank + c->n_rot;
    int len = m->n_past;
    io(s, &len, sizeof len);
    if (!s->writing) {
        if (!s->ok || len < 0 || len > m->max_ctx) { s->ok = 0; return; }
        state_grow(m, len > 0 ? len : 1);
    }
    io(s, m->toks, sizeof(int) * (size_t)len);
    for (int il = 0; il < c->n_layer && s->ok; il++) {
        Layer *l = &m->L[il];
        io(s, l->keys, sizeof(float) * (size_t)len * kw);
        if (l->has_idx) {
            io(s, l->vg, sizeof(float) * (size_t)len * 2 * c->idx_hd);
            io(s, l->pools, sizeof(float) * (size_t)(len / c->kpool) * c->idx_hd);
        }
    }
    if (!s->writing && s->ok) m->n_past = len;
}

static void state_save(Model *m, const char *gguf_path) {
    const char *path = getenv("HY4F_STATE_FILE");
    if (!path || !*path) return;
    char tmp[1100];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) { fprintf(stderr, "[hy4f] state: cannot write %s: %s\n", tmp, strerror(errno)); return; }
    chmod(tmp, 0600);   /* the state encodes the conversation */
    Io s = { f, 1, 1 };
    char magic[8]; memcpy(magic, HY4F_STATE_MAGIC, 8);
    uint32_t ver = HY4F_STATE_VERSION;
    uint64_t fp = state_fingerprint(m, gguf_path);
    io(&s, magic, 8); io(&s, &ver, sizeof ver); io(&s, &fp, sizeof fp);
    state_body(m, &s);
    if (fflush(f) != 0 || fsync(fileno(f)) != 0) s.ok = 0;
    if (fclose(f) != 0) s.ok = 0;
    if (!s.ok || rename(tmp, path) != 0) { fprintf(stderr, "[hy4f] state: writing %s failed\n", path); remove(tmp); return; }
    fprintf(stderr, "[hy4f] state: saved %d positions to %s\n", m->n_past, path);
}

static void state_load(Model *m, const char *gguf_path) {
    const char *path = getenv("HY4F_STATE_FILE");
    if (!path || !*path) return;
    FILE *f = fopen(path, "rb");
    if (!f) return;
    Io s = { f, 0, 1 };
    char magic[8] = { 0 };
    uint32_t ver = 0;
    uint64_t fp = 0;
    io(&s, magic, 8); io(&s, &ver, sizeof ver); io(&s, &fp, sizeof fp);
    const char *why = NULL;
    if (!s.ok || memcmp(magic, HY4F_STATE_MAGIC, 8)) why = "not a state file";
    else if (ver != HY4F_STATE_VERSION) why = "another format version";
    else if (fp != state_fingerprint(m, gguf_path)) why = "another build, model, context or refusal setting";
    else {
        state_body(m, &s);
        if (!s.ok) { m->n_past = 0; why = "truncated or damaged"; }
    }
    fclose(f);
    if (why) fprintf(stderr, "[hy4f] state: ignoring %s: %s\n", path, why);
    else fprintf(stderr, "[hy4f] state: restored %d positions from %s\n", m->n_past, path);
}

/* ---------------- serving ---------------- */

static const ColiServeWireProfile hy4f_wire = {
    .max_header_bytes = 511,
    .max_payload_bytes = 1u << 26,
    .max_tokens = 1 << 22,
    .require_exact_lf = 1,
    .require_finite_sampling = 0,
};

typedef struct { char id[COLI_SERVE_ID_CAP]; int max_tok; float temp, top_p; char *payload; int plen; } Req;
#define HY_QMAX 16
static Req g_q[HY_QMAX];
static int g_qn;
static int g_eof;   /* stdin ended: the turns already queued still run */

/* One command off stdin: a SUBMIT is queued; 1 when it cancels `cur`, -1 at the end. */
static int serve_read_cmd(const char *cur) {
    ColiServeCommand cmd;
    ColiServeReadResult r = coli_serve_read_command(stdin, &hy4f_wire, &cmd);
    if (r == COLI_SERVE_READ_EOF || r == COLI_SERVE_READ_BAD_FRAME) return -1;
    if (r == COLI_SERVE_READ_NOMEM) { coli_serve_write_error(stdout, cmd.id, "out of memory"); return -1; }
    if (r == COLI_SERVE_READ_BAD_REQUEST && cmd.kind == COLI_SERVE_COMMAND_SUBMIT) {
        coli_serve_write_error(stdout, cmd.id, "bad submit header");
        return -1;
    }
    if (r != COLI_SERVE_READ_OK) return 0;
    int cancel = 0;
    if (cmd.kind == COLI_SERVE_COMMAND_CANCEL || cmd.kind == COLI_SERVE_COMMAND_STOP) cancel = cur && !strcmp(cmd.id, cur);
    else if (cmd.kind == COLI_SERVE_COMMAND_SUBMIT) {
        if (g_qn < HY_QMAX) {
            Req *q = &g_q[g_qn++];
            snprintf(q->id, sizeof q->id, "%s", cmd.id);
            q->max_tok = cmd.max_tokens; q->temp = cmd.temperature; q->top_p = cmd.top_p;
            q->payload = (char *)coli_serve_command_take_payload(&cmd);
            q->plen = (int)cmd.payload_bytes;
        } else coli_serve_write_error(stdout, cmd.id, "queue full");
    } else if (cmd.kind == COLI_SERVE_COMMAND_IMAGE || cmd.kind == COLI_SERVE_COMMAND_DECIDE) {
        coli_serve_write_error(stdout, cmd.id, "this engine reads text only");
    }
    coli_serve_command_dispose(&cmd);
    return cancel;
}

static int kv_prefix_on(void) {
    const char *e = getenv("COLI_KV_PREFIX");
    return !(e && *e == '0');
}

static void serve_turn(Model *m, Tok *T, Req *q, const char *gguf_path) {
    const Cfg *c = &m->c;
    int cap = q->plen + 16;
    int *ids = (int *)malloc(sizeof(int) * (size_t)cap);
    if (!ids) die("out of memory");
    const int np = tok_encode(T, q->payload, q->plen, ids, cap);
    if (np <= 0) { coli_serve_write_error(stdout, q->id, "empty prompt"); free(ids); return; }
    if (np >= m->max_ctx) {
        char msg[160];
        snprintf(msg, sizeof msg, "CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d", np, q->max_tok, m->max_ctx);
        coli_serve_write_error(stdout, q->id, msg);
        free(ids);
        return;
    }
    int max_tok = q->max_tok;
    if (max_tok > m->max_ctx - np) max_tok = m->max_ctx - np;
    g_temp = q->temp; g_nuc = q->top_p;
    /* the held positions this prompt begins with are its own: attention is causal */
    int reuse = 0;
    if (kv_prefix_on()) {
        const int lim = np - 1 < m->n_past ? np - 1 : m->n_past;
        while (reuse < lim && m->toks[reuse] == ids[reuse]) reuse++;
    }
    truncate_to(m, reuse);
    if (getenv("COLI_PREFIX_LOG")) fprintf(stderr, "[PREFIX] reusing %d of %d prompt tokens\n", reuse, np);
    coli_serve_write_accept(stdout, q->id, np);
    double t0 = now_s();
    float *logits = falloc(c->n_vocab);
    prefill(m, ids + reuse, np - reuse, logits);
    double t_prompt = now_s() - t0;
    stats_line(m, "prompt", t_prompt, np - reuse);
    int gen = 0, limited = 1;
    char buf[512];
    double t1 = now_s();
    int held = -1;   /* an accepted draft: in the sequence already, the logits its successor's */
    for (int s = 0; s < max_tok; s++) {
        const int fed = held >= 0, nt = fed ? held : pick_tok(logits, c->n_vocab, -1);
        held = -1;
        mtp_count(m, nt);
        if (is_stop(nt)) { limited = 0; break; }
        const int nb = tok_decode(T, &nt, 1, buf, (int)sizeof buf - 1);
        coli_serve_write_data(stdout, q->id, buf, (size_t)(nb > 0 ? nb : 0));
        gen++;
        int cancelled = 0;
        while (!g_eof && coli_stdin_readable()) {
            const int r = serve_read_cmd(q->id);
            if (r < 0) g_eof = 1;
            if (r > 0) cancelled = 1;
        }
        if (cancelled) { limited = 0; break; }
        if (s == max_tok - 1 || m->n_past + 1 >= m->max_ctx) break;
        if (!fed) held = decode_next(m, nt, logits, g_temp <= 0 && m->n_past + 2 < m->max_ctx);
    }
    const double dt = now_s() - t0;
    hy_vk_report(m, "turn");
    stats_line(m, "decode", now_s() - t1, gen);
    ColiServeDone done = {
        .completion_tokens = gen,
        .tokens_per_second = now_s() - t1 > 0 ? gen / (now_s() - t1) : 0.0,
        .cache_hit_percent = 0.0,
        .rss_gb = rss_gb(),
        .prompt_tokens = np,
        .length_limited = limited,
    };
    coli_serve_write_done(stdout, q->id, &done);
    printf("PROF %.6f %d %d %.6f 0.0 %.6f %.6f %.6f %lld\n", dt, np, gen, 0.0, 0.0, t_prompt, 0.0, m->forwards);
    fflush(stdout);
    state_save(m, gguf_path);
    hy_vk_save();
    free(ids); free(logits);
}

static void serve_loop(Model *m, Tok *T, const char *gguf_path) {
    coli_serve_stdio_init();
    coli_serve_write_ready(stdout, rss_gb());
    for (;;) {
        while (!g_qn) if (g_eof || serve_read_cmd(NULL) < 0) return;
        Req q = g_q[0];
        memmove(g_q, g_q + 1, sizeof(Req) * (size_t)(--g_qn));
        serve_turn(m, T, &q, gguf_path);
        free(q.payload);
    }
}

/* ---------------- main ---------------- */

static int parse_ids(const char *s, int *out, int cap) {
    int n = 0;
    while (*s && n < cap) {
        char *end;
        long v = strtol(s, &end, 10);
        if (end == s) { s++; continue; }
        out[n++] = (int)v;
        s = end;
    }
    return n;
}

static void stops_load(Model *m, const char *snap) {
    Cfg *c = &m->c;
    char path[2048];
    snprintf(path, sizeof path, "%s/generation_config.json", snap);
    FILE *f = fopen(path, "rb");
    c->n_stop = 0;
    if (f) {
        char buf[4096];
        const size_t n = fread(buf, 1, sizeof buf - 1, f);
        fclose(f);
        buf[n] = 0;
        char *arena = NULL;
        jval *r = json_parse(buf, &arena);
        jval *e = r ? json_get(r, "eos_token_id") : NULL;
        if (e && e->t == J_ARR) {
            for (int i = 0; i < e->len && c->n_stop < 16; i++) c->stop_ids[c->n_stop++] = (int)e->kids[i]->num;
        } else if (e && e->t == J_NUM) c->stop_ids[c->n_stop++] = (int)e->num;
        free(arena);
    }
    if (!c->n_stop) {
        int64_t eos = gguf_get_int(&m->g, "tokenizer.ggml.eos_token_id", -1);
        if (eos >= 0) c->stop_ids[c->n_stop++] = (int)eos;
    }
}

int main(int argc, char **argv) {
    coli_omp_hot_team(argv, "hy4f", 0);
    coli_omp_tune_threads("hy4f");
    const char *snap = getenv("SNAP");
    if (!snap) { coli_print_launcher_help("Hy4-flash", "SNAP=<model directory> ./hy4f [cap]"); return 1; }
    const int cap = argc > 1 ? coli_arg_int(argv[1], "cache/layer") : 0;
    g_dump = getenv("HY4F_DUMP");
    char gj[4096], gp[4096];
    snprintf(gj, sizeof gj, "%s/gguf.json", snap);
    FILE *f = fopen(gj, "rb");
    if (!f) die("%s: %s (make the model directory with tools/gguf_import.py)", gj, strerror(errno));
    char buf[8192];
    const size_t nb = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    buf[nb] = 0;
    char *arena = NULL;
    jval *r = json_parse(buf, &arena);
    jval *gv = r ? json_get(r, "gguf") : NULL;
    const char *gpath = gv && gv->t == J_STR ? gv->str : NULL;
    if (!gpath || !*gpath) die("%s: no \"gguf\" path", gj);
    gguf_path_join(gp, sizeof gp, snap, gpath);
    free(arena);
    int ctx = env_int("CTX", 32768);
    if (ctx < 16) ctx = 16;
    Model *m = &g_m;
    model_load(m, gp, cap, ctx);
    hy_vk_tier_start(m, snap);
    stops_load(m, snap);
    Tok T;
    char tp[2048];
    snprintf(tp, sizeof tp, "%s/tokenizer.json", snap);
    tok_load(&T, tp);
    if (getenv("SERVE") && getenv("SERVE")[0] == '1') stops_arm_tok(&m->c, m->c.n_stop ? m->c.stop_ids[0] : -1, &T);
    else stops_arm(&m->c, -1);   /* a plain run ends at the end-of-generation tokens only */
    if (getenv("SERVE") && getenv("SERVE")[0] == '1') {
        state_load(m, gp);
        serve_loop(m, &T, gp);
        return 0;
    }
    /* one prompt, greedy: HY4F_IDS="1 2 3" or HY4F_PROMPT="text", NGEN tokens */
    int *ids = (int *)malloc(sizeof(int) * (size_t)ctx), np = 0;
    if (!ids) die("out of memory");
    const char *is = getenv("HY4F_IDS"), *pt = getenv("HY4F_PROMPT");
    if (is && *is) np = parse_ids(is, ids, ctx);
    else if (pt) np = tok_encode(&T, pt, (int)strlen(pt), ids, ctx);
    if (np <= 0) die("set HY4F_IDS or HY4F_PROMPT (or SERVE=1)");
    const int ngen = env_int("NGEN", 16);
    const char *lpath = getenv("HY4F_LOGITS");
    FILE *lf = lpath && *lpath ? fopen(lpath, "wb") : NULL;
    if (lpath && *lpath && !lf) die("HY4F_LOGITS %s: %s", lpath, strerror(errno));
    g_temp = 0;
    fprintf(stderr, "prompt tokens:");
    for (int i = 0; i < np; i++) fprintf(stderr, " %d", ids[i]);
    fprintf(stderr, "\n");
    float *logits = falloc(m->c.n_vocab);
    double t0 = now_s();
    prefill(m, ids, np, logits);
    stats_line(m, "prompt", now_s() - t0, np);
    printf("output tokens:");
    double t1 = now_s();
    int gen = 0, held = -1;   /* held: an accepted draft (serve_turn's) */
    for (int s = 0; s < ngen; s++) {
        if (lf && fwrite(logits, sizeof(float), (size_t)m->c.n_vocab, lf) != (size_t)m->c.n_vocab) die("HY4F_LOGITS: write failed");
        const int fed = held >= 0, nt = fed ? held : argmax_v(logits, m->c.n_vocab);
        held = -1;
        mtp_count(m, nt);
        printf(" %d", nt);
        fflush(stdout);
        gen++;
        if (is_stop(nt) || s == ngen - 1 || m->n_past + 1 >= ctx) break;
        /* HY4F_LOGITS: a forward a token, so the file has every step's logits */
        if (!fed) held = decode_next(m, nt, logits, !lf && m->n_past + 2 < ctx);
    }
    printf("\n");
    hy_vk_report(m, "run");
    stats_line(m, "decode", now_s() - t1, gen);
    hy_vk_save();
    if (lf) fclose(lf);
    free(ids); free(logits);
    return 0;
}

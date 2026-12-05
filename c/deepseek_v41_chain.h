/* deepseek_v41_chain.h -- DeepSeek V4.1 Flash's layers as a dense chain on the Vulkan
 * device (vk_chain.h). Included once by deepseek_v41.c in a COLI_VULKAN build, before
 * forward_full, whose layer loop it stands in for; COLI_VK_CHAIN decides
 * (coli_vk_chain_decide, this engine's integrated GPU default COLI_VK_CHAIN_UNMEASURED:
 * off, not measured on a V4.1 checkpoint).
 *
 * The residual is hc_mult streams per position (mHC), and a site collapses them with the
 * mix the site BEFORE it computed (forward_full: pre_mix). What runs where, per layer, for
 * one block of rows (decode: one row; a prompt in chunks of COLI_VK_CHAIN_ROWS):
 *   device, frame A1: the previous layer's FFN branch (the routed sum from the host plus
 *     the shared expert) written back into the streams (mHC post); on an engram layer the
 *     engram (eng_wkv over the n-gram rows the host looked up, the gate into each stream);
 *     on a DSpark target layer the streams' mean for the draft head; the attention site:
 *     hc_attn_fn, the split with Sinkhorn, the collapse with the previous site's mix, the
 *     RMSNorm; the attention: wq_a, its norm, wq_b, wkv, its norm, RoPE on interleaved
 *     pairs, the new rows into the window ring; on a kv_source layer the compressor (its
 *     rolling group on the device, the pooled latent's norm), the index keys (idx_wk,
 *     norm, RoPE) and the compressed rows' RoPE; on an index source the indexer (idx_wq_b
 *     and its RoPE, weights_proj, the scores against the keys the CPU would read, the
 *     candidate blocks, the top-k); the sparse attention with the sink over the window
 *     and the selection, the inverse RoPE, the grouped wo_a and wo_b; mHC post; the FFN
 *     site's split, collapse and norm. Then the frame is waited for.
 *   host: the router and the routed experts (moe_run_at without the shared expert: the
 *     expert tier's batch and the CPU's share).
 *   device, frame A2 (not waited for): the shared expert (clamped SwiGLU).
 *   A decode step with V41_CHAIN_MERGE: A1 and A2 one frame, the host waiting at marks
 *     inside it for what it reads (v41c_merged).
 * The final streams and the last FFN site's mix come back to the host, which collapses
 * them and runs the final norm and the head as before.
 *
 * State, and who owns it: the host's stays canonical. Everything a forward changes there
 * (the window ring and its position map, the compressed rows and index keys, the
 * compressor's group, the published index keys) is written back once the forward's last
 * frame is through, as the CPU would have left it (a speculative verify's undo rows
 * included), so a lost device, a rollback, a reset or a CPU forward never has to rebuild
 * anything. The device mirrors it: the window ring holds window + chunk rows (so no row
 * of a chunk overwrites one an earlier row still reads) behind a watermark win_valid;
 * the compressed rows and index keys of each kv_source layer behind kv_valid[layer]; the
 * compressor's group goes up at every forward's start (two groups of head_dim floats).
 * Every host write lowers the watermarks: a CPU forward (v41c_cpu_step), a rejected
 * draft (v41c_rollback), a reset (v41c_reset). A lost device (COLI_VK_CHAIN_FAULT=n
 * fakes it): the forward runs again on the CPU from its input, which the chain leaves
 * untouched until every chunk is through, and the CPU runs from there.
 *
 * Past the device's budget (vk_kvsplit.h) each kv_source layer's compressed rows keep
 * only some blocks on the device: a window over the newest rows and the blocks the
 * indexer picks most; the rest stay in the host's ckv, which holds every row. A layer's
 * sparse attention stages only selected missing rows in bounded device scratch and
 * reads them alongside resident rows in the original list order (vkc_kv_ds), preserving
 * the complete device result regardless of residency. New compressed rows go through a
 * scratch into their slots, and come back into the host's ckv as soon as their layer's
 * frame is through, so the host part of a later chunk finds every row it reads there.
 * The window ring and the index keys stay whole on the device (every row reads them
 * every step). Below the budget the mirrors are whole, as above.
 *
 * The chain declines (the CPU runs the forward, the watermarks follow) under V41_TRACE,
 * for prompts only when COLI_VK_CHAIN=2 and the forward has two rows or fewer, and for a
 * model its shaders or this file do not take: head_dim above 1024, a window plus top-k
 * above 3072 entries, an indexer above 64 heads or 4096 query floats, more than 8 hyper-
 * connection streams, a compressed layer that is not an index source and reads the list
 * of an earlier index source with another ratio (or of none), a candidate-mask consumer
 * with another ratio than the candidate source.
 *
 * Layers on two devices (docs/vulkan.md, "Layers on two devices"): with COLI_VK_DEV2 a
 * second chain takes the layers after the primary's on that device (its own fit from
 * layer N, COLI_VK_CHAIN_LAYERS2; its own copies of their matrices, which the per-matrix
 * path never sees); the head stays on the host. It starts only at a layer that reads
 * nothing the layers before it make in a forward (v41c_dev2_from: its first compressed
 * layer owns its caches and runs its indexer, and no candidate mask crosses): the
 * primary's fit comes down to that layer when it is the fit's choice. The index keys a
 * layer there reads of an earlier layer (the published-key rule) come from the host,
 * which the primary's forward has written back by then. A forward runs the primary's
 * layers, then the second device's from the streams it hands over; a lost second device
 * leaves the CPU to run its layers from there (the host's state is current: nothing to
 * rebuild), and both chains go off. */
#include "vk_chain.h"
#include "vk_kvsplit.h"

typedef struct {
    int ok, failed;
    int rows;                                  /* scratch rows */
    int Wd, K, W, rmax;                        /* device ring rows, top-k slots, window, largest ratio */
    VkcBuf *prm;
    size_t *o_an, *o_fn, *o_qn, *o_kn, *o_sink, *o_hca, *o_hcf, *o_cn, *o_ikn, *o_eq, *o_ek;
    ColiVkTensor **fna, **fnf;                 /* the mHC mix matrices (f32) */
    VkcBuf **win, **ckv, **ikey, **ring;
    int *kv_valid, *ccap;
    int win_valid;
    VkcBuf *xs, *xn, *mix, *hpa, *hpf, *col, *nrm, *qa, *qr, *q, *kv, *heads, *grp, *br, *craw, *cscr;
    VkcBuf *iq, *ihw, *isc, *pv, *pc, *bm, *blist, *list, *cs, *erows, *ekv, *gs, *us, *hs, *ds;
    VkcBuf *h2d, *mh, *xd, *hpd, *pull, *routed;
    size_t row0;                               /* a chunk row's bytes, and the chunk's rows, at the first forward */
    int rows0;
    float *host_routed;
    unsigned long long forwards;
    double host_ms;
    VkcKvSplit ks;                             /* the compressed rows split past the device's budget (ks.on) */
    int *sli, nsl, rmin, planned;              /* per layer its table (-1 none), tables, the least ratio */
    VkcBuf *cnew, *cdn;                        /* a chunk's new compressed rows, and their copy for the host */
    int lo, d;                                 /* its layers start at lo, on device d (vkc_device) */
    unsigned long long dsteps, dframes, dslices;   /* the turn's decode steps so far (v41c_turn) */
    int dpos0, dpos1;
    double dsec, dwait, ddev, dbytes;          /* their time, the host's waits, the frames' spans, GEMV bytes */
    unsigned long long dmarks, dmiss;          /* their waits on marks inside a frame, the marks that showed late */
    double dprof0[VKC_PROF_KINDS], dgb0, dgms0;   /* COLI_VK_CHAIN_PROF: the profile where the turn's steps began */
    int n;                                     /* the layers on the device: lo..lo+n-1 (a partial chain) */
    VkcBuf *cmd, *ld;                          /* the handoff: the candidate blocks and the index list, down */
    VkcBuf *hx, *lg;                           /* the head's rows up and its logits down (v41c_head) */
    VkcBuf *lac, *lan, *lsc;                   /* the lookahead's collapse, norm and gate scores (v41c_look) */
    VkcBuf *lsd[MES_LOOK_DEEP];                /* and the scores of the lnd layers after it (V41_LOOKAHEAD_DEPTH) */
    int lnd;
    VkcBuf *rsc;                               /* the router's scores, down for moe_run_at (v41c_router) */
    VkcBuf *dsd;                               /* a chunk's shared expert rows down (v41c_lw) */
    VkcBuf *xall, *dsall;                      /* every row's streams and shared expert rows (V41_CHAIN_LW_KEEP) */
} V41Chain;

static V41Chain *g_v41c;
static int g_vk_chain = 0;
static int g_v41c_inited = 0;
/* the second device's chain (layers g_v41_fit.n..) and its fit */
static V41Chain *g_v41c2;
static VkcFit g_v41c_fit2;
static int g_v41c_fit2_on;
static V41Chain *v41c_of(int d) { return d ? g_v41c2 : g_v41c; }
static const char *v41c_name(const V41Chain *ch) { return ch && ch->d ? "deepseek_v41 dev2" : "deepseek_v41"; }
static int v41c_dev2_wanted(void) { const char *e = getenv("COLI_VK_CHAIN_DEV2"); return !(e && *e == '0'); }
static int v41c_own(const V41Chain *ch, int i) { return i >= ch->lo && i < ch->lo + ch->n; }

/* The window ring's extra rows at setup: COLI_VK_CHAIN_ROWS when set, else 512; a forward
 * whose chunk is bigger grows the rings first (v41c_grow_win). */
static int v41c_rows(void) {
    const char *e = getenv("COLI_VK_CHAIN_ROWS");
    int v = e && *e && strcmp(e, "auto") ? atoi(e) : 512;
    return v < 1 ? 1 : v > 65535 ? 65535 : v;
}
/* COLI_VK_CHAIN_SLICE: the weighted multiply-adds one submission of a prompt takes
 * (vkc_slice), 2^35 unless set; 0 records each layer's attention frame whole. At 2^35 a
 * frame is about 70 ms of tiled GEMM at 0.5 T multiply-adds a second, or 170 ms of the
 * attention's scattered reads at 25 G a second (8 each): far below the 2 s after which
 * amdgpu resets a job, at a few percent of a prompt's time in submissions. */
static long long v41c_slice(void) {
    static long long v = -1;
    if (v < 0) { const char *e = getenv("COLI_VK_CHAIN_SLICE"); v = e && *e ? atoll(e) : 1LL << 35; if (v < 0) v = 0; }
    return v;
}
/* v41c_res counts instead of reserving while g_v41c_count >= 0 (the chunk's sizing); with
 * g_v41c_dev_only the device's buffers only (VKC_DEV: what the driver's budget counts) */
static long long g_v41c_count = -1;
static int g_v41c_dev_only;
static int v41c_res(VkcBuf **b, size_t floats, int kind) {
    if (g_v41c_count >= 0) {
        if (!g_v41c_dev_only || kind == VKC_DEV) g_v41c_count += (long long)(floats ? floats : 1) * (long long)sizeof(float);
        return 1;
    }
    return vkc_reserve(b, (floats ? floats : 1) * sizeof(float), kind);
}

/* The second device's copies, by host pointer (the per-matrix path's map is the
 * primary's): an open table, grown at half full. */
typedef struct { const void *k; ColiVkTensor *t; } V41cD2;
static V41cD2 *g_v41c_d2;
static size_t g_v41c_d2cap, g_v41c_d2n;
static ColiVkTensor **v41c_d2_slot(const void *k) {
    if ((g_v41c_d2n + 1) * 2 > g_v41c_d2cap) {
        size_t nc = g_v41c_d2cap ? g_v41c_d2cap * 2 : 256;
        V41cD2 *nt = calloc(nc, sizeof *nt);
        if (!nt) return NULL;
        for (size_t i = 0; i < g_v41c_d2cap; i++) {
            if (!g_v41c_d2[i].k) continue;
            size_t h = ((uintptr_t)g_v41c_d2[i].k >> 4) & (nc - 1);
            while (nt[h].k) h = (h + 1) & (nc - 1);
            nt[h] = g_v41c_d2[i];
        }
        free(g_v41c_d2); g_v41c_d2 = nt; g_v41c_d2cap = nc;
    }
    size_t h = ((uintptr_t)k >> 4) & (g_v41c_d2cap - 1);
    while (g_v41c_d2[h].k && g_v41c_d2[h].k != k) h = (h + 1) & (g_v41c_d2cap - 1);
    if (!g_v41c_d2[h].k) { g_v41c_d2[h].k = k; g_v41c_d2n++; }
    return &g_v41c_d2[h].t;
}
static void v41c_d2_forget(const void *k) {   /* its copy freed; the key stays, empty */
    if (!k || !g_v41c_d2cap) return;
    size_t h = ((uintptr_t)k >> 4) & (g_v41c_d2cap - 1);
    while (g_v41c_d2[h].k && g_v41c_d2[h].k != k) h = (h + 1) & (g_v41c_d2cap - 1);
    if (g_v41c_d2[h].k) { coli_vk_tensor_free(g_v41c_d2[h].t); g_v41c_d2[h].t = NULL; }
}
/* fp8 tiles' scales written out for their rows (fmt 12's form) */
static float *v41c_fp8_scales(const W8 *w) {
    int groups = (w->I + FP8_TILE - 1) / FP8_TILE;
    float *scales = malloc((size_t)w->O * groups * sizeof(float));
    if (!scales) return NULL;
    for (int o = 0; o < w->O; o++)
        for (int g = 0; g < groups; g++) scales[(size_t)o * groups + g] = ue8m0(w->s[(size_t)(o / FP8_TILE) * groups + g]);
    return scales;
}
/* A GGUF's matrix (a W8 or WB the loader read as ggml rows of type gt, interleaved by 16
 * where the type has that form) on the device, as deepseek_v4's chain takes them: its
 * blocks as the file has them (100 + the type), a float type as floats (f16 as fmt 14).
 * For the per-head reader (vkc_mla_hgemv, which has no block form: wo_a) Q8_0 goes up as
 * int8 with a scale per 32 (fmt 13, the same numbers) and any other type as floats.
 * -1: no device form. */
static int v41c_gq_fmt(int gt, int I, int hgemv) {
    const int b = gq_r16_base(gt), base = b >= 0 ? b : gt;
    if (base == GQ_F32) return 10;
    if (base == GQ_BF16) return 11;
    if (base == GQ_F16) return hgemv ? 10 : 14;
    if (hgemv) return base == GQ_Q8_0 && I % 32 == 0 ? 13 : 10;
    const int be = coli_vk_block_elems(100 + base);
    return be > 0 && I % be == 0 ? 100 + base : -1;
}
static ColiVkTensor *v41c_gq(const uint8_t *data, int gt, int O, int I, int hgemv) {
    const int fmt = v41c_gq_fmt(gt, I, hgemv);
    if (!data || fmt < 0 || O < 1 || I < 1) return NULL;
    const int b = gq_r16_base(gt), base = b >= 0 ? b : gt;
    const int64_t rb = gq_row_bytes(base, I);   /* a file row */
    if (rb <= 0 || (b >= 0 && O % 16)) return NULL;
    ColiVkTensor **slot = NULL;
    VkEntry *e = NULL;
    if (vkc_device_now()) {
        if (!(slot = v41c_d2_slot(data))) return NULL;
        if (*slot) return *slot;
    } else {
        if (!(e = vk_entry(data, fmt, O, I)) || e->refused) return NULL;
        if (e->t) return e->t;
    }
    const uint8_t *src = data;
    uint8_t *file = NULL;   /* the file's rows of an interleaved matrix */
    void *conv = NULL;      /* fmt 13's codes or fmt 10's floats */
    float *sc = NULL;
    int gs = 0, ok = 1;
    if (b >= 0) {
        if (!(file = malloc((size_t)rb * O))) ok = 0;
        else { gq_r16_unpack(gt, file, data, O, I); src = file; }
    }
    const void *weights = src;
    if (ok && fmt == 13) {   /* Q8_0 (a half scale, 32 int8 codes a block): codes and scales apart */
        const int nb = I / 32;
        int8_t *q = malloc((size_t)O * I);
        sc = malloc((size_t)O * nb * sizeof(float));
        if (!q || !sc) { free(q); ok = 0; }
        else {
            for (int r = 0; r < O; r++)
                for (int k = 0; k < nb; k++) {
                    const uint8_t *blk = src + (size_t)r * rb + (size_t)k * 34;
                    uint16_t h; memcpy(&h, blk, 2);
                    sc[(size_t)r * nb + k] = gq_f16(h);
                    memcpy(q + (size_t)r * I + (size_t)k * 32, blk + 2, 32);
                }
            weights = conv = q; gs = 32;
        }
    } else if (ok && fmt == 10 && base != GQ_F32) {   /* the per-head reader's floats */
        float *f = malloc((size_t)O * I * sizeof(float));
        if (!f) ok = 0;
        else {
            for (int r = 0; r < O; r++) {
                const uint8_t *row = src + (size_t)r * rb;
                float *o = f + (size_t)r * I;
                if (base == GQ_F16) for (int c = 0; c < I; c++) { uint16_t h; memcpy(&h, row + 2 * c, 2); o[c] = gq_f16(h); }
                else if (base == GQ_BF16) for (int c = 0; c < I; c++) { uint16_t h; memcpy(&h, row + 2 * c, 2); uint32_t u = (uint32_t)h << 16; memcpy(&o[c], &u, 4); }
                else gq_dequant_row(base, row, o, I);
            }
            weights = conv = f;
        }
    }
    if (ok) ok = slot ? coli_vk_tensor_ensure2(slot, weights, sc, fmt, I, O, gs)
                      : coli_vk_tensor_ensure(&e->t, weights, sc, fmt, I, O, gs);
    free(file); free(conv); free(sc);
    if (slot) return ok ? *slot : NULL;
    if (!ok && !e->t) e->refused = 1;
    return ok ? e->t : NULL;
}
/* The device copies the per-matrix path keeps (vk_entry), uploaded here if it has not:
 * fp8 as fmt 12 with each 32x32 tile's scale written out for its rows, bf16 as fmt 11.
 * With the second device current, its own copies there. A GGUF's: v41c_gq. */
static ColiVkTensor *v41c_w8(const W8 *w) {
    if (w->gx) return v41c_gq(w->q, w->gt, w->O, w->I, 0);
    if (!w->q || w->O < 1 || w->I < 1) return NULL;
    if (vkc_device_now()) {
        ColiVkTensor **t = v41c_d2_slot(w->q);
        if (!t || *t) return t ? *t : NULL;
        float *scales = v41c_fp8_scales(w);
        int ok = scales && coli_vk_tensor_ensure2(t, w->q, scales, 12, w->I, w->O, FP8_TILE);
        free(scales);
        return ok ? *t : NULL;
    }
    VkEntry *e = vk_entry(w->q, 12, w->O, w->I);
    if (!e || e->refused) return NULL;
    if (e->t) return e->t;
    v41_dho_host(w->q);   /* not placed this way (device only): its rows back first */
    float *scales = v41c_fp8_scales(w);
    if (!scales) return NULL;
    int ok = coli_vk_tensor_ensure(&e->t, w->q, scales, 12, w->I, w->O, FP8_TILE);
    free(scales);
    return ok ? e->t : NULL;
}
static ColiVkTensor *v41c_wb(const WB *w) {
    if (w->gx) return v41c_gq(w->g, w->gt, w->O, w->I, 0);
    if (!w->w || w->O < 1 || w->I < 1) return NULL;
    if (vkc_device_now()) {
        ColiVkTensor **t = v41c_d2_slot(w->w);
        if (!t || *t) return t ? *t : NULL;
        return coli_vk_tensor_ensure2(t, w->w, NULL, 11, w->I, w->O, 0) ? *t : NULL;
    }
    VkEntry *e = vk_entry(w->w, 11, w->O, w->I);
    if (!e || e->refused) return NULL;
    if (e->t) return e->t;
    v41_dho_host(w->w);
    return coli_vk_tensor_ensure(&e->t, w->w, NULL, 11, w->I, w->O, 0) ? e->t : NULL;
}

/* wo_a for the per-head reader (vkc_mla_hgemv): a GGUF's in the reader's form */
static ColiVkTensor *v41c_w8h(const W8 *w) { return w->gx ? v41c_gq(w->q, w->gt, w->O, w->I, 1) : v41c_w8(w); }

/* ---- the host's writes: the device's copies follow ------------------------------------- */
static void v41c_lower_one(Model *m, V41Chain *ch, int pos) {
    if (!ch || !ch->ok) return;
    if (pos < 0) pos = 0;
    if (ch->win_valid > pos) ch->win_valid = pos;
    /* every kv_source layer: the chain's own, and (a partial chain) another layer whose
     * index keys a chain layer reads; the split's tables are the chain's layers' only */
    for (int i = 0; i < m->c.n_layers; i++) {
        int r = m->c.compress_ratio[i];
        if (m->c.kv_source[i] && r > 0 && ch->kv_valid[i] > pos / r) ch->kv_valid[i] = pos / r;
        if (m->c.kv_source[i] && r > 0 && ch->sli[i] >= 0) vkc_kv_lower(&ch->ks, ch->sli[i], pos / r);
    }
}
static void v41c_lower(Model *m, int pos) { for (int d = 0; d < 2; d++) v41c_lower_one(m, v41c_of(d), pos); }   /* both chains */
static void v41c_cpu_step(Model *m, int start_pos) { v41c_lower(m, start_pos); }      /* a CPU forward from start_pos */
static void v41c_rollback(Model *m, int committed_end) { v41c_lower(m, committed_end); }  /* rows past it rejected */
static void v41c_reset(Model *m) { v41c_lower(m, 0); }

/* ---- setup ----------------------------------------------------------------------------- */
static const char *v41c_unsupported(const Model *m) {
    const Cfg *c = &m->c;
    int L = c->n_layers, K = c->index_topk > 0 ? c->index_topk : 0;
    if (c->head_dim > 1024 || c->head_dim < 1 || c->rope_dim < 2 || (c->rope_dim & 1) || c->rope_dim > c->head_dim)
        return "an attention geometry its shaders do not take";
    if (c->window + K > 3072 || c->window < 1) return "a window and top-k its attention does not take";
    if (c->hc_mult < 1 || c->hc_mult > 8 || c->hc_iters < 1) return "hyper-connections its shaders do not take";
    if ((c->n_heads * c->head_dim) % c->o_groups) return "an output grouping it does not take";
    int any_index = 0;
    for (int i = 0; i < L; i++) any_index |= c->index_source[i] && c->compress_ratio[i] > 0;
    if (any_index && (c->index_n_heads < 1 || c->index_n_heads > 64 || c->index_n_heads * c->index_head_dim > 4096 ||
                      c->index_head_dim < c->rope_dim || K < 1 || K > 4096)) return "an indexer its shaders do not take";
    int pub = -1;   /* the ratio of the last index source's list */
    for (int i = 0; i < L; i++) {
        int r = c->compress_ratio[i];
        if (r <= 0) continue;
        if (c->index_owner[i] < 0) return "a compressed layer with no kv_source before it";
        if (c->kv_source[i] && r > c->max_positions) return "a compression ratio past the context";
        if (c->index_source[i]) pub = r;
        else if (pub != r) return "a compressed layer that reads another ratio's index list";
    }
    int cs = c->candidate_source;
    if (cs >= 0 && cs < L && c->index_source[cs] && c->compress_ratio[cs] > 0) {
        if (c->candidate_block_size < 1 || c->candidate_topk_blocks < 1) return "candidate blocks it does not take";
        for (int i = cs + 1; i < L; i++)
            if (c->index_source[i] && c->compress_ratio[i] > 0 && c->compress_ratio[i] != c->compress_ratio[cs])
                return "a candidate mask read by a layer of another ratio";
    }
    return NULL;
}
static int v41c_cand_on(const Cfg *c) {
    int cs = c->candidate_source;
    return cs >= 0 && cs < c->n_layers && c->index_source[cs] && c->compress_ratio[cs] > 0;
}
/* The indexer's selection for a forward reaching ctx positions (v41c_attention): a row's
 * scores go through the scratch in passes of whole ranges of rg columns (a multiple of the
 * candidate block), each range's top-k into one of `slots` partial lists a row, merged
 * into the row's list, so the scratch does not grow with the context but by a list a
 * range. The candidate source keeps a row's block scores (bmr) and its block list (topb),
 * which the layers after it score through instead of the whole row. COLI_VK_DSV41_TOPK_RANGE
 * sets rg (32768 unless set; a shorter context's columns, in blocks, when fewer): at a
 * million positions 32 lists a row of top-k 512. */
typedef struct { int rg, slots, bmr, topb, blk; } V41Idx;
static V41Idx v41c_idx(const Cfg *c, size_t ctx) {
    static int rg0 = -1;
    if (rg0 < 0) { const char *e = getenv("COLI_VK_DSV41_TOPK_RANGE"); rg0 = e && *e ? atoi(e) : 32768; if (rg0 < 1) rg0 = 1; }
    V41Idx x = {rg0, 1, 0, 0, 1};
    if (v41c_cand_on(c)) {
        x.blk = c->candidate_block_size; x.topb = c->candidate_topk_blocks;
        x.bmr = (int)((ctx + (size_t)x.blk - 1) / (size_t)x.blk);
    }
    size_t cols = (ctx + 2 * (size_t)x.blk - 1) / (size_t)x.blk * (size_t)x.blk;   /* ctx and a block's slack */
    x.rg = (rg0 + x.blk - 1) / x.blk * x.blk;
    if ((size_t)x.rg > cols) x.rg = (int)cols;
    x.slots = (int)((ctx + (size_t)x.blk + (size_t)x.rg - 1) / (size_t)x.rg);
    return x;
}
/* a row's whole columns in one pass (a decode step's): ctx and a block's slack, in ranges */
static size_t v41c_idx_full(const V41Idx *x, size_t ctx) {
    return (ctx + (size_t)x->blk + (size_t)x->rg - 1) / (size_t)x->rg * (size_t)x->rg;
}
/* Whether the second device's chain may start at layer b: its layers read nothing the
 * layers before b make in a forward but index keys (the host's, written back by then).
 * The first compressed layer at or after b owns its caches and runs its indexer (no
 * compressed rows or index list from before b), and no candidate mask made before b is
 * read at or after it. */
static int v41c_clean_at(const Model *m, int b) {
    const Cfg *c = &m->c; int L = c->n_layers;
    for (int i = b; i < L; i++) {
        if (c->compress_ratio[i] <= 0) continue;
        if (!c->kv_source[i] || !c->index_source[i]) return 0;
        break;
    }
    if (v41c_cand_on(c) && c->candidate_source < b)
        for (int i = b; i < L; i++) if (c->index_source[i] && c->compress_ratio[i] > 0) return 0;
    return 1;
}

/* ---- the partial chain (vk_chain.h, vkc_fit): the first N layers on the device ------------
 * N is decided once, before anything goes up (v41c_fit_now: at v41_dho_open when the trunk
 * may live on the device only, else when the device opens after the weights): the layers
 * that fit the device's free memory less the tier's reserve, the chain's scratch for one
 * prompt chunk and the pools' granularity. The CPU runs layers N.. and the head; the
 * streams of every row and the last site's mix cross to the host once per forward
 * (v41c_forward), with the host state the CPU's layers read from a chain layer: the
 * candidate mask (m->candidates) and the index list (m->shared_topk). A chain layer that
 * reads the index keys of a CPU layer (the published-key rule) reads the host's rows, as
 * the CPU's layer order has them, from a mirror of that layer's keys. */
static int v41c_scratch(V41Chain *ch, Model *m, int rows, int ctx);
static int v41c_engram_layer(const Model *m, int i) {
    for (int t = 0; m->engram.active && t < m->engram.n_layers; t++) if (m->engram.layer_of[t] == i) return 1;
    return 0;
}
/* What layer i puts on the device, as vkc_fit counts it: its matrices in the forms they go
 * up in (dho: the device-only placement's set, views: wo_a per output group as well), its
 * state at its first size (the window ring, the compressor's group, 64 compressed rows and
 * keys), its part of the parameters and of a forward's pull buffer at `rows` rows; *mat
 * its matrices' payload (coli_vk_mem_info's count). From the config alone: it runs before
 * the layers are read (a GGUF's forms from its loaded layers: a GGUF has no device-only
 * placement, so the fit runs after the load). */
static size_t v41c_layer_bytes(const Model *m, int i, int rows, int dho, int views, size_t *mat) {
    const Cfg *c = &m->c;
    int D = c->dim, H = c->hc_mult, nm = (2 + H) * H, hd = c->head_dim, nh = c->n_heads, r = c->compress_ratio[i];
    int IH = c->index_n_heads, ID = c->index_head_dim, og = c->o_groups, ol = c->o_lora, W = c->window, QL = c->q_lora;
    int eng = v41c_engram_layer(m, i);
    size_t b = 0, mm = 0;
    #define T(fmt, I, O, gs) do { b += vkc_fit_tensor(fmt, I, O, gs); mm += coli_vk_tensor_payload(fmt, I, O, gs); } while (0)
    /* fp8 (or a GGUF's W8: its form, from the loaded layer, as v41c_gq puts it up) */
    /* l: the loaded layer, a GGUF's only (the checkpoint's fit with the dense weights on
     * the device runs before the layers are read, when m->L is not there yet) */
    #define T8(w, I, O, hg) do { const W8 *w_ = l ? (w) : NULL; \
        if (w_ && w_->gx) { int f_ = v41c_gq_fmt(w_->gt, I, hg); if (f_ >= 0) T(f_, I, O, f_ == 13 ? 32 : 0); } \
        else T(12, I, O, FP8_TILE); } while (0)
    #define TB(w, I, O) do { const WB *w_ = l ? (w) : NULL; \
        if (w_ && w_->gx) { int f_ = v41c_gq_fmt(w_->gt, I, 0); if (f_ >= 0) T(f_, I, O, 0); } \
        else T(11, I, O, 0); } while (0)
    const Layer *l = m->gguf && m->L ? &m->L[i] : NULL;
    T(10, H * D, nm, 0); T(10, H * D, nm, 0);                          /* the mHC mix matrices */
    T8(&l->wq_a, D, QL, 0); T8(&l->wq_b, QL, nh * hd, 0); T8(&l->wkv, D, hd, 0);
    T8(&l->wo_a, nh * hd / og, og * ol, 1);                            /* wo_a whole, the chain's */
    for (int g = 0; views && g < og; g++) T(12, nh * hd / og, ol, FP8_TILE);   /* and per group, the per-matrix path's */
    T8(&l->wo_b, og * ol, D, 0);
    T8(&l->sh_w1, D, c->moe_inter, 0); T8(&l->sh_w3, D, c->moe_inter, 0); T8(&l->sh_w2, c->moe_inter, D, 0);
    if (c->kv_source[i]) { TB(&l->comp_wkv, D, hd); if (r > 1) TB(&l->comp_wgate, D, hd); TB(&l->idx_wk, hd, ID); }
    if (c->index_source[i] && (r > 0 || dho)) { T8(&l->idx_wq_b, QL, IH * ID, 0); TB(&l->idx_wproj, D, IH); }
    if (eng) T8(&l->eng_wkv, m->engram.cols * m->engram.head_dim, D * (H + 1), 0);
    #undef TB
    #undef T8
    #undef T
    b += vkc_fit_buf((size_t)(W + v41c_rows()) * hd * sizeof(float));
    size_t f = (size_t)2 * D + QL + hd + nh + (size_t)2 * (3 + nm);
    if (c->kv_source[i] && r > 0) {
        int host = c->max_positions / r, first = host < 64 ? (host > 0 ? host : 1) : 64;
        if (r > 1) b += vkc_fit_buf((size_t)2 * r * hd * sizeof(float));
        b += vkc_fit_buf((size_t)first * hd * sizeof(float)) + vkc_fit_buf((size_t)first * ID * sizeof(float));
        f += hd + ID + (size_t)(rows / r) * (hd + ID) + (r > 1 ? (size_t)2 * r * hd : 0);
    }
    if (eng) f += (size_t)2 * H * D;
    f += (size_t)(rows < W ? rows : W) * hd;
    *mat = mm;
    return b + f * sizeof(float);
}
/* What the chain allocates whatever N: the scratch of one prompt chunk of `rows` rows at
 * window + rows positions (v41c_scratch's counting pass). */
static size_t v41c_fixed_bytes(Model *m, int rows) {
    const Cfg *c = &m->c;
    V41Chain t;
    memset(&t, 0, sizeof t);
    t.W = c->window; t.K = c->index_topk > 0 ? c->index_topk : 0; t.rmax = 1;
    for (int i = 0; i < c->n_layers; i++) if (c->kv_source[i] && c->compress_ratio[i] > t.rmax) t.rmax = c->compress_ratio[i];
    g_v41c_count = 0;
    v41c_scratch(&t, m, rows, t.W + rows);
    size_t b = (size_t)g_v41c_count;
    g_v41c_count = -1;
    return b;
}
/* With every layer on the device, the per-matrix path (COLI_VK_DENSE) also puts the bf16
 * head and each layer's router there as they are first used (and, for prompts only, wo_a
 * per output group): the tail. */
static size_t v41c_tail_bytes(const Model *m, int views) {
    if (!coli_vk_dense()) return 0;
    const Cfg *c = &m->c;
    size_t b = vkc_fit_tensor(11, c->dim, c->vocab, 0) + (size_t)c->n_layers * vkc_fit_tensor(11, c->dim, c->n_routed, 0);
    if (views) b += (size_t)c->n_layers * c->o_groups * vkc_fit_tensor(12, c->n_heads * c->head_dim / c->o_groups, c->o_lora, FP8_TILE);
    return b;
}
static int v41c_fit_now(Model *m) {
    if (g_v41_fit_done) return g_v41_fit.L > 0;
    g_v41_fit_done = 1;
    if (!g_vk_ready) return 0;
    int chain = v41c_decide(m);
    if (!chain || v41c_unsupported(m)) return 0;
    const Cfg *c = &m->c;
    int L = c->n_layers, rows = vkc_fit_rows(512), views = chain == COLI_VK_CHAIN_PREFILL;
    size_t *per = calloc((size_t)L, sizeof(size_t)), *mat = calloc((size_t)L, sizeof(size_t));
    if (!per || !mat) { free(per); free(mat); return 0; }
    for (int i = 0; i < L; i++) per[i] = v41c_layer_bytes(m, i, rows, g_v41_dho_try, views && g_v41_dho_try, &mat[i]);
    size_t fixed = v41c_fixed_bytes(m, rows);
    vkc_fit("deepseek_v41", L, per, mat, fixed, v41c_tail_bytes(m, views && !g_v41_dho_try), &g_v41_fit);
    g_v41_partial = vkc_fit_partial(&g_v41_fit);
    /* the layers the primary leaves, on COLI_VK_DEV2's device: from a layer that reads
     * nothing the layers before it make (v41c_clean_at; the fit's N comes down to the last
     * such layer, a forced one stays and the second device stays off), its own fit (its
     * layers' own set: no device-only placement there, the head on the host), its
     * pipelines up now */
    int n0 = g_v41_fit.n;
    if (g_v41_partial && n0 > 0 && n0 < L && v41c_dev2_wanted() && getenv("COLI_VK_DEV2") && coli_vk_dev2_open_env()) {
        int b = n0;
        while (b > 0 && !v41c_clean_at(m, b)) b--;
        if (b != n0 && g_v41_fit.forced) {
            fprintf(stderr, "[VK] deepseek_v41 chain: layer %d reads what the layers before it make in a forward; the second device's "
                            "chain starts only at a layer that does not (COLI_VK_CHAIN_LAYERS=%d would do): its layers stay on the CPU\n",
                    n0, b);
            b = 0;
        } else if (b != n0 && b > 0) {
            g_v41_fit.n = b; g_v41_fit.tail = 0; g_v41_fit.used_b = 0;
            for (int i = 0; i < b; i++) g_v41_fit.used_b += per[i];
            fprintf(stderr, "[VK] deepseek_v41 chain: %d of %d layers on the device: the second device's layers start at layer %d, "
                            "the last at or before %d that reads nothing the layers before it make in a forward\n", b, L, b, n0);
        }
        if (b > 0) {
            for (int i = b; i < L; i++) per[i] = v41c_layer_bytes(m, i, rows, 0, 0, &mat[i]);
            vkc_device(1);
            int n2 = vkc_fit("deepseek_v41 dev2", L - b, per + b, mat + b, fixed, 0, &g_v41c_fit2);
            if (n2 > 0 && !(vkc_init() && vkc_mla_ready() && vkc_mhc_ready() && vkc_dsv4_ready())) {
                fprintf(stderr, "[VK] deepseek_v41 chain: the second device's pipelines did not come up; its layers stay on the CPU\n");
                n2 = 0;
            }
            g_v41c_fit2_on = n2 > 0;
            vkc_device(0);
        }
    }
    free(per); free(mat);
    return 1;
}
/* The device-only placement was not chosen after all (the auto rule): the layers' matrices
 * are the chain's set alone, as its setup will place them (the placed line's count). */
static void v41c_fit_recount(Model *m) {
    if (g_v41_fit.L < 1 || !g_v41_fit.per || !g_v41_fit.mat) return;
    int rows = vkc_fit_rows(512);
    for (int i = 0; i < g_v41_fit.L; i++) g_v41_fit.per[i] = v41c_layer_bytes(m, i, rows, 0, 0, &g_v41_fit.mat[i]);
}

/* Layer i's state on the device, nothing of it read from disk: its mHC mix matrices (f32,
 * the host keeps them), its window ring and its compressor's group. Kept when there. */
static int v41c_layer_state(V41Chain *ch, Model *m, int i, const char **why) {
    Cfg *c = &m->c; Layer *l = &m->L[i];
    int H = c->hc_mult, D = c->dim, nm = (2 + H) * H, r = c->compress_ratio[i];
    *why = "a matrix the device refused";
    if (ch->d ? !coli_vk_tensor_ensure2(&ch->fna[i], l->hc_attn_fn.w, NULL, 10, H * D, nm, 0) ||
                !coli_vk_tensor_ensure2(&ch->fnf[i], l->hc_ffn_fn.w, NULL, 10, H * D, nm, 0)
              : !coli_vk_tensor_ensure(&ch->fna[i], l->hc_attn_fn.w, NULL, 10, H * D, nm, 0) ||
                !coli_vk_tensor_ensure(&ch->fnf[i], l->hc_ffn_fn.w, NULL, 10, H * D, nm, 0)) return 0;
    *why = "device memory for its state refused";
    if (!ch->win[i] && !(ch->win[i] = vkc_buf((size_t)ch->Wd * c->head_dim * sizeof(float), VKC_DEV))) return 0;
    if (c->kv_source[i] && r > 1 && !ch->ring[i] && !(ch->ring[i] = vkc_buf((size_t)2 * r * c->head_dim * sizeof(float), VKC_DEV)))
        return 0;
    return 1;
}
/* Layer i's tensors and state on the device (its matrices through the per-matrix path's
 * map: already there when the trunk lives on the device only). 0 with *why set. */
static int v41c_layer_up(V41Chain *ch, Model *m, int i, const char **why) {
    Cfg *c = &m->c; Layer *l = &m->L[i];
    int r = c->compress_ratio[i];
    *why = "a matrix the device refused";
    int ok = v41c_w8(&l->wq_a) && v41c_w8(&l->wq_b) && v41c_w8(&l->wkv) && v41c_w8h(&l->wo_a) && v41c_w8(&l->wo_b) &&
             v41c_w8(&l->sh_w1) && v41c_w8(&l->sh_w3) && v41c_w8(&l->sh_w2);
    if (ok && c->kv_source[i]) ok = v41c_wb(&l->comp_wkv) && (r <= 1 || v41c_wb(&l->comp_wgate)) && v41c_wb(&l->idx_wk);
    if (ok && c->index_source[i] && r > 0) ok = v41c_w8(&l->idx_wq_b) && v41c_wb(&l->idx_wproj);
    if (ok && l->eng_wkv.q) ok = v41c_w8(&l->eng_wkv) != NULL;
    return ok && v41c_layer_state(ch, m, i, why);
}
/* Everything of layer i off the device: the chain's tensors and buffers, and the device
 * copies of its matrices (their entries refused: the CPU multiplies them from now on). */
static void v41c_layer_free(V41Chain *ch, Model *m, int i) {
    Layer *l = &m->L[i];
    if (vkc_ready()) vkc_finish();
    coli_vk_tensor_free(ch->fna[i]); ch->fna[i] = NULL;
    coli_vk_tensor_free(ch->fnf[i]); ch->fnf[i] = NULL;
    VkcBuf **bs[] = {&ch->win[i], &ch->ring[i], &ch->ckv[i], &ch->ikey[i]};
    for (size_t k = 0; k < sizeof bs / sizeof *bs; k++) { vkc_free(*bs[k]); *bs[k] = NULL; }
    ch->ccap[i] = ch->kv_valid[i] = 0;
    const W8 *w8[] = {&l->wq_a, &l->wq_b, &l->wkv, &l->wo_a, &l->wo_b, &l->sh_w1, &l->sh_w3, &l->sh_w2, &l->idx_wq_b, &l->eng_wkv};
    const WB *wb[] = {&l->comp_wkv, &l->comp_wgate, &l->idx_wk, &l->idx_wproj};
    if (ch->d) {   /* the second device's own copies */
        for (size_t k = 0; k < sizeof w8 / sizeof *w8; k++) v41c_d2_forget(w8[k]->q);
        for (size_t k = 0; k < sizeof wb / sizeof *wb; k++) v41c_d2_forget(wb[k]->gx ? (const void *)wb[k]->g : (const void *)wb[k]->w);
        return;
    }
    for (size_t k = 0; k < sizeof w8 / sizeof *w8; k++) if (w8[k]->q) v41_vk_forget_range(w8[k]->q, (size_t)w8[k]->O * w8[k]->I);
    for (size_t k = 0; k < sizeof wb / sizeof *wb; k++) {
        if (wb[k]->w) v41_vk_forget_range(wb[k]->w, (size_t)wb[k]->O * wb[k]->I * 2);
        if (wb[k]->gx && wb[k]->g) v41_vk_forget_range(wb[k]->g, 1);   /* a GGUF's rows: the entry is keyed on their start */
    }
}
/* Layer i did not reach the device: it and the layers after it off the device (with the
 * trunk on the device only, their host copies read back), the chain cut before it. */
static void v41c_cut(V41Chain *ch, Model *m, int i, const char *why) {
    for (int k = i; k < ch->lo + ch->n; k++) v41c_layer_free(ch, m, k);
    if (ch->lo + ch->n > i) ch->n = i - ch->lo;
    if (ch->d) { vkc_fit_shrink("deepseek_v41 dev2", &g_v41c_fit2, i - ch->lo, why); return; }
    if (g_v41_dho) v41_dho_unplace(m, i);
    vkc_fit_shrink("deepseek_v41", &g_v41_fit, i, why);
}

/* The chain's struct, made once: by the device-only placement, which builds each of the
 * chain's layers whole as model_load reads it (v41c_build_layer), else by the setup. */
static V41Chain *v41c_alloc_dev(Model *m, int d) {
    if (v41c_of(d)) return v41c_of(d);
    Cfg *c = &m->c;
    int L = c->n_layers;
    V41Chain *ch = calloc(1, sizeof *ch);
    if (!ch) return NULL;
    ch->d = d; ch->lo = d ? g_v41_fit.n : 0;
    size_t **offs[] = {&ch->o_an, &ch->o_fn, &ch->o_qn, &ch->o_kn, &ch->o_sink, &ch->o_hca, &ch->o_hcf, &ch->o_cn, &ch->o_ikn,
                       &ch->o_eq, &ch->o_ek};
    for (size_t k = 0; k < sizeof offs / sizeof *offs; k++) if (!(*offs[k] = calloc(L, sizeof(size_t)))) return NULL;
    ch->fna = calloc(L, sizeof(void *)); ch->fnf = calloc(L, sizeof(void *));
    ch->win = calloc(L, sizeof(void *)); ch->ckv = calloc(L, sizeof(void *));
    ch->ikey = calloc(L, sizeof(void *)); ch->ring = calloc(L, sizeof(void *));
    ch->kv_valid = calloc(L, sizeof(int)); ch->ccap = calloc(L, sizeof(int)); ch->sli = malloc(L * sizeof(int));
    if (!ch->fna || !ch->fnf || !ch->win || !ch->ckv || !ch->ikey || !ch->ring || !ch->kv_valid || !ch->ccap || !ch->sli) return NULL;
    ch->n = d ? g_v41c_fit2.n : g_v41_fit.L > 0 ? g_v41_fit.n : L;
    ch->W = c->window; ch->K = c->index_topk > 0 ? c->index_topk : 0; ch->rmax = 1;
    for (int i = 0; i < L; i++) if (c->kv_source[i] && c->compress_ratio[i] > ch->rmax) ch->rmax = c->compress_ratio[i];
    ch->Wd = ch->W + v41c_rows();
    if (d) g_v41c2 = ch; else g_v41c = ch;
    return ch;
}
static V41Chain *v41c_alloc(Model *m) { return v41c_alloc_dev(m, 0); }
/* The device-only placement of layer i put its matrices up (model_load, v41_dho_place):
 * its state goes up too before its host pages are given back, so the layer reaches the
 * device whole or not at all and a failure reads nothing back. 0 with *why set. */
static int g_v41c_build;   /* the chain's layers are built in the placement (v41_dho_open) */
static int v41c_build_layer(Model *m, int i, const char **why) {
    V41Chain *ch = g_v41c;
    if (!g_v41c_build || !ch || i >= ch->n) return 1;
    return v41c_layer_state(ch, m, i, why);
}

/* Layer i did not reach the device (v41_dho_place, as model_load reads it): the chain cut
 * before it, whatever of it and of the layers after it is up freed. */
static void v41c_cut_layer(Model *m, int i, const char *why) {
    if (g_v41c) { v41c_cut(g_v41c, m, i, why); return; }
    if (g_v41_dho) v41_dho_unplace(m, i);
    vkc_fit_shrink("deepseek_v41", &g_v41_fit, i, why);
}
/* Before the layers are read, when the trunk lives on the device only: the chain's
 * pipelines and its struct, so the placement builds each of its layers whole. 0: it will
 * not (the setup says why later). */
static int v41c_prepare(Model *m) {
    if (!g_v41_dho || g_v41_fit.L < 1 || g_v41_fit.n < 1 || !v41c_decide(m) || v41c_unsupported(m)) return 0;
    if (!(g_v41c_inited = vkc_init()) || !(vkc_mla_ready() && vkc_mhc_ready() && vkc_dsv4_ready())) return 0;
    return g_v41c_build = v41c_alloc(m) != NULL;
}

/* d = 1: the second device's chain, its layers from g_v41_fit.n (device 1 current). */
static int v41c_setup_dev(Model *m, int d) {
    Cfg *c = &m->c;
    int L = c->n_layers, D = c->dim, H = c->hc_mult, nm = (2 + H) * H;
    const char *why = v41c_unsupported(m);
    if (why) { fprintf(stderr, "[VK] deepseek_v41 chain: %s; the CPU runs the layers\n", why); return 0; }
    if ((d ? g_v41c_fit2.n : g_v41_fit.L > 0 ? g_v41_fit.n : L) < 1) return 0;
    V41Chain *ch = v41c_alloc_dev(m, d);
    if (!ch) return 0;
    VkcFit *fit = d ? &g_v41c_fit2 : &g_v41_fit;
    const char *nmc = v41c_name(ch);
    int N = ch->n, lo = ch->lo;
    if (N < 1) return 0;
    /* the parameter arena, the chain's layers' */
    size_t n = 0;
    for (int i = lo; i < lo + N; i++) {
        ch->o_an[i] = n; n += D; ch->o_fn[i] = n; n += D;
        ch->o_qn[i] = n; n += c->q_lora; ch->o_kn[i] = n; n += c->head_dim;
        ch->o_sink[i] = n; n += c->n_heads;
        ch->o_hca[i] = n; n += 3 + nm; ch->o_hcf[i] = n; n += 3 + nm;
        if (c->kv_source[i]) { ch->o_cn[i] = n; n += c->head_dim; ch->o_ikn[i] = n; n += c->index_head_dim; }
        if (m->L[i].engram_index >= 0) { ch->o_eq[i] = n; n += (size_t)H * D; ch->o_ek[i] = n; n += (size_t)H * D; }
    }
    if (!(ch->prm = vkc_buf((n ? n : 1) * sizeof(float), VKC_DEV))) {
        v41c_cut(ch, m, lo, vkc_lost() ? "the device was lost" : "device memory for the parameters refused");
        vkc_fit_placed(nmc, fit);
        return 0;
    }
    /* the layers, each whole or the chain stops before it */
    for (int i = lo; i < lo + N; i++) {
        if (!v41c_layer_up(ch, m, i, &why)) { v41c_cut(ch, m, i, vkc_lost() ? "the device was lost" : why); break; }
        if (d || !g_v41_dho) vkc_fit_mark(fit, i - lo);   /* device only: noted as each layer was placed */
    }
    N = ch->n;
    for (int i = 0; i < L; i++) {               /* the split's tables: one per chain layer that makes compressed rows */
        ch->sli[i] = v41c_own(ch, i) && c->kv_source[i] && c->compress_ratio[i] > 0 ? ch->nsl++ : -1;
        if (ch->sli[i] >= 0 && (ch->rmin == 0 || c->compress_ratio[i] < ch->rmin)) ch->rmin = c->compress_ratio[i];
    }
    int ok = N > 0;
    float *a = ok ? calloc(n ? n : 1, sizeof(float)) : NULL;
    ok = ok && a;
    for (int i = lo; ok && i < lo + N; i++) {
        Layer *l = &m->L[i];
        memcpy(a + ch->o_an[i], l->attn_norm.w, D * sizeof(float));
        memcpy(a + ch->o_fn[i], l->ffn_norm.w, D * sizeof(float));
        memcpy(a + ch->o_qn[i], l->q_norm.w, c->q_lora * sizeof(float));
        memcpy(a + ch->o_kn[i], l->kv_norm.w, c->head_dim * sizeof(float));
        memcpy(a + ch->o_sink[i], l->attn_sink.w, c->n_heads * sizeof(float));
        memcpy(a + ch->o_hca[i], l->hc_attn_scale.w, 3 * sizeof(float));
        memcpy(a + ch->o_hca[i] + 3, l->hc_attn_base.w, nm * sizeof(float));
        memcpy(a + ch->o_hcf[i], l->hc_ffn_scale.w, 3 * sizeof(float));
        memcpy(a + ch->o_hcf[i] + 3, l->hc_ffn_base.w, nm * sizeof(float));
        if (c->kv_source[i]) {
            memcpy(a + ch->o_cn[i], l->comp_norm.w, c->head_dim * sizeof(float));
            memcpy(a + ch->o_ikn[i], l->idx_knorm.w, c->index_head_dim * sizeof(float));
        }
        if (l->engram_index >= 0) {
            memcpy(a + ch->o_eq[i], l->eng_q.w, (size_t)H * D * sizeof(float));
            memcpy(a + ch->o_ek[i], l->eng_k.w, (size_t)H * D * sizeof(float));
        }
    }
    ok = ok && vkc_begin() && vkc_write(ch->prm, 0, a, n * sizeof(float)) && vkc_submit(1);
    free(a);
    if (!ok) {
        if (N > 0) {
            if (!d) fprintf(stderr, "[VK] deepseek_v41 chain: the parameters did not reach the device; the CPU runs the layers\n");
            v41c_cut(ch, m, lo, vkc_lost() ? "the device was lost" : "the parameters did not reach it");
        }
        vkc_free(ch->prm); ch->prm = NULL;
        vkc_fit_placed(nmc, fit);
        return 0;
    }
    ch->ok = 1;
    int nsrc = 0, nidx = 0, neng = 0;
    for (int i = lo; i < lo + N; i++) { nsrc += c->kv_source[i]; nidx += c->index_source[i] && c->compress_ratio[i] > 0; neng += m->L[i].engram_index >= 0; }
    size_t bytes = 0, tensors = 0;
    coli_vk_mem_info_dev(d, &bytes, &tensors);
    if (d) fprintf(stderr, "[VK] deepseek_v41 chain: layers %d..%d on the second device (%d compressing, %d indexing, %d engram), "
                           "%d streams, %.1f MiB of parameters, %zu matrices (%.1f MiB) there\n", lo, lo + N - 1, nsrc, nidx, neng, H,
                   n * 4 / 1048576.0, tensors, bytes / 1048576.0);
    else fprintf(stderr, "[VK] deepseek_v41 chain: %d layers on the device (%d compressing, %d indexing, %d engram), %d streams, "
                         "%.1f MiB of parameters, %zu matrices (%.1f MiB) on the device\n", N, nsrc, nidx, neng, H, n * 4 / 1048576.0,
                 tensors, bytes / 1048576.0);
    vkc_fit_placed(nmc, fit);
    return 1;
}
static int v41c_setup(Model *m) { return v41c_setup_dev(m, 0); }
/* The device memory kept spare beside the chain's plans (the frames' staging, the driver's
 * own): 512 MiB, a quarter of a smaller budget (a capped test device). */
static size_t v41c_spare(void) {
    double used = 0, bud = 0;
    size_t s = (size_t)512 << 20;
    if (coli_vk_mem_budget(&used, &bud) && bud * 1e9 / 4 < (double)s) s = (size_t)(bud * 1e9 / 4);
    return s;
}
/* A forward's scratch as the driver's budget counts it: its device buffers (VKC_DEV) for a
 * chunk of `rows` rows at ctx positions, not the host-visible ones beside them. */
static long long v41c_dev_scratch(V41Chain *ch, Model *m, int rows, int ctx) {
    g_v41c_dev_only = 1; g_v41c_count = 0;
    v41c_scratch(ch, m, rows, ctx);
    long long b = g_v41c_count;
    g_v41c_count = -1; g_v41c_dev_only = 0;
    return b;
}
/* The rows a kv_source layer's mirrors (compressed rows, index keys) take for `rows` of
 * ratio r: powers of two up to 16384 positions' worth, then in steps of that, at most the
 * host's. Doubling past it left up to half of a long context's mirrors unused (0.4 GiB at
 * 65536 positions); a step re-uploads the mirror from the host's rows. */
static int v41c_cap(int rows, int r, int host) {
    int step = 16384 / (r > 0 ? r : 1), cap = 64;
    if (rows <= step) while (cap < rows) cap *= 2;
    else cap = (rows + step - 1) / step * step;
    return cap > host ? host : cap;
}
/* The smallest prompt chunk the plans keep whole mirrors beside before the split: the split
 * stages each row's cold rows in a submission of its own (vkc_kv_ds_stage) and takes its
 * chunks down to a window's (64 rows), seven times a prompt's time on a Radeon RX 6900 XT. */
#define V41C_MIN_ROWS 256

/* The compressed rows of the kv_source layers, whole or split: planned when the whole
 * mirrors would grow (and at the first forward); once split, the split stays. ctx: the
 * positions the forward reaches. The whole mirrors stay when they fit the device's free
 * memory beside what else the forward takes there: the index keys (always whole), a
 * prompt chunk's device scratch at V41C_MIN_ROWS rows (v41c_rows_free takes the chunk's
 * rows down to what is left), the tier's streaming slots not made yet, and v41c_spare. The
 * head's copy counts as room: a prompt gives it up first (v41c_head_room). Without the
 * accounting the mirrors grew at 65536 positions into memory the next chunk's scratch
 * took and the driver moved buffers out of VRAM (submissions of 20-30 ms took 200-570 ms
 * on a Radeon RX 6900 XT). One line says what it compared. 0 = the device refused the
 * split's rows. */
static size_t v41c_head_bytes(Model *m);
static int v41c_plan(V41Chain *ch, Model *m, int ctx, int prompt) {
    Cfg *c = &m->c;
    if (!ch->nsl || ch->ks.on) return 1;
    int L = c->n_layers, hd = c->head_dim, tcap = 1, grow = !ch->planned;
    size_t need = 0, held = 0, keys = 0;
    for (int i = 0; i < L; i++) {
        if (ch->sli[i] < 0) continue;
        int r = c->compress_ratio[i], host = c->max_positions / r, want = ctx / r > 0 ? ctx / r : 1, cap = ch->ccap[i];
        if (host > tcap) tcap = host;
        if (cap < want) { cap = v41c_cap(want, r, host); grow = 1; }
        keys += (size_t)cap * c->index_head_dim * sizeof(float);
        need += (size_t)cap * hd * sizeof(float);
        held += (size_t)ch->ccap[i] * ((size_t)hd + (size_t)c->index_head_dim) * sizeof(float);
    }
    if (!grow) return 1;
    ch->planned = 1;
    size_t scr = (size_t)v41c_dev_scratch(ch, m, V41C_MIN_ROWS, ctx), slots = vkt_stream_room(), spare = v41c_spare();
    size_t head = prompt ? v41c_head_bytes(m) : 0, avail = vkc_dev_avail(), beside = keys + scr + slots + spare;
    long long net = (long long)held + (long long)head - (long long)beside;
    long long left = (long long)avail + net - (long long)need;
    double G = 1073741824.0;
    fprintf(stderr, "[VK] %s chain: KV mirrors for %d positions: compressed rows %.2f GiB beside index keys %.2f, a "
                    "%d-row chunk's device scratch %.2f, the tier's slots to make %.2f, spare %.2f; free %.2f GiB "
                    "(+ %.2f the mirrors hold now, + %.2f the head's copy): %s\n", v41c_name(ch), ctx, need / G, keys / G,
            V41C_MIN_ROWS, scr / G, slots / G, spare / G, avail / G, held / G, head / G,
            left >= 0 ? "whole" : "past the free memory");
    /* past the free memory: the split's window of half the slots, the rest pinned by the
     * indexer's picks; the forward's chunks shrink to what the window takes (v41c_forward) */
    if (left >= 0 && !getenv("COLI_VK_KV_DEVICE_ROWS")) return 1;
    if (vkc_kv_plan_need(&ch->ks, v41c_name(ch), ch->nsl, (size_t)hd * sizeof(float), tcap, 1, 1, net, need) != 2) return 1;
    for (int i = 0; i < L; i++) {
        if (ch->sli[i] < 0) continue;
        vkc_free(ch->ckv[i]);
        if (!(ch->ckv[i] = vkc_buf((size_t)ch->ks.rows * hd * sizeof(float), VKC_DEV))) return 0;
    }
    return 1;
}

/* the compressed rows and index keys of a kv_source layer: room for `rows` rows (a CPU
 * layer of a partial chain: its index keys only, which a chain layer reads) */
static int v41c_cache(V41Chain *ch, Model *m, int i, int rows) {
    Cfg *c = &m->c;
    if (ch->ccap[i] >= rows) return 1;
    int r = c->compress_ratio[i], host = c->max_positions / (r > 0 ? r : 1), own = v41c_own(ch, i);
    int cap = v41c_cap(rows, r, host);
    if (cap < rows) return 0;
    if (own && !ch->ks.on) {   /* under the split the compressed rows keep their ks.rows */
        vkc_free(ch->ckv[i]);
        ch->ckv[i] = vkc_buf((size_t)cap * c->head_dim * sizeof(float), VKC_DEV);
    }
    vkc_free(ch->ikey[i]);
    ch->ikey[i] = vkc_buf((size_t)cap * c->index_head_dim * sizeof(float), VKC_DEV);
    ch->kv_valid[i] = 0; ch->ccap[i] = 0;
    if ((own && !ch->ckv[i]) || !ch->ikey[i]) return 0;
    ch->ccap[i] = cap;
    return 1;
}

/* Prompt rows per chunk (vkc_chunk_rows, decided at the first forward, after the tier
 * filled): the chain's scratch a row at the forward's context (the indexer's ranges, its
 * partial lists and block scores), the window ring's row, and the routed experts' outputs.
 * A later forward's longer context makes a row's scratch larger: its chunks keep the
 * first forward's bytes, and no buffer past what one binding addresses. */
static int v41c_chunk_rows(V41Chain *ch, Model *m, int ctx) {
    const Cfg *c = &m->c;
    int rows = v41c_rows();
    if (vkc_chunk_auto()) {
        g_v41c_count = 0; v41c_scratch(ch, m, 1, ctx); long long b1 = g_v41c_count;
        g_v41c_count = 0; v41c_scratch(ch, m, 2, ctx); long long b2 = g_v41c_count;
        g_v41c_count = -1;
        size_t row = (size_t)(b2 - b1) + (size_t)ch->n * c->head_dim * sizeof(float) +
                     (size_t)(2 * c->n_activated + 1) * c->dim * sizeof(float);
        /* The CPU expert path gathers one expert's rows and keeps its gate/up and
         * output beside the rank-order contribution buffer. */
        row += 2 * ((size_t)c->dim + c->moe_inter) * sizeof(float);
        if (ch->ks.on) row += (size_t)(ch->W + ch->K) * sizeof(int);
        if (!ch->row0) { ch->rows0 = vkc_chunk_rows(v41c_name(ch), row); ch->row0 = row; }
        double fit = (double)ch->rows0 * (double)ch->row0 / (double)row;
        rows = fit >= ch->rows0 ? ch->rows0 : fit < 1 ? 1 : (int)fit;
    }
    V41Idx x = v41c_idx(c, (size_t)ctx);
    size_t big = (size_t)x.rg, rng = vkc_ssbo_range() / sizeof(float), full = v41c_idx_full(&x, (size_t)ctx);
    if ((size_t)x.slots * c->index_topk > big) big = (size_t)x.slots * c->index_topk;
    if ((size_t)x.bmr > big) big = (size_t)x.bmr;
    if (rng > full && (size_t)rows > (rng - full) / big) rows = (rng - full) / big < 1 ? 1 : (int)((rng - full) / big);
    return rows;
}
/* The window rings for chunks of `rows`: W + rows rows each (a chunk never overwrites a
 * row one of its earlier queries reads); a ring that grows is mirrored again. */
static int v41c_grow_win(V41Chain *ch, Model *m, int rows) {
    if (ch->W + rows <= ch->Wd) return 1;
    const Cfg *c = &m->c;
    int Wd = ch->W + rows;
    for (int i = ch->lo; i < ch->lo + ch->n; i++) {
        vkc_free(ch->win[i]);
        if (!(ch->win[i] = vkc_buf((size_t)Wd * c->head_dim * sizeof(float), VKC_DEV))) return 0;
    }
    ch->Wd = Wd; ch->win_valid = 0;
    return 1;
}
static int v41c_scratch(V41Chain *ch, Model *m, int rows, int ctx) {
    Cfg *c = &m->c;
    int D = c->dim, H = c->hc_mult, HD = H * D, nm = (2 + H) * H, hr = 2 * H + H * H, nh = c->n_heads, hd = c->head_dim;
    int IH = c->index_n_heads > 0 ? c->index_n_heads : 1, ID = c->index_head_dim > 0 ? c->index_head_dim : 1;
    int ew = m->engram.active ? m->engram.cols * m->engram.head_dim : 1, T = c->n_spec_targets > 0 ? c->n_spec_targets : 1;
    size_t r = (size_t)rows;
    V41Idx x = v41c_idx(c, (size_t)ctx);
    size_t K = (size_t)(c->index_topk > 0 ? c->index_topk : 1);
    int ok = v41c_res(&ch->xs, r * HD, VKC_DEV) && v41c_res(&ch->xn, r * HD, VKC_DEV) && v41c_res(&ch->mix, r * nm, VKC_DEV) &&
             v41c_res(&ch->hpa, r * hr, VKC_DEV) && v41c_res(&ch->hpf, r * hr, VKC_DEV) && v41c_res(&ch->col, r * D, VKC_DEV) &&
             v41c_res(&ch->nrm, r * D, VKC_DEV) && v41c_res(&ch->qa, r * c->q_lora, VKC_DEV) && v41c_res(&ch->qr, r * c->q_lora, VKC_DEV) &&
             v41c_res(&ch->q, r * nh * hd, VKC_DEV) && v41c_res(&ch->kv, r * hd, VKC_DEV) && v41c_res(&ch->heads, r * nh * hd, VKC_DEV) &&
             v41c_res(&ch->grp, r * c->o_groups * c->o_lora, VKC_DEV) && v41c_res(&ch->br, r * D, VKC_DEV) &&
             v41c_res(&ch->craw, r * hd, VKC_DEV) && v41c_res(&ch->cscr, r * hd, VKC_DEV) &&
             v41c_res(&ch->iq, r * IH * ID, VKC_DEV) && v41c_res(&ch->ihw, r * IH, VKC_DEV) &&
             v41c_res(&ch->isc, (r - 1) * x.rg + v41c_idx_full(&x, (size_t)ctx), VKC_DEV) &&
             v41c_res(&ch->pv, r * x.slots * K, VKC_DEV) && v41c_res(&ch->pc, r * x.slots * K, VKC_DEV) &&
             v41c_res(&ch->bm, r * x.bmr, VKC_DEV) && v41c_res(&ch->blist, r * x.topb, VKC_DEV) &&
             v41c_res(&ch->list, r * (ch->W + ch->K), VKC_DEV) &&
             v41c_res(&ch->cs, (r + ch->rmax) * 2 * c->rope_dim, VKC_DEV) && v41c_res(&ch->erows, r * ew, VKC_DEV) &&
             v41c_res(&ch->ekv, r * (size_t)D * (H + 1), VKC_DEV) && v41c_res(&ch->gs, r * c->moe_inter, VKC_DEV) &&
             v41c_res(&ch->us, r * c->moe_inter, VKC_DEV) && v41c_res(&ch->hs, r * c->moe_inter, VKC_DEV) &&
             v41c_res(&ch->ds, r * D, VKC_DEV) && v41c_res(&ch->h2d, r * D, VKC_DOWN) && v41c_res(&ch->mh, r * T * D, VKC_DOWN) &&
             v41c_res(&ch->xd, r * HD, VKC_DOWN) && v41c_res(&ch->hpd, r * hr, VKC_DOWN) && v41c_res(&ch->routed, r * D, VKC_UP) &&
             v41c_res(&ch->rsc, r * c->n_routed, VKC_DOWN);
    if (ok && ch->ks.on) {     /* the split: a chunk's new compressed rows, the two parts of an attention */
        size_t nc = r / (size_t)ch->rmin + 2;
        if (g_v41c_count >= 0)
            g_v41c_count += (long long)((2 * r * hd * sizeof(float) + ch->rmin - 1) / ch->rmin);
        else ok = v41c_res(&ch->cnew, nc * hd, VKC_DEV) && v41c_res(&ch->cdn, nc * hd, VKC_DOWN);
    }
    if (!ok || g_v41c_count >= 0) return ok;   /* counting: the buffers only */
    if (ch->rows < rows) {
        float *hrt = realloc(ch->host_routed, r * D * sizeof(float));
        if (!hrt) return 0;
        ch->host_routed = hrt; ch->rows = rows;
    }
    return 1;
}

/* ---- the head on the device -------------------------------------------------------------
 * The head is vocab x dim in bf16 (1.32 GB on V4.1 Flash) and every decode step reads all
 * of it: on the host that is 0.1 s a token. Its device copy is vk_mul's entry. A prompt's
 * chunk rows were sized from the free device memory before the head went up there, so the
 * copy goes before a prompt whose scratch would not fit beside it (v41c_head_room), and a
 * prompt's scratch goes once the prompt is through (v41c_trim): the copy comes back for the
 * decode steps after it, and the next prompt keeps the room its chunk rows were sized for.
 * COLI_VK_DSV41_HEAD=0: the per-matrix path as before (vk_mul, up at the first multiply
 * when there is room, else the CPU for good). */
static int v41c_head_on(void) {   /* the head goes where the per-matrix path would put it */
    static int v = -1;
    if (v < 0) { const char *e = getenv("COLI_VK_DSV41_HEAD"); v = !(e && *e == '0'); }
    return v && coli_vk_dense() && !g_v41_partial;
}
static int g_v41c_head_retry;                 /* room may have come back: try the upload again */
static int g_v41c_head_tries;                 /* copies outside VRAM since the last prompt */
static int g_v41c_head_fresh;                 /* the copy is new: its first GEMV says where it is */
static unsigned long long g_v41c_head_parks, g_v41c_head_ups, g_v41c_heads, g_v41c_head_off;
/* COLI_VK_DSV41_HEAD_RETRY: copies that landed outside VRAM given up and made again after a
 * prompt before one is kept wherever it lands (0: never checked) */
static int v41c_head_retries(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("COLI_VK_DSV41_HEAD_RETRY"); v = e && *e ? atoi(e) : 4; if (v < 0) v = 0; }
    return v;
}
/* the head's device copy, its bytes (0: none) */
static size_t v41c_head_bytes(Model *m) {
    VkEntry *e = m->head.w ? vk_find(m->head.w, 11, m->head.O, m->head.I) : NULL;
    return v41c_head_on() && e && e->t ? (size_t)m->head.O * m->head.I * 2 : 0;
}
/* A prompt chunk's scratch (rows at ctx) that the free device memory does not hold beside
 * the head's copy: the copy goes, and the weight pool's spare block with it. The tier's
 * streaming slots count too: lent to residents after the last prompt (or not made yet),
 * their room looks free here, and the prompt's first streaming step makes them again; a
 * head kept on that room overcommitted VRAM, and a tier batch of the second 8192-row
 * prompt of a long one took 460-510 ms on a Radeon RX 6900 XT against 20 elsewhere. */
static int v41c_head_room(V41Chain *ch, Model *m, int rows, int ctx) {   /* 1: the copy stays */
    VkEntry *e = m->head.w ? vk_find(m->head.w, 11, m->head.O, m->head.I) : NULL;
    if (!v41c_head_on() || ch->d || !e || !e->t) return 0;
    long long need = v41c_dev_scratch(ch, m, rows, ctx);
    double used = 0, bud = 0, slots = (double)vkt_stream_room();
    if (coli_vk_mem_budget(&used, &bud) && (bud - used) * 1e9 >= (double)need + slots + (double)v41c_spare()) return 1;
    coli_vk_tensor_free(e->t); e->t = NULL;
    coli_vk_weights_trim();
    g_v41c_head_parks++;
    return 0;
}
/* Every buffer of a forward's scratch back to the driver (vkc_free waits for the frames
 * that read them); the next forward reserves its own again. */
static void v41c_scratch_free(V41Chain *ch) {
    VkcBuf **b[] = {&ch->xs, &ch->xn, &ch->mix, &ch->hpa, &ch->hpf, &ch->col, &ch->nrm, &ch->qa, &ch->qr, &ch->q, &ch->kv,
                    &ch->heads, &ch->grp, &ch->br, &ch->craw, &ch->cscr, &ch->iq, &ch->ihw, &ch->isc, &ch->pv, &ch->pc,
                    &ch->bm, &ch->blist,
                    &ch->list, &ch->cs, &ch->erows, &ch->ekv, &ch->gs, &ch->us, &ch->hs, &ch->ds, &ch->h2d, &ch->mh,
                    &ch->xd, &ch->hpd, &ch->routed, &ch->pull, &ch->cmd, &ch->ld, &ch->cnew, &ch->cdn, &ch->hx, &ch->lg,
                    &ch->rsc, &ch->dsd};
    for (size_t k = 0; k < sizeof b / sizeof *b; k++) { vkc_free(*b[k]); *b[k] = NULL; }
}
/* A prompt's scratch back to the driver once the prompt is through (a decode step's is a few
 * MB and is reserved again at its forward): the head's copy takes that room until the next
 * prompt needs it. */
static void v41c_trim(V41Chain *ch) {
    if (!v41c_head_on() || ch->d) return;
    v41c_scratch_free(ch);
    g_v41c_head_retry = 1; g_v41c_head_tries = 0;
}
/* A prompt chunk's rows (at most `rows`) whose scratch the free device memory holds now,
 * beside the tier's streaming slots not made yet and v41c_spare, the old scratch given back
 * first. A driver hands out memory past its budget from system memory, read over PCIe,
 * so a refusal does not come: the caches that grow with the context (the index keys and
 * compressed rows, doubled at each power of two) come out of the chunk's rows instead. */
static int v41c_rows_free(V41Chain *ch, Model *m, int rows, int ctx) {
    double used = 0, bud = 0;
    v41c_scratch_free(ch);
    if (!coli_vk_mem_budget(&used, &bud)) return rows;
    long long b1 = v41c_dev_scratch(ch, m, 1, ctx), b2 = v41c_dev_scratch(ch, m, 2, ctx);
    double per = (double)(b2 - b1), base = (double)(b1 - (b2 - b1)), slots = (double)vkt_stream_room();
    double spare = (double)v41c_spare(), room = (bud - used) * 1e9 - slots - spare - base;
    double fit = per > 0 ? room / per : rows;
    int got = fit >= rows ? rows : fit < 1 ? 1 : (int)fit;
    if (got < rows)
        fprintf(stderr, "[VK] %s chain: a chunk at %d positions: %.2f of the driver's %.2f GiB in use, the tier's slots to "
                        "make %.2f, spare %.2f, the scratch %.2f + %.3f a row: %d rows, not %d\n", v41c_name(ch), ctx,
                used * 1e9 / 1073741824.0, bud * 1e9 / 1073741824.0, slots / 1073741824.0, spare / 1073741824.0,
                base / 1073741824.0, per / 1073741824.0, got, rows);
    return got;
}
/* What the device holds after a prompt, as the driver counts it against its budget, and the
 * chain's share: the KV mirrors (window rings, compressed rows, index keys, the compressor's
 * groups), the prompt's scratch and the head's copy. */
static void v41c_mem_report(V41Chain *ch, Model *m, int E) {
    const Cfg *c = &m->c;
    double used = 0, bud = 0, G = 1073741824.0;
    size_t rows = 0, keys = 0, other = 0;
    for (int i = 0; i < c->n_layers; i++) {
        rows += vkc_bytes(ch->ckv[i]); keys += vkc_bytes(ch->ikey[i]);
        other += vkc_bytes(ch->win[i]) + vkc_bytes(ch->ring[i]);
    }
    VkcStats st; vkc_stats(&st);
    size_t kv = rows + keys + other, held = st.dev_bytes;
    fprintf(stderr, "[VK] %s chain: device memory at %d positions: ", v41c_name(ch), E);
    if (coli_vk_mem_budget(&used, &bud)) fprintf(stderr, "%.2f of the driver's %.2f GiB in use; ", used * 1e9 / G, bud * 1e9 / G);
    fprintf(stderr, "the chain's buffers %.2f GiB (KV mirrors %.2f: compressed rows %.2f%s, index keys %.2f, rings %.2f; "
                    "scratch and frames %.2f), the head %.2f GiB, the tier's slots to make %.2f GiB\n",
            held / G, kv / G, rows / G, ch->ks.on ? " (split)" : "", keys / G, other / G,
            (held > kv ? held - kv : 0) / G, v41c_head_bytes(m) / G, vkt_stream_room() / G);
}
/* The head for `rows` normed final rows x (packed) into logits on the device: chain_gemv's
 * bf16 rows, a GEMV whatever the rows (a verify's rows get a decode step's bits). 0: not
 * taken, the caller multiplies them as before. */
static int v41c_head(Model *m, const float *x, int rows, float *logits) {
    V41Chain *ch = g_v41c;
    if (!v41c_head_on() || !g_vk_chain || !ch || !ch->ok || ch->failed || rows < 1 || rows > 16 || vkc_lost() ||
        !m->head.w || g_trace) return 0;
    const Cfg *c = &m->c;
    VkEntry *e = vk_entry(m->head.w, 11, m->head.O, m->head.I);
    if (!e) return 0;
    if (!e->t) {
        if (e->refused && !g_v41c_head_retry) return 0;
        g_v41c_head_retry = 0;
        v41_dho_host(m->head.w);
        double hb0 = (double)m->head.O * m->head.I * 2, u0 = 0, b0 = 0, u1 = 0, b1 = 0;
        int have = hb0 >= 256e6 && !coli_vk_device_shares_ram() && g_v41c_head_tries < v41c_head_retries() &&
                   coli_vk_mem_budget(&u0, &b0);
        /* only into free memory and 256 MiB: past the driver's budget the copy, or what it
         * displaced, would be read over PCIe (the CPU keeps the head until the next prompt).
         * The head comes before the residents the tier's streaming slots were lent to (the
         * head is read whole every decode step, 0.1 s a token on the CPU): when both do not
         * fit, the lending is taken back (vkt_stream_unlend). */
        double fu = 0, fb = 0;
        if (hb0 >= 256e6 && !coli_vk_device_shares_ram() && coli_vk_mem_budget(&fu, &fb)) {
            double fr = (fb - fu) * 1e9, keep = hb0 + (double)((size_t)256 << 20);
            if (fr < keep + (double)vkt_stream_room()) vkt_stream_unlend();
            if (fr < keep) { e->refused = 1; return 0; }
        }
        e->refused = !coli_vk_tensor_ensure(&e->t, m->head.w, NULL, 11, m->head.I, m->head.O, 0);
        if (e->refused) return 0;
        g_v41c_head_ups++;
        /* The device's free memory falls by the copy's size when the copy is in VRAM. Made just
         * after a long prompt's scratch went back (the kernel takes freed memory back a little
         * later), a copy can land in system memory, read over PCIe for the run: the head took 92
         * ms a token after a 2358-row prompt, 3 ms after a 250-row one. That copy goes, and the
         * next forward makes it again. */
        double fell = have && coli_vk_mem_budget(&u1, &b1) ? ((b0 - u0) - (b1 - u1)) * 1e9 : -1.0;
        if (have && fell >= 0.0 && fell < 0.5 * hb0) {
            coli_vk_tensor_free(e->t); e->t = NULL;
            coli_vk_weights_trim();
            g_v41c_head_tries++; g_v41c_head_off++; g_v41c_head_retry = 1;
            return 0;
        }
        g_v41c_head_fresh = 1;
    }
    if (!vkc_reserve(&ch->hx, (size_t)rows * c->dim * sizeof(float), VKC_DEV) ||
        !vkc_reserve(&ch->lg, (size_t)rows * c->vocab * sizeof(float), VKC_DOWN)) return 0;
    vkc_gemm_rows(0);
    double t0 = now_s();
    int ok = vkc_begin() && vkc_write(ch->hx, 0, x, (size_t)rows * c->dim * sizeof(float)) &&
             vkc_matmul(e->t, ch->hx, 0, ch->lg, 0, rows) && vkc_submit(1);
    vkc_gemm_rows(-1);
    if (!ok) {   /* the CPU multiplies them; a lost device ends the chain at the next forward */
        if (vkc_lost()) fprintf(stderr, "[VK] deepseek_v41 chain: the device was lost at the head; the CPU runs it, "
                                        "and every layer from the next forward on\n");
        else vkc_finish();
        return 0;
    }
    memcpy(logits, vkc_ptr(ch->lg), (size_t)rows * c->vocab * sizeof(float));
    g_v41c_heads++;
    /* The same check by its speed, where the budget did not tell: a discrete card reads its
     * VRAM at 200 GB/s and more, system memory over PCIe at 30 GB/s at most. */
    double hb = (double)m->head.O * m->head.I * 2, dt = now_s() - t0;
    if (g_v41c_head_fresh && hb >= 256e6 && !coli_vk_device_shares_ram() && g_v41c_head_tries < v41c_head_retries() &&
        hb / dt < 30e9) {
        coli_vk_tensor_free(e->t); e->t = NULL;
        coli_vk_weights_trim();
        g_v41c_head_tries++; g_v41c_head_off++; g_v41c_head_retry = 1;
    }
    g_v41c_head_fresh = 0;
    return 1;
}

/* ---- one layer's pieces ----------------------------------------------------------------- */
static int v41c_norm(const V41Chain *ch, VkcBuf *x, size_t xo, int xrow, size_t wo, VkcBuf *y, size_t yo, int yrow, int rows, int D, float eps) {
    VkcNorm p = {rows, D, 1, (int)xo, xrow, D, (int)yo, yrow, D, (int)wo, 0, 0, eps, 1.f};
    return vkc_norm(x, ch->prm, y, &p);
}
/* mHC's entry for a site: the mix, the split into hp, the collapse with `prev`'s pre, the norm into nrm */
static int v41c_pre(V41Chain *ch, Model *m, ColiVkTensor *fn, size_t hco, VkcBuf *hp, VkcBuf *prev, size_t lno, int n) {
    Cfg *c = &m->c; int H = c->hc_mult, D = c->dim, HD = H * D, nm = (2 + H) * H, hr = 2 * H + H * H;
    VkcMhc sp = {n, H, D, c->hc_iters, 0, HD, 0, nm, 0, hr, 0, D, (int)hco, 0, c->norm_eps, c->hc_eps, 0.f};
    VkcMhc co = sp;
    return vkc_matmul(fn, ch->xs, 0, ch->mix, 0, n) && vkc_mhc(VKC_MHC_SPLIT, ch->xs, ch->mix, hp, ch->prm, NULL, &sp) &&
           vkc_mhc_norm(ch->xs, prev, ch->prm, ch->col, ch->nrm, &co, (int)lno, c->norm_eps);
}
/* mHC's exit: xn = comb(xs) + post * br, then the two swap. ffn: the branch is the routed sum
 * from the host plus the shared expert (vkc_mhc_post2: through br, or added in the write back) */
static int v41c_post(V41Chain *ch, Model *m, VkcBuf *hp, int n, int ffn) {
    Cfg *c = &m->c; int H = c->hc_mult, D = c->dim, HD = H * D, hr = 2 * H + H * H;
    VkcMhc po = {n, H, D, c->hc_iters, 0, HD, 0, D, 0, hr, 0, HD, 0, 0, c->norm_eps, c->hc_eps, 0.f};
    if (!(ffn ? vkc_mhc_post2(ch->xs, ch->routed, ch->ds, ch->br, hp, ch->xn, &po)
              : vkc_mhc(VKC_MHC_POST, ch->xs, ch->br, hp, NULL, ch->xn, &po))) return 0;
    VkcBuf *t = ch->xs; ch->xs = ch->xn; ch->xn = t;
    return 1;
}
/* The router in the layer's frame, its scores down beside the FFN input: moe_run_at reads
 * them instead of running its own GEMV, a device round trip a layer with COLI_VK_DENSE.
 * Where the per-matrix path would put the router on the device (COLI_VK_DENSE, a whole
 * chain); COLI_VK_DSV41_ROUTER=0: the host's as before. */
static ColiVkTensor *v41c_router(Model *m, int i) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_VK_DSV41_ROUTER"); on = !(e && *e == '0'); }
    return on && coli_vk_dense() && !g_v41_partial ? v41c_wb(&m->L[i].gate_w) : NULL;
}
/* The lookahead of a decode step (V41_LOOKAHEAD, forward_full's pre-attention guess): the
 * router over the streams before the attention, collapsed with the attention site's own
 * pre and normed as the FFN site will, in a frame of its own that ends here (*serial) and
 * a new frame opened for the attention. The host reads the guess while the attention's
 * frame runs and streams its experts from disk meanwhile (v41c_look_take). 1 taken, 0 not
 * (no device copy of the router, no room: the frame goes on as before), -1 failed. With
 * merge (V41_CHAIN_MERGE) the frame goes on past a mark instead (*serial its handle): 2. */
static int v41c_look(V41Chain *ch, Model *m, int i, int merge, unsigned long long *serial) {
    Cfg *c = &m->c;
    int H = c->hc_mult, D = c->dim, HD = H * D, nm = (2 + H) * H, hr = 2 * H + H * H;
    ColiVkTensor *g = v41c_wb(&m->L[i].gate_w);
    if (!g || !v41c_res(&ch->lac, D, VKC_DEV) || !v41c_res(&ch->lan, D, VKC_DEV) ||
        !v41c_res(&ch->lsc, c->n_routed, VKC_DOWN)) return 0;
    /* V41_LOOKAHEAD_DEPTH: the chain's layers after it that have their router and scores' room here */
    int nd = 0;
    while (nd < m->es.look_depth && i + nd + 1 < ch->lo + ch->n && i + nd + 1 < V41_MAX_LAYERS &&
           v41c_wb(&m->L[i + nd + 1].gate_w) && v41c_res(&ch->lsd[nd], c->n_routed, VKC_DOWN)) nd++;
    ch->lnd = nd;
    VkcMhc co = {1, H, D, c->hc_iters, 0, HD, 0, nm, 0, hr, 0, D, 0, 0, c->norm_eps, c->hc_eps, 0.f};
    if (!vkc_mhc_norm(ch->xs, ch->hpa, ch->prm, ch->lac, ch->lan, &co, (int)ch->o_fn[i], c->norm_eps) ||
        !vkc_matmul(g, ch->lan, 0, ch->lsc, 0, 1)) return -1;
    /* the same collapse through each of those layers' FFN norm and router, in this frame: no submission more */
    for (int j = 1; j <= nd; j++)
        if (!v41c_norm(ch, ch->lac, 0, D, ch->o_fn[i + j], ch->lan, 0, D, 1, D, c->norm_eps) ||
            !vkc_matmul(v41c_wb(&m->L[i + j].gate_w), ch->lan, 0, ch->lsd[j - 1], 0, 1)) return -1;
    if (merge && (*serial = vkc_mark())) return 2;
    if (!vkc_submit(0)) return -1;
    *serial = vkc_serial();
    return vkc_begin() ? 1 : -1;
}
/* The guess once its frame is through: layer i's experts as moe_gate picks them, the first
 * V41_LOOKAHEAD_K of them read ahead (V41_LOOKAHEAD_PROBE alone only counts the hits). */
static int v41c_look_take(V41Chain *ch, Model *m, int i, int lk, unsigned long long serial) {
    Cfg *c = &m->c;
    if (!(lk == 2 ? vkc_mark_wait(serial) : vkc_wait_serial(serial))) return 0;
    float *scores = xmalloc((size_t)c->n_routed * sizeof(float), "lookahead scores"), w[MOE_TOPK_MAX];
    memcpy(scores, vkc_ptr(ch->lsc), (size_t)c->n_routed * sizeof(float));
    moe_gate(m, &m->L[i], c->n_routed, c->n_activated, scores, g_lookahead[i], w);
    g_lookahead_valid[i] = 1;
    if (v41_lookahead()) lookahead_read(m, i);
    for (int j = 1; j <= ch->lnd; j++) {
        memcpy(scores, vkc_ptr(ch->lsd[j - 1]), (size_t)c->n_routed * sizeof(float));
        lookahead_deep(m, i + j, j, scores);
    }
    free(scores);
    return 1;
}
/* RoPE on interleaved pairs from this chunk's tables (ch->cs): nseg segments, per_row a row */
static int v41c_rope(V41Chain *ch, Model *m, VkcBuf *x, int nseg, int per_row, int x_off, int x_row, int x_seg,
                     int cs_off, int cs_row, int inverse) {
    VkcDsRope p = {nseg, per_row, m->c.rope_dim, x_off, x_row, x_seg, cs_off, cs_row, inverse, 0};
    return vkc_dsv4_rope(x, ch->cs, &p);
}

/* The forward being recorded: positions, its rows, and where its pieces go. */
typedef struct {
    int start, n, pb, nr, spec;
    int csB;              /* the compress table's offset in ch->cs: its row 0 is position pb - rmax + 1 */
    int *keyl;            /* per index source layer and row: whose index keys it scores (spec: per row) */
    size_t *praw;         /* per layer: where a speculative step's raw compressor rows go in ch->pull */
    int merge;            /* a decode step with a frame a layer (V41_CHAIN_MERGE, v41c_merged) */
} V41Fwd;

/* COLI_VK_MQATTN=1: a prompt chunk's sparse attention (8 rows or more, not a verify's) on
 * chain_mqattn.comp (vkc_mqa_attn) instead of chain_dsattn.comp. chain_dsattn spends one
 * multiply-add per float a lane reads from shared memory (2.4 TFLOPS on an RX 6900 XT);
 * the tiled form took Hy4-flash's prompt attention from 17.9 to 6.5 s at 10.6k tokens. Off
 * unless set: not measured on this engine yet, and its sums run in another order, so a
 * prompt's low bits differ from chain_dsattn's (the same model). Steps below 8 rows keep
 * chain_dsattn: a decode step's 64 heads would fill 2 workgroups instead of 32, and its bits
 * stay as they are. The split KV mirror keeps chain_dsattn too (its block slots and staged
 * cold rows are that shader's mode 1). */
static int v41c_mqattn_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_VK_MQATTN"); on = e && *e == '1'; }
    return on;
}

/* attention_run for nr rows on the device: the projections, the window ring, the
 * compressor, the indexer, the sparse attention and the output projection, into ch->br */
static int v41c_attention(V41Chain *ch, Model *m, int i, const V41Fwd *f) {
    Cfg *c = &m->c; Layer *l = &m->L[i];
    int hd = c->head_dim, nh = c->n_heads, rd = c->rope_dim, QL = c->q_lora, r = c->compress_ratio[i];
    int nr = f->nr, pb = f->pb, qrow = nh * hd, LR = ch->W + ch->K;
    int tcs = r > 0 ? f->csB + (ch->rmax - 1) * rd : 0;            /* rope_for(layer): the row of position pb */
    int ok = vkc_matmul(v41c_w8(&l->wq_a), ch->nrm, 0, ch->qa, 0, nr) &&
             v41c_norm(ch, ch->qa, 0, QL, ch->o_qn[i], ch->qr, 0, QL, nr, QL, c->norm_eps) &&
             vkc_matmul(v41c_w8(&l->wq_b), ch->qr, 0, ch->q, 0, nr) &&
             vkc_matmul(v41c_w8(&l->wkv), ch->nrm, 0, ch->kv, 0, nr) &&
             v41c_norm(ch, ch->kv, 0, hd, ch->o_kn[i], ch->kv, 0, hd, nr, hd, c->norm_eps) &&
             v41c_rope(ch, m, ch->q, nr * nh, nh, hd - rd, qrow, hd, tcs, rd, 0) &&
             v41c_rope(ch, m, ch->kv, nr, 1, hd - rd, hd, 0, tcs, rd, 0);
    if (!ok) return 0;
    VkcRegion *rg = malloc((size_t)nr * sizeof *rg);   /* the new rows into the window ring */
    if (!rg) return 0;
    for (int s = 0; s < nr; s++) rg[s] = (VkcRegion){(size_t)((pb + s) % ch->Wd) * hd, (size_t)s * hd, (size_t)hd};
    ok = vkc_copy_regions(ch->win[i], ch->kv, rg, nr);
    free(rg);
    if (ok && r > 0 && c->kv_source[i]) {                           /* the compressor, its latents, the index keys */
        int g0 = pb / r, np = (pb + nr) / r - g0, ihd = c->index_head_dim, sp = ch->ks.on;
        VkcBuf *cb = sp ? ch->cnew : ch->ckv[i];                     /* the split: the new rows through a scratch */
        size_t co = sp ? 0 : (size_t)g0 * hd;
        ok = vkc_matmul(v41c_wb(&l->comp_wkv), ch->nrm, 0, ch->craw, 0, nr);
        if (ok && r == 1) ok = v41c_norm(ch, ch->craw, 0, hd, ch->o_cn[i], cb, co, hd, nr, hd, c->norm_eps);
        else if (ok) {
            VkcDsComp cp = {nr, pb, r, hd, hd, 0, 0, hd, 0, hd, -1, sp ? -g0 * hd : 0, hd, 0};
            ok = vkc_matmul(v41c_wb(&l->comp_wgate), ch->nrm, 0, ch->cscr, 0, nr) &&
                 vkc_dsv4_compress(ch->craw, ch->cscr, ch->ring[i], NULL, cb, &cp) &&
                 (np == 0 || v41c_norm(ch, cb, co, hd, ch->o_cn[i], cb, co, hd, np, hd, c->norm_eps));
            if (ok && f->spec && f->praw)                           /* a verify's raw rows, for its undo rows */
                ok = vkc_copy(ch->pull, f->praw[i], ch->craw, 0, (size_t)nr * hd) &&
                     vkc_copy(ch->pull, f->praw[i] + (size_t)nr * hd, ch->cscr, 0, (size_t)nr * hd);
        }
        if (ok && np > 0) {
            int bc = f->csB + (g0 * r - (pb - ch->rmax + 1)) * rd;   /* a latent rotates at its group's first position */
            ok = vkc_matmul(v41c_wb(&l->idx_wk), cb, co, ch->ikey[i], (size_t)g0 * ihd, np) &&
                 v41c_norm(ch, ch->ikey[i], (size_t)g0 * ihd, ihd, ch->o_ikn[i], ch->ikey[i], (size_t)g0 * ihd, ihd, np, ihd, c->norm_eps) &&
                 v41c_rope(ch, m, ch->ikey[i], np, 1, g0 * ihd + ihd - rd, ihd, 0, bc, r * rd, 0) &&
                 v41c_rope(ch, m, cb, np, 1, (int)co + hd - rd, hd, 0, bc, r * rd, 0);
            if (ok && sp) {   /* into their slots, and down for the host's ckv once the frame is through */
                VkcKvPart pt = {1, hd, l->ckv, 0, ch->ckv[i], 0, 0};
                ok = vkc_kv_store(&ch->ks, ch->sli[i], &pt, cb, 0, (size_t)hd, 0, g0, np) &&
                     vkc_copy(ch->cdn, 0, cb, 0, (size_t)np * hd);
                vkc_kv_done(&ch->ks, ch->sli[i], g0 + np);
            }
        }
    }
    if (ok && r > 0 && c->index_source[i]) {                        /* the indexer: this layer's selection */
        /* Its scores in passes of whole ranges as the scratch takes them (v41c_idx), each
         * range's best into its partial list, the lists merged into the row's: no frame and
         * no buffer grows with the context. The candidate source's block scores pick its
         * block lists, through which the layers after it score their candidates alone. */
        int IH = c->index_n_heads, ID = c->index_head_dim, width = (pb + nr) / r, cs = c->candidate_source, K = ch->K;
        V41Idx x = v41c_idx(c, (size_t)f->start + (size_t)f->n);
        int src = x.topb > 0 && cs == i, masked = x.topb > 0 && cs < i, nb = (width + x.blk - 1) / x.blk;
        int vw = masked ? (x.topb < nb ? x.topb : nb) * x.blk : width, G = (vw + x.rg - 1) / x.rg;
        size_t cap = vkc_bytes(ch->isc) / sizeof(float) / (size_t)nr / (size_t)x.rg;
        int C = (int)((cap > 0 ? cap : 1) * (size_t)x.rg);
        float wscale = (1.0f / sqrtf((float)ID)) * (1.0f / sqrtf((float)IH));
        ok = vkc_matmul(v41c_w8(&l->idx_wq_b), ch->qr, 0, ch->iq, 0, nr) &&
             v41c_rope(ch, m, ch->iq, nr * IH, IH, ID - rd, IH * ID, ID, tcs, rd, 0) &&
             vkc_matmul(v41c_wb(&l->idx_wproj), ch->nrm, 0, ch->ihw, 0, nr);
        const int *kl = f->keyl + (size_t)i * f->n + (pb - f->start);
        int same = 1;
        for (int s = 1; s < nr; s++) same &= kl[s] == kl[0];
        for (int t0 = 0; ok && t0 < vw; t0 += C) {
            int cw = vw - t0 < C ? vw - t0 : C;
            for (int s = 0; ok && s < nr; s += same ? nr : 1) {
                VkcDsScore sp = {same ? nr : 1, pb + s, r, IH, ID, t0 + cw, s * IH * ID, IH * ID, s * IH, IH, 0, ID,
                                 masked ? x.topb : 0, C, wscale, s * C, s * x.topb, t0, masked ? x.blk : 0};
                ok = vkc_dsv4_score(ch->iq, ch->ihw, ch->ikey[kl[s]], ch->blist, ch->isc, &sp);
            }
            if (ok && src) {
                VkcDsBlockMax bp = {nr, pb, r, width, x.blk, t0, cw, 0, C, 0, x.bmr};
                ok = vkc_dsv4_blockmax(ch->isc, ch->bm, &bp);
            }
            VkcDsPart pp = {nr, t0, cw, x.rg, K, 0, C, 0, G * K, 0, x.topb, masked ? x.blk : 0};
            ok = ok && vkc_dsv4_topk_part(ch->isc, ch->blist, ch->pv, ch->pc, &pp);
        }
        if (ok && G > 0) {
            VkcDsMerge mp = {nr, G, K, 0, G * K, ch->W, LR, ch->Wd};
            ok = vkc_dsv4_topk_merge(ch->pv, ch->pc, ch->list, &mp);
        } else if (ok) {                                            /* nothing to score yet: every slot -1 */
            VkcDsTopk tp = {nr, 0, K, 0, ch->W, LR, ch->Wd, 0, 0};
            ok = vkc_dsv4_topk(ch->isc, ch->list, &tp);
        }
        if (ok && src) {                                            /* the blocks the layers after it read */
            VkcDsTopk tp = {nr, nb, x.topb, x.bmr, 0, x.topb, 0, 0, 0};
            ok = vkc_dsv4_topk(ch->bm, ch->blist, &tp);
        }
    }
    if (!ok) return 0;
    VkcDsAttn a = {nr, nh, hd, ch->W + (r > 0 ? ch->K : 0), 0, LR, ch->Wd, 0, 0, 0, qrow, 0, qrow, (int)ch->o_sink[i], 0,
                   1.0f / sqrtf((float)hd)};
    int og = c->o_groups, ol = c->o_lora, pg = qrow / og;
    VkcHgemv g = {0, nr, og, ol, ol, 0, 0, qrow, pg, 0, og * ol, ol, 0, 0, 0};
    if (ch->ks.on && r > 0) {   /* stage selected cold rows, preserving the original sparse attention order */
        int own = c->index_owner[i], li = ch->sli[own];
        VkcKvPart pt = {1, hd, m->L[own].ckv, 0, ch->ckv[own], 0, 0};
        VkcKvDs d = {&ch->ks, li, ch->q, ch->win[i], ch->ckv[own], ch->prm, ch->list, ch->heads, nr, nh, hd, a.cnt, 0, LR,
                     ch->Wd, 0, 0, qrow, (int)ch->o_sink[i], 0, 0, qrow, (pb + nr) / r, a.scale, m->L[own].ckv};
        /* the blocks pinned since the chunk began, and the table, before this read */
        ok = vkc_kv_push(&ch->ks, li, &pt, 1, ch->ks.t[li].valid) && vkc_kv_ds(&d);
    } else {
        VkcBuf *cmp = r > 0 ? ch->ckv[c->index_owner[i]] : NULL;
        ok = (v41c_mqattn_on() && nr >= 8 && !f->spec &&
              vkc_mqa_attn(ch->q, ch->win[i], cmp, ch->list, ch->prm, ch->heads, &a)) ||
             vkc_dsv4_attn(ch->q, ch->win[i], cmp, ch->list, ch->prm, ch->heads, &a);
    }
    return ok &&
           v41c_rope(ch, m, ch->heads, nr * nh, nh, hd - rd, qrow, hd, tcs, rd, 1) &&
           vkc_mla_hgemm(v41c_w8h(&l->wo_a), ch->heads, ch->grp, NULL, &g) &&
           vkc_matmul(v41c_w8(&l->wo_b), ch->grp, 0, ch->br, 0, nr);
}

/* the shared expert: silu(min(w1 x, lim)) * clamp(w3 x, +-lim), then w2 (swiglu_into) */
static int v41c_shared(V41Chain *ch, Model *m, Layer *l, int nr) {
    Cfg *c = &m->c; int I = c->moe_inter;
    VkcMhc sw = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, nr * I, 0.f, 0.f, c->swiglu_limit > 0.0f ? c->swiglu_limit : INFINITY};
    return vkc_matmul(v41c_w8(&l->sh_w1), ch->nrm, 0, ch->gs, 0, nr) && vkc_matmul(v41c_w8(&l->sh_w3), ch->nrm, 0, ch->us, 0, nr) &&
           vkc_mhc(VKC_SWIGLU_CLAMP, ch->gs, ch->us, NULL, NULL, ch->hs, &sw) &&
           vkc_matmul(v41c_w8(&l->sh_w2), ch->hs, 0, ch->ds, 0, nr);
}
/* engram_run on the device: the host's n-gram rows, eng_wkv, the gate into each stream */
static int v41c_engram(V41Chain *ch, Model *m, int i, int nr, int pb, float *rows) {
    Cfg *c = &m->c; Engram *e = &m->engram; Layer *l = &m->L[i];
    int table = l->engram_index, width = e->cols * e->head_dim, H = c->hc_mult, D = c->dim;
    int64_t ids[V41_MAX_NGRAM * V41_MAX_EHEADS];
    double t0 = now_s();
    const int pw = pp_in(PP_ENGRAM);
    if (v41_engram_batch()) engram_warm_batch(e, table, pb, nr, v41_engram_batch());   /* V41_ENGRAM_BATCH */
    for (int r = 0; r < nr; r++) {
        engram_hash(e, table, pb + r, ids);
        for (int col = 0; col < e->cols; col++)
            memcpy(rows + (size_t)r * width + (size_t)col * e->head_dim, engram_row(&e->table[table], ids[col], e->head_dim),
                   (size_t)e->head_dim * sizeof(float));
    }
    m->t_engram += now_s() - t0;
    pp_out(pw);
    VkcDsEngram p = {nr, H, D, 0, D * (H + 1), 0, H * D, (int)ch->o_eq[i], (int)ch->o_ek[i], c->norm_eps};
    return vkc_write(ch->erows, 0, rows, (size_t)nr * width * sizeof(float)) &&
           vkc_matmul(v41c_w8(&l->eng_wkv), ch->erows, 0, ch->ekv, 0, nr) && vkc_dsv4_engram(ch->ekv, ch->prm, ch->xs, &p);
}

/* ---- a forward's pieces, run chunk by chunk or layer by layer ----------------------------- */
/* The layer a chunk of nr rows at c0 of the forward's n stops before: a chunk all before the
 * prompt's tail stops after the cross-layer source (v41_prefill_tail), the layers after it
 * run on the tail only (a second device's segment: none of it). */
static int v41c_top(const Model *m, const V41Chain *ch, int c0, int nr, int n) {
    int lo = ch->lo, hi = lo + ch->n;
    if (m->ptail_rows > 0 && m->ptail_after < hi - 1 && c0 + nr <= n - m->ptail_rows)
        return m->ptail_after + 1 > lo ? m->ptail_after + 1 : lo;
    return hi;
}
/* The chunk f->pb, f->nr rows: its RoPE rows (the CPU's own tables), window ones at 0 and
 * compress ones at csB from position pb - rmax + 1; the window half of each row's list
 * (window_idxs): the positions of the last `window` the row reaches, oldest first, as device
 * ring rows; -1 where the CPU's ring does not hold the position (window_pos: the chain's
 * first layer's, which holds what every layer held when the forward began; the layers before
 * it have written theirs by now). The selection half starts empty. */
static void v41c_tabs(const V41Chain *ch, const Model *m, const V41Fwd *f, float *cs_, int *wl) {
    int pb = f->pb, nr = f->nr, rd = m->c.rope_dim, W = ch->W, LR = W + ch->K;
    for (int s = 0; s < nr; s++) memcpy(cs_ + (size_t)s * rd, m->rope_window + (size_t)(pb + s) * rd, rd * sizeof(float));
    for (int s = 0; s < nr + ch->rmax - 1; s++) {
        int p = pb - ch->rmax + 1 + s;
        float *dst = cs_ + f->csB + (size_t)s * rd;
        if (p < 0) memset(dst, 0, rd * sizeof(float));
        else memcpy(dst, m->rope_compress + (size_t)p * rd, rd * sizeof(float));
    }
    const Layer *l0 = &m->L[ch->lo];
    for (int s = 0; s < nr; s++) {
        int p = pb + s;
        for (int k = 0; k < W; k++) {
            int q = p - W + 1 + k, e = -1;
            if (q >= 0 && (q >= f->start || l0->window_pos[q % W] == q)) e = q % ch->Wd;
            wl[(size_t)s * LR + k] = e;
        }
        for (int k = W; k < LR; k++) wl[(size_t)s * LR + k] = -1;
    }
}
/* A chunk's frame opened with what its first layer reads: its rows of the streams (xs), of
 * the list (lst) and its tables; hp the FFN site's mix of the layer before (hr floats a row),
 * or NULL at the chain's first layer: the first site collapses with [1, 0, ...] (forward_full's
 * pre_mix), a later chain's with the mix the layers before it handed over (pre_mix). */
static int v41c_open(V41Chain *ch, Model *m, const V41Fwd *f, int c0, const float *xs, const int *lst, const float *cs_,
                     const float *hp, const float *pre_mix) {
    Cfg *c = &m->c;
    int H = c->hc_mult, HD = H * c->dim, hr = 2 * H + H * H, nr = f->nr, rd = c->rope_dim, LR = ch->W + ch->K;
    if (!vkc_begin() || (xs && !vkc_write(ch->xs, 0, xs, (size_t)nr * HD * sizeof(float))) ||
        !vkc_write(ch->list, 0, lst, (size_t)nr * LR * sizeof(int)) ||
        !vkc_write(ch->cs, 0, cs_, (size_t)(f->csB + (nr + ch->rmax - 1) * rd) * sizeof(float))) return 0;
    if (hp) return vkc_write(ch->hpf, 0, hp, (size_t)nr * hr * sizeof(float));
    float *hp0 = calloc((size_t)nr * hr, sizeof(float));
    if (!hp0) return 0;
    for (int s = 0; s < nr; s++) {
        if (ch->lo == 0) hp0[(size_t)s * hr] = 1.0f;
        else memcpy(hp0 + (size_t)s * hr, pre_mix + (size_t)(c0 + s) * H, (size_t)H * sizeof(float));
    }
    int ok = vkc_write(ch->hpf, 0, hp0, (size_t)nr * hr * sizeof(float));
    free(hp0);
    return ok;
}
/* The device's copies made the host's, as the forward needs them (its first frame): the
 * window rows since win_valid, the compressed rows and index keys up to need[], the groups. */
static int v41c_sync(V41Chain *ch, Model *m, int start, const int *need) {
    Cfg *c = &m->c;
    int L = c->n_layers, lo = ch->lo, hi = lo + ch->n, W = ch->W, hd = c->head_dim, ok = 1;
    for (int q = ch->win_valid > start - W + 1 ? ch->win_valid : start - W + 1; q < start && ok; q++) {
        if (q < 0) continue;
        for (int i = lo; i < hi && ok; i++) {
            const Layer *l = &m->L[i];
            if (l->window_pos[q % W] != q) continue;
            ok = vkc_write(ch->win[i], (size_t)(q % ch->Wd) * hd, l->window + (size_t)(q % W) * hd, (size_t)hd * sizeof(float));
        }
    }
    for (int i = 0; i < L && ok; i++) {
        int own = v41c_own(ch, i);
        if (!c->kv_source[i] || (!own && !ch->ikey[i])) continue;
        const Layer *l = &m->L[i];
        int r = c->compress_ratio[i], ihd = c->index_head_dim, t0 = ch->kv_valid[i], t1 = need[i];
        if (t1 > t0) ok = (!own || ch->ks.on || vkc_write(ch->ckv[i], (size_t)t0 * hd, l->ckv + (size_t)t0 * hd, (size_t)(t1 - t0) * hd * sizeof(float))) &&
                          vkc_write(ch->ikey[i], (size_t)t0 * ihd, l->ikey + (size_t)t0 * ihd, (size_t)(t1 - t0) * ihd * sizeof(float));
        if (!own) { if (ok && t1 > t0) ch->kv_valid[i] = t1; continue; }
        if (ok && r > 1) ok = vkc_write(ch->ring[i], 0, l->cstate_kv, (size_t)r * hd * sizeof(float)) &&
                              vkc_write(ch->ring[i], (size_t)r * hd, l->cstate_score, (size_t)r * hd * sizeof(float));
    }
    return ok;
}
/* The FFN branch of the layer before (the routed sum from the host plus the shared expert)
 * into the streams: mHC post with the FFN site's mix */
static int v41c_ffn_post(V41Chain *ch, Model *m, int nr) { return v41c_post(ch, m, ch->hpf, nr, 1); }
/* Layer i's lead-in for the chunk f->pb, f->nr rows: on an engram layer the engram, on a
 * DSpark target layer the streams' mean */
static int v41c_lead(V41Chain *ch, Model *m, int i, const V41Fwd *f, float *er) {
    Cfg *c = &m->c;
    int nr = f->nr, D = c->dim, H = c->hc_mult, HD = H * D, T = m->spec.active ? c->n_spec_targets : 0;
    int ok = m->L[i].engram_index < 0 || v41c_engram(ch, m, i, nr, f->pb, er);
    for (int k = 0; ok && k < T; k++) {
        if (c->spec_targets[k] != i) continue;
        VkcMhc mean = {nr, H, D, 0, 0, HD, 0, 0, 0, 0, k * D, T * D, 0, 0, 0.f, 0.f, 0.f};
        ok = vkc_mhc(VKC_MHC_MEAN, ch->xs, NULL, NULL, NULL, ch->mh, &mean);
    }
    return ok;
}
/* Layer i's attention site, the attention and its mHC post, the FFN site's split, collapse
 * and norm, the FFN input down (h2d), the router's scores (rt) and, with cand, the candidate
 * source's blocks down (cmd). look: a decode step's lookahead between the site and the
 * attention (*lk, *ls as v41c_look gives them). */
static int v41c_layer(V41Chain *ch, Model *m, int i, const V41Fwd *f, ColiVkTensor *rt, int cand, int look, int *lk,
                      unsigned long long *ls) {
    Cfg *c = &m->c;
    int nr = f->nr, D = c->dim;
    int ok = v41c_pre(ch, m, ch->fna[i], ch->o_hca[i], ch->hpa, ch->hpf, ch->o_an[i], nr);
    if (ok && look && i < V41_MAX_LAYERS) { *lk = v41c_look(ch, m, i, f->merge, ls); ok = *lk >= 0; }   /* A1a */
    return ok && v41c_attention(ch, m, i, f) && v41c_post(ch, m, ch->hpa, nr, 0) &&
           v41c_pre(ch, m, ch->fnf[i], ch->o_hcf[i], ch->hpf, ch->hpa, ch->o_fn[i], nr) &&
           vkc_copy(ch->h2d, 0, ch->nrm, 0, (size_t)nr * D) && (!rt || vkc_matmul(rt, ch->nrm, 0, ch->rsc, 0, nr)) &&
           (!cand || i != c->candidate_source || vkc_copy(ch->cmd, 0, ch->blist, 0, (size_t)nr * c->candidate_topk_blocks));
}
/* What the host's state gets back of layer i once the forward's last chunk ran it, into
 * ch->pull at pc[i]: the window rows, the compressed rows and keys (pw past them), the groups */
static int v41c_pull(V41Chain *ch, Model *m, int i, int start, int E, const size_t *pc, size_t pw) {
    Cfg *c = &m->c;
    int W = ch->W, hd = c->head_dim, q0 = E - W > start ? E - W : start, nq = E - q0;
    VkcRegion *rg = malloc((size_t)nq * sizeof *rg);
    if (!rg) return 0;
    for (int q = q0; q < E; q++) rg[q - q0] = (VkcRegion){pc[i] + (size_t)(q - q0) * hd, (size_t)(q % ch->Wd) * hd, (size_t)hd};
    int ok = vkc_copy_regions(ch->pull, ch->win[i], rg, nq);
    free(rg);
    if (!ok || !c->kv_source[i]) return ok;
    int r = c->compress_ratio[i], g0 = start / r, np = E / r - g0, ihd = c->index_head_dim, cw = ch->ks.on ? 0 : hd;
    size_t at = pc[i] + pw;
    return (cw == 0 || vkc_copy(ch->pull, at, ch->ckv[i], (size_t)g0 * hd, (size_t)np * hd)) &&
           vkc_copy(ch->pull, at + (size_t)np * cw, ch->ikey[i], (size_t)g0 * ihd, (size_t)np * ihd) &&
           (r <= 1 || vkc_copy(ch->pull, at + (size_t)np * (cw + ihd), ch->ring[i], 0, (size_t)2 * r * hd));
}
/* The candidate source's blocks of the chunk at pb (bl: tb a row), as the CPU's readers' mask */
static void v41c_cand_mask(Model *m, const int32_t *bl, int pb, int nr, int c0) {
    const Cfg *c = &m->c;
    int cs = c->candidate_source, wc = (pb + nr) / c->compress_ratio[cs], wh = m->candidate_width, blk = c->candidate_block_size;
    int tb = c->candidate_topk_blocks, top = wc < wh ? wc : wh;
    for (int s = 0; s < nr; s++) {
        uint8_t *keep = m->candidates + (size_t)(c0 + s) * wh;
        memset(keep, 0, (size_t)wh);
        for (int k = 0; k < tb; k++)
            for (int b = bl[(size_t)s * tb + k], j = b * blk; b >= 0 && j < (b + 1) * blk && j < top; j++) keep[j] = 1;
    }
}
/* The index list the CPU's layers after N read (attention_run's values), of the chunk's rows
 * (ld: their lists, W + K a row) */
static void v41c_list_down(const V41Chain *ch, Model *m, const int32_t *ld, int c0, int nr, int start, int n, int list_w) {
    int W = ch->W, LR = W + ch->K, wrows = start == 0 ? n : W;
    for (int s = 0; s < nr; s++)
        for (int k = 0; k < list_w; k++) {
            int v = ld[(size_t)s * LR + W + k];
            m->shared_topk[(size_t)(c0 + s) * list_w + k] = v >= 0 ? v - ch->Wd + wrows : -1;
        }
}

/* ---- a long prompt layer by layer -------------------------------------------------------
 * A prompt of more chunks than one ran every layer for each chunk, so a layer's routed
 * experts were fetched (disk, RAM cache, the tier's streaming slots) once a chunk: on a
 * Radeon RX 6900 XT a 37k-token prompt in chunks of about 2300 rows moved 111 MB of experts
 * a token. V41_CHAIN_LAYERWISE=1 runs such a prompt layer by layer instead: layer i over
 * every chunk in order, then layer i + 1. A chunk's frame of a layer is the frame A1 it
 * gets chunk by chunk with the shared expert (A2) in it: the same ops on the same rows, so
 * the same bits. Between a layer's chunks the host keeps what crosses layers, every row's:
 * the streams after the attention's mHC post, the FFN site's mix, the FFN input, the shared
 * expert's rows, the router's scores, the index lists (an index source's selection the
 * layers after it read) and the candidate blocks. Once every chunk of a layer has run its
 * attention, the routed experts run once for all its rows (moe_run_at over them: each cold
 * expert fetched once a layer of the forward), and the next layer's frames add them into
 * the streams first. Causality holds: a chunk's attention reads its layer's window ring,
 * compressed rows and index keys of the chunks before it, which ran first; another layer's
 * index keys it reads are an earlier layer's (a prompt reads its owner's, index_owner).
 * The prompt's tail (v41_prefill_tail) is a chunk's own: the layers past its top run only
 * the chunks that reach the tail. Bits: the device's ops are the chunk-by-chunk ones; the
 * routed experts' rows meet in one step instead of a step a chunk, which changes only what
 * the tier decides per expert (streamed to the device or kept on the CPU, the tiled GEMM
 * or the per-row GEMV), so the CPU's experts (COLI_VK_TIER=0) give the same logits bit for
 * bit. Not taken with a verify, a single chunk, or a split KV mirror (its windows follow
 * each chunk across every layer). The host RAM a row takes: v41_prefill_ram. */
static int v41c_lw_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("V41_CHAIN_LAYERWISE"); on = e && atoi(e) > 0; }
    return on;
}
/* V41_STREAM_AHEAD, layer by layer: the rows of a chunk whose frame is back (their router scores) counted into
 * cnt[n_routed], the layer's routes so far. With more chunks of the layer to come, the experts those routes
 * already take past the tier's streaming threshold, the most routed first, are the layer's plan from here
 * (mes_plan): the reader pool reads them while the other chunks' frames run. Each of them is streamed whatever
 * the later rows route, so no read is for nothing. The routing is moe_run_at's own (moe_gate on a copy of the
 * scores); the step routes again over every row. */
static void v41c_ahead(Model *m, Layer *l, int layer, const float *scores, int nr, int *cnt, int more) {
    const Cfg *c = &m->c;
    const int E = c->n_routed, K = c->n_activated, R = vkt_stream_rows(), pw = pp_in(PP_ROUTE);
    float *sc = R > 0 ? malloc((size_t)nr * E * sizeof(float)) : NULL;
    float *w = R > 0 ? malloc((size_t)nr * K * sizeof(float)) : NULL;
    int *pick = R > 0 ? malloc(((size_t)nr * K + E) * sizeof(int)) : NULL;
    if (sc && w && pick) {
        int *ids = pick + (size_t)nr * K, n = 0;
        memcpy(sc, scores, (size_t)nr * E * sizeof(float));
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < nr; r++)
            moe_gate(m, l, E, K, sc + (size_t)r * E, pick + (size_t)r * K, w + (size_t)r * K);
        for (size_t d = 0; d < (size_t)nr * K; d++) cnt[pick[d]]++;
        for (int e = 0; more && e < E; e++) {
            if (cnt[e] < R || vkt_resident(layer, e)) continue;
            int at = n++;
            while (at > 0 && cnt[ids[at - 1]] < cnt[e]) { ids[at] = ids[at - 1]; at--; }
            ids[at] = e;
        }
        if (more) mes_plan(&m->es, layer, ids, n);
    }
    free(sc); free(w); free(pick);
    pp_out(pw);
}
/* what v41c_forward_seg made for its chunks */
typedef struct {
    V41Fwd *f;
    int rows, cand_out, list_out, list_w, all;
    const int *need;
    const size_t *pc;
    size_t pw;
    float *cs_, *er, *outs, *pres;
    int *wl;
} V41Seg;
/* V41_CHAIN_LW_KEEP=1 (off unless set): layer by layer, every row's streams and shared expert rows stay on
 * the device between a layer's frames and the next layer's (xall, dsall: 100 KB a row) instead of coming down
 * to the host after each chunk's frame and going up again before the chunk's next one: 250 KB a row and a
 * layer over PCIe, 41 GB for a cold 4k prompt, whose uploads each made a staging buffer of the chunk's size.
 * A chunk's frame copies its rows in and out on the device; the frame's ops and their order are the same, so
 * the same bits. Taken when the two buffers are at most half of what the driver's budget has free beside the
 * tier's slots still to make and v41c_spare, as a chunk's scratch takes half of the free memory at most (a
 * 16384-row forward's 1.6 GiB never is on a 16 GiB card beside a 2 GiB tier: with only the spare left, a 120k
 * prompt's forwards took them and the machine ended 1.5 GiB of host RAM lower than without the switch); else,
 * and for the chain's first layer, the host's rows as before. One line a forward says which.
 * The two buffers are allocations of their own (vkc_buf_addr), not the chain's pool: a pool block made for
 * one of them is its size and an alignment more, the best fit put the next tiny buffer into that rest, and
 * the block then stayed with the driver after the forward (a 120k prompt lost 1.5 GiB so at its third forward:
 * chunks of 1 row from there, and no room for decode's tier growth). Freed whole when the forward ends, so
 * the next forward plans its chunks, and decode its tier, on the memory they have without the switch. Every
 * row is written by a frame before one reads it, so they need no zeroing. */
static int v41c_keep_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("V41_CHAIN_LW_KEEP"); on = e && atoi(e) > 0; }
    return on;
}
static int v41c_keep(V41Chain *ch, size_t rows, size_t HD, size_t D) {
    double used = 0, bud = 0;
    const double need = (double)rows * (double)(HD + D) * sizeof(float), G = 1073741824.0;
    int ok = v41c_keep_on() && coli_vk_mem_budget(&used, &bud);
    if (ok) {
        const double room = (bud - used) * 1e9 - (double)v41c_spare() - (double)vkt_stream_room();
        uint64_t at = 0;
        ok = room >= 2 * need && (ch->xall = vkc_buf_addr(rows * HD * sizeof(float), &at)) != NULL &&
             (ch->dsall = vkc_buf_addr(rows * D * sizeof(float), &at)) != NULL;
        fprintf(stderr, "[VK] %s chain: V41_CHAIN_LW_KEEP: the streams of %zu rows (%.2f GiB) %s; %.2f GiB free on "
                        "the device beside the spare and the tier's slots, half of it at most\n", v41c_name(ch), rows,
                need / G, ok ? "stay on the device between layers" : "go through the host as without it", room / G);
    }
    if (!ok) { vkc_free(ch->xall); vkc_free(ch->dsall); ch->xall = ch->dsall = NULL; }
    return ok;
}
/* The forward's layers layer by layer: 1 done (outs and pres as the chunks leave them), 0 a
 * served prompt's STOP or CANCEL, -1 a frame failed, 2 not taken (no host memory for its
 * rows: nothing ran). */
static int v41c_lw(Model *m, V41Chain *ch, const float *h, const float *pre_mix, int n, int start, V41Seg *sg) {
    Cfg *c = &m->c;
    V41Fwd *f = sg->f;
    int lo = ch->lo, hi = lo + ch->n, D = c->dim, H = c->hc_mult, HD = H * D, hr = 2 * H + H * H;
    int LR = ch->W + ch->K, T = m->spec.active ? c->n_spec_targets : 0, E = start + n, rows = sg->rows, NR = c->n_routed;
    int cs = c->candidate_source, tb = c->candidate_topk_blocks, nch = (n + rows - 1) / rows, lists = 0, blocks = 0;
    for (int i = lo; i < hi; i++) {
        lists |= c->compress_ratio[i] > 0;
        blocks |= v41c_cand_on(c) && cs >= lo && cs < i && c->index_source[i] && c->compress_ratio[i] > 0;
    }
    float *xm = sg->all ? sg->outs : malloc((size_t)n * HD * sizeof(float));   /* the streams between layers */
    float *hs = malloc((size_t)n * hr * sizeof(float)), *x2 = malloc((size_t)n * D * sizeof(float));
    float *dsv = malloc((size_t)n * D * sizeof(float)), *rtd = malloc((size_t)n * D * sizeof(float));
    float *rs = malloc((size_t)n * NR * sizeof(float));
    int *ls = lists ? malloc((size_t)n * LR * sizeof(int)) : NULL, *bs = blocks ? malloc((size_t)n * tb * sizeof(int)) : NULL;
    int ret = 1;
    /* V41_STREAM_AHEAD: a layer's routes so far, by expert */
    int *ac = g_sa_on && c->n_activated <= MOE_TOPK_MAX ? calloc((size_t)NR, sizeof(int)) : NULL;
    if (!xm || !hs || !x2 || !dsv || !rtd || !rs || (lists && !ls) || (blocks && !bs)) ret = 2;
    const int keep = ret == 1 && v41c_keep(ch, (size_t)n, (size_t)HD, (size_t)D);
    for (int i = lo; i <= hi && ret == 1; i++) {   /* hi: the last layer's FFN branch into the streams */
        Layer *l = i < hi ? &m->L[i] : NULL;
        pp_layer(i);
        ColiVkTensor *rt = l ? v41c_router(m, i) : NULL;
        int a = -1, last = -1;                       /* the layer's first row and last chunk */
        if (ac) memset(ac, 0, (size_t)NR * sizeof(int));
        for (int k = 0; k < nch; k++) if (v41c_top(m, ch, k * rows, n - k * rows < rows ? n - k * rows : rows, n) > i) last = k;
        for (int k = 0; k < nch && ret == 1; k++) {
            /* a served prompt's STOP or CANCEL between two frames (prompt_break.h) */
            if (coli_prompt_break()) { ret = 0; break; }
            int c0 = k * rows, nr = n - c0 < rows ? n - c0 : rows, top = v41c_top(m, ch, c0, nr, n);
            if (i > top) continue;                   /* its rows' layers are through */
            int run = i < top;                       /* else its rows' last frame: the FFN branch, then down */
            f->pb = start + c0; f->nr = nr;
            int pw = pp_in(PP_TABS);
            v41c_tabs(ch, m, f, sg->cs_, sg->wl);
            if (ls && i == lo) memcpy(ls + (size_t)c0 * LR, sg->wl, (size_t)nr * LR * sizeof(int));
            pp_out(pw);
            pw = pp_in(PP_UP);
            pp_bytes(PP_UP, (size_t)nr * ((keep && i > lo ? 0 : HD) + LR + (i == lo ? 0 : hr + (keep ? D : 2 * D))) *
                            sizeof(float));
            int ok = v41c_open(ch, m, f, c0, i == lo ? h + (size_t)c0 * HD : keep ? NULL : xm + (size_t)c0 * HD,
                               ls ? ls + (size_t)c0 * LR : sg->wl, sg->cs_, i == lo ? NULL : hs + (size_t)c0 * hr, pre_mix);
            if (ok && i == lo && k == 0) ok = v41c_sync(ch, m, start, sg->need);
            if (ok && i > lo) {
                memcpy(vkc_ptr(ch->routed), rtd + (size_t)c0 * D, (size_t)nr * D * sizeof(float));
                ok = keep ? vkc_copy(ch->xs, 0, ch->xall, (size_t)c0 * HD, (size_t)nr * HD) &&
                            vkc_copy(ch->ds, 0, ch->dsall, (size_t)c0 * D, (size_t)nr * D)
                          : vkc_write(ch->ds, 0, dsv + (size_t)c0 * D, (size_t)nr * D * sizeof(float));
            }
            pp_out(pw);
            pw = pp_in(PP_REC);
            ok = ok && (i <= lo || v41c_ffn_post(ch, m, nr));
            int idx = run && c->index_source[i] && c->compress_ratio[i] > 0;
            if (ok && run && bs && idx && cs < i)
                ok = vkc_write(ch->blist, 0, bs + (size_t)c0 * tb, (size_t)nr * tb * sizeof(int));
            ok = ok && (!run || v41c_lead(ch, m, i, f, sg->er));
            double ta = now_s(), pt = prof_t(nr);
            ok = ok && (!run || (v41c_layer(ch, m, i, f, rt, sg->cand_out || bs, 0, NULL, NULL) && v41c_shared(ch, m, l, nr) &&
                                 (keep ? vkc_copy(ch->dsall, (size_t)c0 * D, ch->ds, 0, (size_t)nr * D)
                                       : vkc_copy(ch->dsd, 0, ch->ds, 0, (size_t)nr * D)) &&
                                 (!ls || !idx || vkc_copy(ch->ld, 0, ch->list, 0, (size_t)nr * LR)) &&
                                 (k < nch - 1 || v41c_pull(ch, m, i, start, E, sg->pc, sg->pw))));
            ok = ok && (keep ? vkc_copy(ch->xall, (size_t)c0 * HD, ch->xs, 0, (size_t)nr * HD)
                             : vkc_copy(ch->xd, 0, ch->xs, 0, (size_t)nr * HD)) &&
                 vkc_copy(ch->hpd, 0, ch->hpf, 0, (size_t)nr * hr) && vkc_submit(0);
            pp_out(pw);
            /* while the layer's last chunk runs, the tier loads the experts it will likely stream */
            if (ok && run && k == last) {
                pw = pp_in(PP_PF); pp_tier_in();
                const MesPlan *plan = &m->es.plan;
                if (plan->layer == i && plan->n > 0) vkt_stream_prefetch_ids(i, plan->want, plan->n);
                else vkt_stream_prefetch(i, n - (a < 0 ? c0 : a));
                pp_tier_out(1); pp_out(pw);
            }
            pw = pp_in(PP_DEV);
            ok = ok && vkc_finish();
            pp_out(pw);
            m->t_attn += now_s() - ta;
            prof_add(P_DEV, pt);
            if (!ok) { ret = -1; break; }
            pw = pp_in(PP_DOWN);
            pp_bytes(PP_DOWN, (size_t)nr * ((keep ? 0 : HD) + hr + (run ? (keep ? D : 2 * D) + (rt ? NR : 0) : 0)) *
                              sizeof(float));
            if (!keep) memcpy(xm + (size_t)c0 * HD, vkc_ptr(ch->xd), (size_t)nr * HD * sizeof(float));
            memcpy(hs + (size_t)c0 * hr, vkc_ptr(ch->hpd), (size_t)nr * hr * sizeof(float));
            if (!run) { pp_out(pw); continue; }
            if (a < 0) a = c0;
            memcpy(x2 + (size_t)c0 * D, vkc_ptr(ch->h2d), (size_t)nr * D * sizeof(float));
            if (!keep) memcpy(dsv + (size_t)c0 * D, vkc_ptr(ch->dsd), (size_t)nr * D * sizeof(float));
            if (rt) memcpy(rs + (size_t)c0 * NR, vkc_ptr(ch->rsc), (size_t)nr * NR * sizeof(float));
            if (rt && ac) v41c_ahead(m, l, i, rs + (size_t)c0 * NR, nr, ac, k < last);
            if (ls && idx) memcpy(ls + (size_t)c0 * LR, vkc_ptr(ch->ld), (size_t)nr * LR * sizeof(int));
            if (bs && i == cs) memcpy(bs + (size_t)c0 * tb, vkc_ptr(ch->cmd), (size_t)nr * tb * sizeof(int));
            if (sg->cand_out && i == cs) v41c_cand_mask(m, (const int32_t *)vkc_ptr(ch->cmd), f->pb, nr, c0);
            for (int t = 0; t < T; t++) {   /* this layer's DSpark input */
                if (c->spec_targets[t] != i) continue;
                const float *mh = (const float *)vkc_ptr(ch->mh);
                for (int s = 0; s < nr; s++)
                    memcpy(m->main_hidden + ((size_t)(c0 + s) * T + t) * D, mh + ((size_t)s * T + t) * D,
                           (size_t)D * sizeof(float));
            }
            pp_out(pw);
        }
        if (ret == 1 && l && a >= 0) {   /* the routed experts, once for the layer's rows */
            double t1 = now_s(), pt = prof_t(n - a);
            moe_run_at(m, l, "layers", i, NR, c->n_activated, x2 + (size_t)a * D, n - a, rtd + (size_t)a * D, 0,
                       rt ? rs + (size_t)a * NR : NULL);
            prof_add(P_MOE, pt);
            ch->host_ms += (now_s() - t1) * 1e3;
        }
    }
    pp_layer(-1);
    if (ac) mes_plan_end(&m->es);   /* a forward stopped between two chunks leaves a plan */
    if (ret == 1 && keep) {   /* the rows the caller takes, from the device: all of them, or the last */
        const size_t r0 = sg->all ? 0 : (size_t)n - 1;
        const int pw = pp_in(PP_DOWN);
        pp_bytes(PP_DOWN, ((size_t)n - r0) * HD * sizeof(float));
        for (size_t r = r0; ret == 1 && r < (size_t)n; r += (size_t)rows) {
            const size_t nr = (size_t)n - r < (size_t)rows ? (size_t)n - r : (size_t)rows;
            float *dst = (sg->all ? xm : sg->outs) + (r - r0) * HD;
            if (!vkc_read(ch->xall, r * HD, dst, nr * HD * sizeof(float))) ret = -1;
        }
        pp_out(pw);
    }
    vkc_free(ch->xall); vkc_free(ch->dsall); ch->xall = ch->dsall = NULL;
    if (ret == 1) {
        if (!sg->all && !keep) memcpy(sg->outs, xm + (size_t)(n - 1) * HD, (size_t)HD * sizeof(float));
        for (int t = sg->all ? 0 : n - 1; t < n; t++)
            memcpy(sg->pres + (size_t)(sg->all ? t : 0) * H, hs + (size_t)t * hr, (size_t)H * sizeof(float));
        if (sg->list_out >= 0) v41c_list_down(ch, m, ls, 0, n, start, n, sg->list_w);
    }
    if (!sg->all) free(xm);
    free(hs); free(x2); free(dsv); free(rtd); free(rs); free(ls); free(bs); free(ac);
    return ret;
}

/* ---- a decode step with a frame a layer (V41_CHAIN_MERGE) ---------------------------------
 * A decode step took three submissions a layer (v41c_forward_seg's loop): the lookahead's
 * frame (A1a), the attention's (A1) and the shared expert's (A2), 121 a token on 40 layers,
 * because the host reads something after each: the guess, then the FFN input and the
 * router's scores. V41_CHAIN_MERGE=1 records the three as one frame with a mark (vkc_mark)
 * where each read becomes possible: the host waits for the mark, the device runs on, and
 * the shared expert still overlaps the routed experts on the host. One submission a layer,
 * the same ops on the same rows in the same order: the same bits.
 * While a layer's frame runs, the host records the next layer's (its FFN post first), which
 * reads the routed experts' sum the host has not written yet: it stays open until the sum
 * is there, and vkc_hold makes whoever would end it earlier (a cut by COLI_VK_CHAIN_SLICE)
 * run the host's part first (v41c_host), so a cut frame never reads an old sum. The engram
 * rows a layer looks up on the host are then fetched under the frame before it.
 * V41_CHAIN_MERGE=2: the frames merged, each recorded after the host's part (to tell the
 * two effects apart). Off (0) unless set: not measured on the model yet. A Radeon RX 6900 XT
 * with one tiny op a frame (the card shared with another process): the three frames 107 to
 * 121 us a layer, one frame with two marks 62 to 68, and recording about 2 us an op. Without
 * marks (no events on the device, or they showed late: vkc_mark) every layer falls back to
 * the three frames. Only for a plain decode step: a verify and a split KV mirror keep theirs. */
static int v41c_merge(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("V41_CHAIN_MERGE"); v = e ? atoi(e) : 0; if (v < 0 || v > 2) v = 0; }
    return v;
}
/* a layer's frame as recorded: the lookahead (lk, ls as v41c_look gives them), the mark behind
 * the FFN input (at; 0: none, the frame ends there and the shared expert follows in its own) */
typedef struct { int lk; unsigned long long ls, at; ColiVkTensor *rt; } V41Rec;
static int v41c_rec(V41Chain *ch, Model *m, int i, const V41Fwd *f, int post, int cand, int look, float *er,
                    V41Rec *r) {
    memset(r, 0, sizeof *r);
    int ok = (!post || v41c_ffn_post(ch, m, f->nr)) && v41c_lead(ch, m, i, f, er);
    r->rt = v41c_router(m, i);
    ok = ok && v41c_layer(ch, m, i, f, r->rt, cand, look, &r->lk, &r->ls);
    if (ok) r->at = vkc_mark();
    return ok && (!r->at || v41c_shared(ch, m, &m->L[i], f->nr));
}
/* The host's part of layer i once its frame is past the FFN input: the routed experts, their
 * sum where the next frame reads it. Once (due): from the loop, or from vkc_hold's call. */
typedef struct {
    V41Chain *ch; Model *m; const V41Fwd *f;
    int i, c0, cand, due, ok;
    V41Rec r;
    double ta, en0, pt;   /* since the frame went: the time, the engram's so far, the profile's */
} V41Host;
static void v41c_host(void *u) {
    V41Host *h = u;
    if (!h->due) return;
    h->due = 0;
    V41Chain *ch = h->ch; Model *m = h->m; Cfg *c = &m->c; Layer *l = &m->L[h->i];
    int nr = h->f->nr, i = h->i;
    h->ok = h->r.at ? vkc_mark_wait(h->r.at) : vkc_finish();
    /* the next layer's engram rows were looked up meanwhile: theirs stays the engram's time */
    m->t_attn += now_s() - h->ta - (m->t_engram - h->en0);
    prof_add(P_DEV, h->pt);
    if (h->ok && h->cand && i == c->candidate_source)   /* the CPU's readers' mask */
        v41c_cand_mask(m, (const int32_t *)vkc_ptr(ch->cmd), h->f->pb, nr, h->c0);
    if (h->ok && !h->r.at) h->ok = vkc_begin() && v41c_shared(ch, m, l, nr) && vkc_submit(0);   /* A2 */
    if (!h->ok) return;
    double t1 = now_s(), pt = prof_t(nr);
    moe_run_at(m, l, "layers", i, c->n_routed, c->n_activated, (const float *)vkc_ptr(ch->h2d), nr,
               ch->host_routed, 0, h->r.rt ? (const float *)vkc_ptr(ch->rsc) : NULL);
    prof_add(P_MOE, pt);
    memcpy(vkc_ptr(ch->routed), ch->host_routed, (size_t)nr * c->dim * sizeof(float));
    ch->host_ms += (now_s() - t1) * 1e3;
}
/* Nothing ends the frame recorded ahead while the host's part runs (no chain call is under
 * moe_run_at). Should one ever, the frame has read an old sum: the forward is given up as on
 * a lost device, and the CPU runs it again. */
static void v41c_early(void *u) { *(int *)u = 1; }
/* The chunk's layers lo..top-1, a frame each, from the frame v41c_open left open; a frame is
 * left open behind the last layer's host part, for its FFN post (the caller's). */
static int v41c_merged(V41Chain *ch, Model *m, const V41Fwd *f, int c0, int top, int cand, int look, float *er) {
    int lo = ch->lo, nr = f->nr, ahead = v41c_merge() == 1;
    V41Rec cur = {0, 0, 0, NULL}, nxt = cur;
    int ok = top <= lo || v41c_rec(ch, m, lo, f, 0, cand, look, er, &cur);
    for (int i = lo; i < top && ok; i++) {
        ok = vkc_submit(0);
        V41Host h = {ch, m, f, i, c0, cand, 1, 1, cur, now_s(), m->t_engram, prof_t(nr)};
        if (ok && cur.lk > 0) ok = v41c_look_take(ch, m, i, cur.lk, cur.ls);
        if (ok) vkt_stream_prefetch(i, nr);
        int more = i + 1 < top, done = 0;
        if (ok && ahead && cur.at && more) {   /* the next layer's frame while this one runs */
            ok = vkc_begin();
            vkc_hold(v41c_host, &h);
            ok = ok && v41c_rec(ch, m, i + 1, f, 1, cand, look, er, &nxt);
            vkc_hold(NULL, NULL);
            done = 1;
        }
        if (ok) {
            int early = 0;
            if (done && h.due) vkc_hold(v41c_early, &early);
            v41c_host(&h);
            vkc_hold(NULL, NULL);
            if (early) fprintf(stderr, "[VK] %s chain: a frame recorded ahead of layer %d's routed experts went to the "
                                       "device before them\n", v41c_name(ch), i);
            ok = h.ok && !early;
        }
        if (ok && !done) ok = vkc_begin() && (!more || v41c_rec(ch, m, i + 1, f, 1, cand, look, er, &nxt));
        cur = nxt;
    }
    return ok;
}

/* ---- the tier's room in decode (COLI_VK_TIER_DECODE_GB; vk_tier.c, vkt_decode_grow) -------
 * The engine's part, which knows what else the device memory is for. The tier may grow once a prompt's scratch is
 * back and the head's copy is up: from the fifth decode step after a prompt, tried every eighth step until it
 * took (the tier fills first, the free memory moves), into what the driver's budget has free beside v41c_spare
 * and one pool block. The growth goes back before v41c_plan and v41c_rows_free read that budget: when a turn
 * starts, at a prompt's forward, and V41C_TIER_AHEAD positions before a kv_source layer's mirrors grow in decode
 * (mirrors planned beside the grown tier would be split, for good); within four times that it does not grow. */
#define V41C_TIER_AHEAD 64
static int g_v41c_tier_steps;                 /* decode steps since the last prompt */
/* 1 when a mirror this chain keeps grows within `ahead` positions of E, or its mirrors are not planned yet */
static int v41c_mirror_near(const V41Chain *ch, const Model *m, int E, int ahead) {
    const Cfg *c = &m->c;
    int near = ch->nsl && !ch->planned;
    for (int i = 0; i < c->n_layers && !near; i++) {
        int r = c->compress_ratio[i];
        if (!c->kv_source[i] || r < 1 || (!v41c_own(ch, i) && !ch->ccap[i])) continue;
        int host = c->max_positions / r, want = (E + ahead) / r;
        near = ch->ccap[i] < (want < host ? want : host);
    }
    return near;
}
/* a decode step that ended at position E is through, its head too */
static void v41c_tier_step(Model *m, int E) {
    V41Chain *ch = g_v41c;
    int at = g_v41c_tier_steps++;
    if (at < 4 || at % 8 != 4 || !g_vk_chain || !ch || !ch->ok || ch->failed || g_v41c2 || !vkt_decode_want()) return;
    if ((v41c_head_on() && !v41c_head_bytes(m)) || v41c_mirror_near(ch, m, E, 4 * V41C_TIER_AHEAD)) return;
    double used = 0, bud = 0;
    if (!coli_vk_mem_budget(&used, &bud)) return;
    double room = (bud - used) * 1e9 - (double)v41c_spare() - (double)coli_vk_block_bytes((size_t)256 << 20);
    if (room > 0) vkt_decode_grow((size_t)room);
}
static void v41c_tier_prompt(void) { g_v41c_tier_steps = 0; vkt_decode_shrink(); }

/* One chain's layers (lo..lo+n-1, on its device, current) for n rows of streams h
 * (positions start..), from h and pre_mix (the mix of the FFN site before its first
 * layer: [1, 0, ...] at layer 0): the streams after its last layer and that layer's FFN
 * mix back into h and pre_mix (every row when all, or when layers run after it, which
 * read them all; else the last). Returns ch->n; 0 = not taken: h and pre_mix untouched
 * (*lost = 1: a frame failed, the device marked lost; else declined, or memory refused:
 * the chain off). */
static void v41c_off(V41Chain *ch) { ch->failed = 1; if (!ch->d) g_vk_chain = 0; }
static int v41c_forward_seg(Model *m, V41Chain *ch, float *h, float *pre_mix, int n, int start, int spec, int all, int *lost) {
    *lost = 0;
    int pq = pp_in(PP_PLAN);
    Cfg *c = &m->c;
    int L = c->n_layers, lo = ch->lo, hi = lo + ch->n, D = c->dim, H = c->hc_mult, HD = H * D, hr = 2 * H + H * H, hd = c->head_dim, rd = c->rope_dim;
    int W = ch->W, LR = W + ch->K, T = m->spec.active ? c->n_spec_targets : 0, E = start + n;
    const char *nmc = v41c_name(ch);
    if (hi < L) all = 1;
    if (spec && n > W) return 0;                           /* the undo rows: one window at most */
    if (!ch->d && n > 1 && !spec) v41c_tier_prompt();
    else if (!ch->d && v41c_mirror_near(ch, m, E, V41C_TIER_AHEAD)) vkt_decode_shrink();
    if (!v41c_plan(ch, m, E, !spec && n > 1)) {
        fprintf(stderr, "[VK] %s chain: device memory for the split's compressed rows refused; the CPU runs the layers\n", nmc);
        v41c_off(ch);
        return 0;
    }
    int CH = v41c_chunk_rows(ch, m, E), rows;
    if (ch->ks.on) {   /* a chunk's new compressed rows fit the split's window */
        int mx = ch->rmin == 1 ? ch->ks.chunk : (ch->ks.chunk - 1) * ch->rmin;
        if (CH > mx) CH = mx < 1 ? 1 : mx;
    }
    if (spec && n > CH) return 0;                          /* a verify is one chunk */
    rows = n < CH ? n : CH;
    if (!v41c_grow_win(ch, m, rows)) {
        fprintf(stderr, "[VK] %s chain: device memory for window rings of %d rows refused; the CPU runs the layers\n", nmc, rows);
        v41c_off(ch);
        return 0;
    }
    /* A partial chain's handoff beyond the streams: the CPU's layers read the candidate
     * mask a chain layer made (the candidate source is a chain layer, an index source
     * after N reads it) and the index list the last chain index source published (a
     * compressed layer after N reads it before the next index source runs). */
    int cs = c->candidate_source, cand_out = 0, list_out = -1, list_w = 0;
    if (hi < L) {
        if (v41c_cand_on(c) && cs >= lo && cs < hi)
            for (int i = hi; i < L; i++) cand_out |= c->index_source[i] && c->compress_ratio[i] > 0;
        int last = -1, reader = 0;
        for (int i = lo; i < hi; i++) if (c->index_source[i] && c->compress_ratio[i] > 0) last = i;
        for (int i = hi; i < L && last >= 0; i++) {
            if (c->compress_ratio[i] <= 0) continue;
            if (c->index_source[i]) break;
            reader = 1;
        }
        if (reader) {
            int cl = E / c->compress_ratio[last];
            list_out = last; list_w = c->index_topk < cl ? c->index_topk : cl;
            if (list_w < 0) list_w = 0;
        }
    }
    V41Fwd f = {start, n, 0, 0, spec, rows * rd, NULL, NULL, 0};
    /* whose index keys each index source reads, per row (indexer_run, published_owner) */
    f.keyl = malloc((size_t)L * n * sizeof(int));
    f.praw = calloc((size_t)L, sizeof(size_t));
    int *need = calloc((size_t)L, sizeof(int));
    float *outs = all ? malloc((size_t)n * HD * sizeof(float)) : malloc((size_t)HD * sizeof(float));
    float *pres = all ? malloc((size_t)n * H * sizeof(float)) : malloc((size_t)H * sizeof(float));
    int *wl = malloc((size_t)rows * LR * sizeof(int));
    float *cs_ = malloc((size_t)(rows + ch->rmax) * 2 * rd * sizeof(float));
    float *er = m->engram.active ? malloc((size_t)rows * m->engram.cols * m->engram.head_dim * sizeof(float)) : NULL;
    if (!f.keyl || !f.praw || !need || !outs || !pres || !wl || !cs_ || (m->engram.active && !er)) {
        free(f.keyl); free(f.praw); free(need); free(outs); free(pres); free(wl); free(cs_); free(er);
        return 0;
    }
    static int tidy = -1;
    if (tidy < 0) tidy = getenv("V41_INDEX_OWNER") != NULL;
    /* the rows of each kv_source layer the forward reads that it does not produce first:
     * the complete groups before it, and whatever another layer's selection reaches (the
     * host's rows there, as the CPU reads them; a partial chain: also the index keys of a
     * CPU layer a chain layer reads, the host's as the CPU's layer order has them then) */
    for (int i = lo; i < hi; i++) if (c->kv_source[i] && c->compress_ratio[i] > 0) need[i] = start / c->compress_ratio[i];
    int pub = m->published_index_k ? m->published_index_layer : -1, last_pub = -1;
    for (int i = lo; i < hi; i++) {
        int r = c->compress_ratio[i];
        if (r <= 0) continue;
        int owner = c->index_owner[i];
        if (c->kv_source[i] && E / r - start / r > 0) { pub = i; last_pub = i; }
        if (E / r > need[owner]) need[owner] = E / r;
        for (int t = 0; t < n; t++) {
            int k = owner;
            if (c->index_source[i] && !tidy) {
                if (m->pub_rows > 0) {
                    int p = published_owner(m, i, start, t);
                    k = p >= 0 ? p : m->pub_before ? m->pub_before_layer : owner;
                } else if (n == 1 && pub >= 0) k = pub;
            }
            f.keyl[(size_t)i * n + t] = k;
            if (c->index_source[i] && (start + t + 1) / r > need[k]) need[k] = (start + t + 1) / r;
        }
    }
    int ok = 1;
    for (int i = 0; i < L && ok; i++) {
        if (!c->kv_source[i]) continue;
        int r = c->compress_ratio[i], host = c->max_positions / r;
        if (need[i] > host) need[i] = host;
        if (!v41c_own(ch, i)) { if (need[i] > 0) ok = v41c_cache(ch, m, i, need[i]); continue; }   /* another layer's keys a chain layer reads */
        int want = need[i] > E / r ? need[i] : E / r;
        ok = v41c_cache(ch, m, i, want > 0 ? want : 1);
    }
    /* what comes back at the end: the window rows, the compressed rows and keys, the groups,
     * a verify's raw compressor rows */
    size_t pw = (size_t)(n < W ? n : W) * hd, pn = 0, *pc = calloc((size_t)L, sizeof(size_t));
    for (int i = lo; ok && pc && i < hi; i++) {
        pc[i] = pn; pn += pw;
        int r = c->compress_ratio[i];
        if (!c->kv_source[i]) continue;
        pn += (size_t)(E / r - start / r) * ((ch->ks.on ? 0 : hd) + c->index_head_dim);   /* split: the rows came back per chunk */
        if (r > 1) { pn += (size_t)2 * r * hd; if (spec) { f.praw[i] = pn; pn += (size_t)2 * n * hd; } }
    }
    int head_kept = !spec && n > 1 && v41c_head_room(ch, m, rows, E);
    ok = ok && pc && (!T || m->main_hidden);
    /* layer by layer (v41c_lw) for a prompt of more chunks than one: its index lists, shared
     * expert rows and candidate blocks come down too */
    int lw = !spec && n > 1 && v41c_lw_on() && !ch->ks.on, lcand = cand_out || (lw && v41c_cand_on(c));
    /* The chunk's rows the free device memory holds now (v41c_rows_free); a scratch the
     * device still refuses: all of it given back and a quarter of the rows tried (half
     * could take the last of the room, the frames' staging needs some), down to one,
     * before the CPU takes over (a verify stays one chunk). */
    int fit = 0, asked = rows;
    if (ok && !spec && n > 1) rows = v41c_rows_free(ch, m, rows, E);
    while (ok && !fit) {
        fit = v41c_scratch(ch, m, rows, E) && v41c_res(&ch->pull, pn, VKC_DOWN) &&
              (!lcand || v41c_res(&ch->cmd, (size_t)rows * c->candidate_topk_blocks, VKC_DOWN)) &&
              ((list_out < 0 && !lw) || v41c_res(&ch->ld, (size_t)rows * LR, VKC_DOWN)) &&
              (!lw || v41c_res(&ch->dsd, (size_t)rows * D, VKC_DOWN));
        if (!fit && (rows == 1 || (spec && (rows + 3) / 4 < n) || vkc_lost())) ok = 0;
        else if (!fit) { v41c_scratch_free(ch); rows = (rows + 3) / 4; }
    }
    f.csB = rows * rd;   /* the compress rows follow the chunk's in ch->cs */
    lw = lw && n > rows;
    if (ok && rows < asked)
        fprintf(stderr, "[VK] %s chain: the free device memory holds chunks of %d rows at %d positions, not %d\n", nmc, rows,
                E, asked);
    if (!ok) {
        fprintf(stderr, "[VK] %s chain: device memory for %d rows at %d positions refused; the CPU runs the layers\n", nmc, rows, E);
        free(f.keyl); free(f.praw); free(need); free(outs); free(pres); free(wl); free(cs_); free(er); free(pc);
        v41c_off(ch);
        return 0;
    }
    if (cand_out) {   /* the CPU's mask, as indexer_run sizes it */
        int width = E / c->compress_ratio[cs];
        if (m->candidate_width != width || m->candidate_rows != n) {
            free(m->candidates);
            m->candidates = xmalloc((size_t)n * (width > 0 ? width : 1), "candidate mask");
            m->candidate_width = width; m->candidate_rows = n;
        }
    }
    if (list_out >= 0 && (m->shared_topk_rows != n || m->shared_topk_width != list_w)) {   /* the CPU's list, as attention_run sizes it */
        free(m->shared_topk);
        m->shared_topk = xmalloc((size_t)n * (list_w > 0 ? list_w : 1) * sizeof(int), "published index list");
        m->shared_topk_rows = n; m->shared_topk_width = list_w;
    }
    vkc_gemm_rows(spec ? 0 : -1);                          /* a verify's rows get a decode step's bits */
    int look = n == 1 && !spec && (v41_lookahead() || v41_lookahead_probe());
    /* a prompt chunk's layer is seconds of device work in one frame, and a decode step's
     * indexer grows with the context: every forward cut by its work */
    int prompt = !spec && n > 1;
    f.merge = n == 1 && !spec && !ch->ks.on && v41c_merge() > 0;
    long long slice_was = prompt ? vkc_slice(v41c_slice()) : vkc_slice_step(v41c_slice());
    VkcStats st0; vkc_stats(&st0);
    if (!prompt && !ch->dsteps) {   /* COLI_VK_CHAIN_PROF: where the turn's decode steps begin */
        vkc_prof_kinds(ch->dprof0, NULL);
        ch->dgb0 = st0.gemv_bytes; ch->dgms0 = st0.gemv_ms;
    }
    if (prompt) { vkc_frame_peak(1); vkt_peak_ms(1); }   /* a decode step's go to its turn's line (v41c_turn) */
    double fwd0 = now_s();
    unsigned long long eb0 = __atomic_load_n(&m->es.expert_bytes, __ATOMIC_RELAXED), sb0 = vkt_stream_bytes();
    VktRawStats rs0;
    vkt_raw_stats(&rs0);
    pp_out(pq);
    if (lw) {
        V41Seg sg = {&f, rows, cand_out, list_out, list_w, all, need, pc, pw, cs_, er, outs, pres, wl};
        int r = v41c_lw(m, ch, h, pre_mix, n, start, &sg);
        if (r < 0) goto lost;
        if (r == 2) {
            fprintf(stderr, "[VK] %s chain: host memory for a prompt of %d rows layer by layer refused; chunk by chunk\n",
                    nmc, n);
            lw = 0;
        }
        if (!r) {   /* stopped: the caller starts the state over (model_reset, v41c_reset) */
            free(f.keyl); free(f.praw); free(need); free(outs); free(pres); free(wl); free(cs_); free(er); free(pc);
            vkc_slice(slice_was);
            return 0;
        }
    }
    for (int c0 = 0; c0 < n && !lw; c0 += rows) {
        /* a served prompt's STOP or CANCEL between two chunks (prompt_break.h): the caller
         * starts the state over, on the host and on the device (model_reset, v41c_reset) */
        if (coli_prompt_break()) {
            free(f.keyl); free(f.praw); free(need); free(outs); free(pres); free(wl); free(cs_); free(er); free(pc);
            return 0;
        }
        int nr = n - c0 < rows ? n - c0 : rows, pb = start + c0, last = c0 + nr == n;
        f.pb = pb; f.nr = nr;
        pq = pp_in(PP_UP);
        v41c_tabs(ch, m, &f, cs_, wl);
        if (!v41c_open(ch, m, &f, c0, h + (size_t)c0 * HD, wl, cs_, NULL, pre_mix)) goto lost;
        if (c0 == 0 && !v41c_sync(ch, m, start, need)) goto lost;
        pp_out(pq);
        for (int i = 0; ch->ks.on && i < L && ok; i++) {   /* the split: each table's window over this chunk's new rows */
            if (ch->sli[i] < 0) continue;
            int r = c->compress_ratio[i], g0 = pb / r;
            VkcKvPart pt = {1, hd, m->L[i].ckv, 0, ch->ckv[i], 0, 0};
            vkc_kv_place(&ch->ks, ch->sli[i], g0, (pb + nr) / r - g0);
            ok = vkc_kv_push(&ch->ks, ch->sli[i], &pt, 1, g0);
        }
        if (!ok) goto lost;
        int pending = 0, top = v41c_top(m, ch, c0, nr, n);
        if (f.merge) { ok = v41c_merged(ch, m, &f, c0, top, cand_out, look, er); pending = top > lo; }
        for (int i = lo; i < top && ok && !f.merge; i++) {
            /* a served prompt's STOP or CANCEL between two layers of a chunk too: a prompt of one chunk has no
             * other place to stop, and the reply an idle prefill reads (V41_IDLE_REPLY) is one chunk: checked
             * between chunks only, the request that stops it waits for all its layers (151 rows: 11 s). The frame
             * the layer before opened goes out as it is and every frame is waited for; the caller starts over as
             * above. A merged decode step (V41_CHAIN_MERGE) is one row and never a served prompt forward. */
            if (i > lo && coli_prompt_break()) {
                if (!vkc_finish()) goto lost;
                free(f.keyl); free(f.praw); free(need); free(outs); free(pres); free(wl); free(cs_); free(er); free(pc);
                vkc_slice(slice_was);
                return 0;
            }
            Layer *l = &m->L[i];
            pp_layer(i);
            pq = pp_in(PP_REC);
            if (pending) { ok = v41c_ffn_post(ch, m, nr); pending = 0; }   /* the FFN branch of the layer before */
            ok = ok && v41c_lead(ch, m, i, &f, er);
            double ta = now_s(), pt = prof_t(nr);
            unsigned long long ls = 0;
            int lk = 0;
            ColiVkTensor *rt = v41c_router(m, i);
            ok = ok && v41c_layer(ch, m, i, &f, rt, cand_out, look, &lk, &ls) && vkc_submit(0);   /* A1 */
            if (ok && lk > 0) ok = v41c_look_take(ch, m, i, lk, ls);
            pp_out(pq);
            /* while it runs, the tier loads the experts this layer will likely stream (a
             * big prompt chunk only) */
            if (ok) {
                pq = pp_in(PP_PF); pp_tier_in();
                vkt_stream_prefetch(i, nr);
                pp_tier_out(1); pp_out(pq);
            }
            pq = pp_in(PP_DEV);
            ok = ok && vkc_finish();
            pp_out(pq);
            m->t_attn += now_s() - ta;
            prof_add(P_DEV, pt);
            if (!ok) break;
            if (ch->ks.on && ch->sli[i] >= 0) {            /* this chunk's new compressed rows into the host's ckv */
                int r = c->compress_ratio[i], g0 = pb / r, np = (pb + nr) / r - g0;
                if (np > 0) memcpy(l->ckv + (size_t)g0 * hd, vkc_ptr(ch->cdn), (size_t)np * hd * sizeof(float));
            }
            if (cand_out && i == cs)   /* the CPU's readers' mask */
                v41c_cand_mask(m, (const int32_t *)vkc_ptr(ch->cmd), pb, nr, c0);
            /* A2: the shared expert, while the host computes the routed experts */
            ok = vkc_begin() && v41c_shared(ch, m, l, nr) && vkc_submit(0);
            double t1 = now_s();
            pt = prof_t(nr);
            moe_run_at(m, l, "layers", i, c->n_routed, c->n_activated, (const float *)vkc_ptr(ch->h2d), nr,
                       ch->host_routed, 0, rt ? (const float *)vkc_ptr(ch->rsc) : NULL);
            prof_add(P_MOE, pt);
            memcpy(vkc_ptr(ch->routed), ch->host_routed, (size_t)nr * D * sizeof(float));
            ch->host_ms += (now_s() - t1) * 1e3;
            ok = ok && vkc_begin();
            pending = 1;
        }
        pp_layer(-1);
        pq = pp_in(PP_DEV);
        if (ok && pending) ok = v41c_ffn_post(ch, m, nr);
        ok = ok && vkc_copy(ch->xd, 0, ch->xs, 0, (size_t)nr * HD) && vkc_copy(ch->hpd, 0, ch->hpf, 0, (size_t)nr * hr) &&
             (list_out < 0 || vkc_copy(ch->ld, 0, ch->list, 0, (size_t)nr * LR));
        for (int i = lo; ok && last && i < hi; i++)   /* what the host's state gets back */
            ok = v41c_pull(ch, m, i, start, E, pc, pw);
        ok = ok && vkc_submit(1);
        pp_out(pq);
        if (!ok) goto lost;
        const float *xd = (const float *)vkc_ptr(ch->xd), *hpd = (const float *)vkc_ptr(ch->hpd);
        for (int s = 0; s < nr; s++) {
            int t = c0 + s;
            if (!all && t != n - 1) continue;
            memcpy(outs + (size_t)(all ? t : 0) * HD, xd + (size_t)s * HD, (size_t)HD * sizeof(float));
            memcpy(pres + (size_t)(all ? t : 0) * H, hpd + (size_t)s * hr, (size_t)H * sizeof(float));
        }
        if (list_out >= 0) v41c_list_down(ch, m, (const int32_t *)vkc_ptr(ch->ld), c0, nr, start, n, list_w);
        for (int k = 0; k < T; k++) {   /* the chain layers' DSpark inputs (the other layers' fill the others) */
            if (!v41c_own(ch, c->spec_targets[k])) continue;
            const float *mh = (const float *)vkc_ptr(ch->mh);
            for (int s = 0; s < nr; s++)
                memcpy(m->main_hidden + ((size_t)(c0 + s) * T + k) * D, mh + ((size_t)s * T + k) * D, (size_t)D * sizeof(float));
        }
    }
    /* every chunk is through: the host's state as the CPU would have left it */
    pq = pp_in(PP_STATE);
    {
        const float *pl = (const float *)vkc_ptr(ch->pull);
        int save = spec && m->rollback_save && n > 1;
        for (int i = lo; i < hi; i++) {
            Layer *l = &m->L[i];
            int q0 = E - W > start ? E - W : start;
            for (int t = 0; t < n; t++) {
                int p = start + t, slot = p % W;
                if (save) {
                    memcpy(l->ring_save + (size_t)t * hd, l->window + (size_t)slot * hd, (size_t)hd * sizeof(float));
                    l->ring_save_pos[t] = l->window_pos[slot];
                }
                if (p < q0) continue;                      /* a later row takes its slot */
                memcpy(l->window + (size_t)slot * hd, pl + pc[i] + (size_t)(p - q0) * hd, (size_t)hd * sizeof(float));
                l->window_pos[slot] = p;
            }
            if (!c->kv_source[i]) continue;
            int r = c->compress_ratio[i], g0 = start / r, np = E / r - g0, ihd = c->index_head_dim, cw = ch->ks.on ? 0 : hd;
            const float *src = pl + pc[i] + pw;
            if (cw) memcpy(l->ckv + (size_t)g0 * hd, src, (size_t)np * hd * sizeof(float));   /* split: back per chunk */
            memcpy(l->ikey + (size_t)g0 * ihd, src + (size_t)np * cw, (size_t)np * ihd * sizeof(float));
            if (r <= 1) continue;
            if (save) {   /* the groups' undo rows, as compressor_run's decode path writes them */
                const float *raw = pl + f.praw[i];
                for (int t = 0; t < n; t++) {
                    int slot = (start + t) % r;
                    memcpy(l->cstate_save_kv + (size_t)t * hd, l->cstate_kv + (size_t)slot * hd, (size_t)hd * sizeof(float));
                    memcpy(l->cstate_save_score + (size_t)t * hd, l->cstate_score + (size_t)slot * hd, (size_t)hd * sizeof(float));
                    l->cstate_save_slot[t] = slot;
                    memcpy(l->cstate_kv + (size_t)slot * hd, raw + (size_t)t * hd, (size_t)hd * sizeof(float));
                    memcpy(l->cstate_score + (size_t)slot * hd, raw + (size_t)(n + t) * hd, (size_t)hd * sizeof(float));
                }
            }
            const float *ring = src + (size_t)np * (cw + ihd);
            memcpy(l->cstate_kv, ring, (size_t)r * hd * sizeof(float));
            memcpy(l->cstate_score, ring + (size_t)r * hd, (size_t)r * hd * sizeof(float));
        }
        if (last_pub >= 0) { m->published_index_k = m->L[last_pub].ikey; m->published_index_layer = last_pub; }
        ch->win_valid = E;
        for (int i = 0; i < L; i++) {
            if (!c->kv_source[i]) continue;
            int r = c->compress_ratio[i];
            if (v41c_own(ch, i)) ch->kv_valid[i] = E / r;
            else if (ch->kv_valid[i] > start / r) ch->kv_valid[i] = start / r;   /* another layer writes its keys from here */
        }
    }
    if (all) { memcpy(h, outs, (size_t)n * HD * sizeof(float)); memcpy(pre_mix, pres, (size_t)n * H * sizeof(float)); }
    else { memcpy(h + (size_t)(n - 1) * HD, outs, (size_t)HD * sizeof(float)); memcpy(pre_mix + (size_t)(n - 1) * H, pres, (size_t)H * sizeof(float)); }
    free(f.keyl); free(f.praw); free(need); free(outs); free(pres); free(wl); free(cs_); free(er); free(pc);
    vkc_slice(slice_was);
    VkcStats st1;
    if (prompt && vkc_finish()) {   /* every frame's span read: what a driver's job timeout measures */
        vkc_stats(&st1);
        /* the experts this forward fetched: read from the files into the expert cache (the
         * expert I/O line's count), and the tier's uploads of streamed ones */
        unsigned long long eb = __atomic_load_n(&m->es.expert_bytes, __ATOMIC_RELAXED) - eb0;
        unsigned long long sb = vkt_stream_bytes() - sb0;
        VktRawStats rs;
        vkt_raw_stats(&rs);
        fprintf(stderr, "[VK] %s chain: a prompt of %d rows at positions %d..%d in chunks of up to %d%s: %llu submissions "
                        "(%llu cut by COLI_VK_CHAIN_SLICE=%lld), the longest %.1f ms on the device; the tier's longest "
                        "batch %.1f ms; %.2f s%s; experts fetched %.1f MB (%.2f MB a row), streamed to the device %.1f MB",
                nmc, n, start, E - 1, rows, lw ? ", layer by layer" : "", st1.frames - st0.frames,
                st1.slices - st0.slices, v41c_slice(), vkc_frame_peak(1), vkt_peak_ms(1), now_s() - fwd0,
                head_kept ? "; the head's copy kept beside it" : "", eb / 1e6, eb / 1e6 / n, sb / 1e6);
        /* COLI_VK_VRAMIO: the streamed experts no fetch counted, read from the drives into the device's memory */
        if (rs.experts > rs0.experts || rs.fallbacks > rs0.fallbacks)
            fprintf(stderr, ", vramio %.1f MB in %llu experts at %.2f GB/s (%llu more through RAM)",
                    (rs.bytes - rs0.bytes) / 1e6, rs.experts - rs0.experts,
                    rs.ms > rs0.ms ? (double)(rs.bytes - rs0.bytes) / (rs.ms - rs0.ms) / 1e6 : 0.0,
                    rs.fallbacks - rs0.fallbacks);
        fprintf(stderr, "\n");
        v41c_mem_report(ch, m, E);
    } else if (!prompt) {   /* a decode step (or a verify): toward its turn's line */
        if (f.merge) vkc_finish();   /* its frames were waited for by their marks: their spans read now */
        vkc_stats(&st1);
        if (!ch->dsteps) ch->dpos0 = start;
        ch->dsteps++; ch->dpos1 = E; ch->dsec += now_s() - fwd0;
        ch->dframes += st1.frames - st0.frames; ch->dslices += st1.slices - st0.slices;
        ch->dwait += st1.wait_ms - st0.wait_ms; ch->ddev += st1.frame_ms - st0.frame_ms;
        ch->dbytes += st1.gemv_bytes - st0.gemv_bytes;
        ch->dmarks += st1.marks - st0.marks; ch->dmiss += st1.mark_misses - st0.mark_misses;
    }
    if (prompt) v41c_trim(ch);
    pp_out(pq);
    ch->forwards++;
    return ch->n;
lost:   /* a frame failed: the device is gone (or would not take a command) */
    free(f.keyl); free(f.praw); free(need); free(outs); free(pres); free(wl); free(cs_); free(er); free(pc);
    vkc_slice(slice_was);
    if (!vkc_lost()) { vkc_finish(); coli_vk_mark_lost_dev(ch->d); }
    *lost = 1;
    return 0;
}
/* The devices' layers (every layer, or the primary's first n of a partial chain and the
 * second device's after them) for n rows of streams h (positions start..), as
 * v41c_forward_seg describes, from layer 0. Returns the layers that ran: the caller's CPU
 * loop runs the others from there. 0 = not taken: the CPU runs every layer, h and pre_mix
 * untouched. */
static int v41c_forward(Model *m, float *h, float *pre_mix, int n, int start, int spec, int all) {
    V41Chain *ch = g_v41c, *ch2 = g_v41c2;
    if (!g_vk_chain || !ch || !ch->ok || ch->failed || g_trace) return 0;
    if (g_vk_chain == COLI_VK_CHAIN_PREFILL && n <= 2) return 0;
    if (ch2 && (!ch2->ok || ch2->failed || ch2->lo != ch->lo + ch->n)) ch2 = NULL;
    int lost2 = 0;
    if (ch2) { vkc_device(1); lost2 = vkc_lost(); vkc_device(0); }
    if (vkc_lost() || lost2) {
        for (int d = 0; d < 2; d++) if (v41c_of(d)) v41c_of(d)->failed = 1;
        g_vk_chain = 0;
        return 0;
    }
    int lost = 0;
    int r = v41c_forward_seg(m, ch, h, pre_mix, n, start, spec, all, &lost);
    if (!r) {
        if (lost) {
            for (int d = 0; d < 2; d++) if (v41c_of(d)) v41c_of(d)->failed = 1;
            g_vk_chain = 0;
            fprintf(stderr, "[VK] deepseek_v41 chain: the device was lost; the CPU runs this forward again and from here on "
                            "(the host's state is current: there is nothing to rebuild)\n");
        }
        return 0;
    }
    if (!ch2) return r;
    vkc_device(1);
    int r2 = v41c_forward_seg(m, ch2, h, pre_mix, n, start, spec, all, &lost);
    vkc_device(0);
    if (r2) return r + r2;
    /* not taken there: the CPU runs its layers from the streams the primary handed over
     * (the second device's watermarks follow) */
    v41c_lower_one(m, ch2, start);
    if (lost) {
        for (int d = 0; d < 2; d++) if (v41c_of(d)) v41c_of(d)->failed = 1;
        g_vk_chain = 0;
        fprintf(stderr, "[VK] deepseek_v41 dev2 chain: the device was lost; the CPU runs its layers, and every layer from the next "
                        "forward on (the host's state is current: there is nothing to rebuild)\n");
    }
    return r;
}

/* A turn's decode steps (each forward of one row, or a verify's, since the last call), as
 * a prompt's line has its frames: the submissions and the longest on the device, which
 * includes the frames between the steps (the head's, the lookahead's, the shared expert's). */
static void v41c_turn(void) {
    for (int d = 0; d < 2; d++) {
        V41Chain *ch = v41c_of(d);
        if (!ch || !ch->ok || !ch->dsteps) continue;
        int was = vkc_device(d);
        double peak = vkc_finish() ? vkc_frame_peak(1) : 0.0;
        fprintf(stderr, "[VK] %s chain: a decode turn of %llu steps at positions %d..%d: %llu submissions (%llu cut by "
                        "COLI_VK_CHAIN_SLICE=%lld), the longest %.1f ms on the device; the tier's longest batch %.1f ms; "
                        "%.2f s\n", v41c_name(ch), ch->dsteps, ch->dpos0, ch->dpos1 - 1, ch->dframes, ch->dslices,
                v41c_slice(), peak, d ? 0.0 : vkt_peak_ms(1), ch->dsec);
        /* The steps' device time apart: what a step submits, how long the host waited for the
         * device (fences and marks), how long its frames ran there (their timestamps), and the
         * weights the GEMVs read in that time: a floor of their rate, the frames hold the
         * attention's other ops too. The head's frame between two steps is in neither. */
        double ns = (double)ch->dsteps;
        fprintf(stderr, "[VK] %s chain: a decode step (V41_CHAIN_MERGE=%d): %.1f submissions, %.2f ms waiting for the "
                        "device, %.2f ms of frames on the device, GEMVs over %.2f GiB of weights (%.0f GB/s of the "
                        "frames' time); %llu waits on marks inside a frame, %llu shown late\n",
                v41c_name(ch), v41c_merge(),
                ch->dframes / ns, ch->dwait / ns, ch->ddev / ns, ch->dbytes / ns / 1073741824.0,
                ch->ddev > 0 ? ch->dbytes / 1e9 / (ch->ddev / 1e3) : 0.0, ch->dmarks, ch->dmiss);
        double pm[VKC_PROF_KINDS];
        const char *pn[VKC_PROF_KINDS];
        int nk = vkc_prof_kinds(pm, pn);
        if (nk) {   /* COLI_VK_CHAIN_PROF: the same time by kind of op, and the GEMVs' own rate */
            VkcStats st; vkc_stats(&st);
            double gms = st.gemv_ms - ch->dgms0, gb = st.gemv_bytes - ch->dgb0;
            fprintf(stderr, "[VK] %s chain: a decode step's device time by op, the head's GEMV in it "
                            "(COLI_VK_CHAIN_PROF):", v41c_name(ch));
            for (int k = 0; k < nk; k++)
                if (pm[k] > ch->dprof0[k]) fprintf(stderr, " %s %.2f ms |", pn[k], (pm[k] - ch->dprof0[k]) / ns);
            fprintf(stderr, " the GEMVs' %.2f GiB of weights in %.2f ms: %.0f GB/s\n", gb / ns / 1073741824.0, gms / ns,
                    gms > 0 ? gb / 1e9 / (gms / 1e3) : 0.0);
        }
        ch->dsteps = ch->dframes = ch->dslices = ch->dmarks = ch->dmiss = 0;
        ch->dsec = ch->dwait = ch->ddev = ch->dbytes = 0;
        vkc_device(was);
    }
}
static void v41c_report(void) {
    for (int d = 0; d < 2; d++) {
        V41Chain *ch = v41c_of(d);
        if (!ch || !ch->ok || !ch->forwards) continue;
        int was = vkc_device(d);
        VkcStats st; vkc_stats(&st);
        fprintf(stderr, "[VK] %s chain: %llu forwards, %llu frames (%llu ops, %llu matmuls, %llu tiled GEMM), "
                        "%.1f ms waiting for the device, %.1f ms of routed experts on the host, %.1f MiB on the device, "
                        "%llu frames cut by COLI_VK_CHAIN_SLICE, the longest frame %.1f ms; "
                        "%llu coalesced attentions (chain_dsattn), %llu tiled wo_a (chain_hgemm), "
                        "%llu indexer scores spread over the keys (chain_dsv4 mode 10), %llu fp8 GEMVs (chain_gemv, "
                        "chain_hgemv mode 2); %llu attentions of a step's few rows (chain_dsattd, "
                        "COLI_VK_DSV41_ATTN_DEC), %llu mHC ops on chain_mhcd (COLI_VK_MHC_DEC), "
                        "%llu tiled prompt attentions (chain_mqattn)\n",
                v41c_name(ch), ch->forwards, st.frames, st.ops, st.matmuls, st.gemms, st.wait_ms, ch->host_ms,
                st.dev_bytes / 1048576.0, st.slices, st.frame_max_ms, st.ds_attn, st.hgemms, st.ds_score, st.fp8_gemvs,
                st.ds_attn_dec, st.mhc_dec, st.mq_attn);
        if (!d && (g_v41c_heads || g_v41c_head_parks))
            fprintf(stderr, "[VK] %s chain: the head on the device for %llu forwards (%llu uploads; given up %llu times "
                            "for a prompt's scratch; %llu copies outside VRAM made again)\n", v41c_name(ch), g_v41c_heads,
                    g_v41c_head_ups, g_v41c_head_parks, g_v41c_head_off);
        vkc_kv_report(&ch->ks);
        vkc_prof_print();
        vkc_device(was);
    }
}

/* COLI_VK_CHAIN at startup, before the tier sizes itself (the trunk's device copies count
 * as used): the decision, the pipelines, the tensors. */
static int g_v41c_decision = -1;
static int v41c_decide(Model *m) {   /* once: early when the trunk may live on the device only */
    if (g_v41c_decision >= 0) return g_v41c_decision;
    if (!g_vk_ready) return 0;
    int tier_on = vkt_wanted() && m->c.n_routed > 0;
    g_v41c_decision = coli_vk_chain_decide("deepseek_v41", tier_on, COLI_VK_CHAIN_UNMEASURED);
    if (g_v41c_decision && g_v41_mux_slots > 1) {
        g_v41c_decision = 0;
        fprintf(stderr, "[VK] deepseek_v41: KV_SLOTS=%d: the dense chain is off (it keeps one conversation's state on the device); "
                        "the expert tier runs every conversation's experts\n", g_v41_mux_slots);
    }
    return g_v41c_decision;
}
static void v41c_start(Model *m) {
    if (!g_vk_ready) return;
    int on = v41c_decide(m);
    if (on && v41c_fit_now(m) && g_v41_fit.n < 1) {   /* the fit's line said so: nothing of the chain on the device */
        vkc_fit_placed("deepseek_v41", &g_v41_fit);
        return;
    }
    const char *no = NULL;
    if (on && !(g_v41c_inited = vkc_init())) no = "the chain's pipelines did not come up";
    if (on && !no && !(vkc_mla_ready() && vkc_mhc_ready() && vkc_dsv4_ready()))
        no = "the MLA, mHC or DeepSeek shaders are missing (chain_hgemv, chain_mhc, chain_dsv4)";
    if (no) fprintf(stderr, "[VK] deepseek_v41: %s: the dense chain stays off\n", no);
    if (!on || no) return;
    int n0 = g_v41_fit.n;
    if (!v41c_setup(m)) return;
    g_vk_chain = on;
    if (g_v41c_fit2_on) {
        vkc_device(1);
        if (g_v41c->n < n0) {
            /* the primary placed fewer layers than its fit: the second device's would not
             * follow them, so they stay on the CPU too */
            fprintf(stderr, "[VK] deepseek_v41 chain: the primary device stopped before layer %d; layers %d..%d stay on the CPU, "
                            "not on the second device\n", n0, n0, n0 + g_v41c_fit2.n - 1);
            g_v41c_fit2_on = 0;
            vkc_shutdown();
        } else if (!v41c_setup_dev(m, 1)) { g_v41c_fit2_on = 0; vkc_shutdown(); }
        vkc_device(0);
    }
}
/* After the tier's: at exit the report, then the chain goes, then the device. */
static void v41c_atexit(void) {
    if (!g_v41c_inited) return;
    atexit(vkc_shutdown_all);
    atexit(v41c_report);
}

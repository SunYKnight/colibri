/* hy4f_chain.h -- Hy4-flash's layers as a dense chain on the Vulkan device (vk_chain.h),
 * for hy4f.c, which includes it once (without COLI_VULKAN: stubs).
 *
 * A forward's rows (a decode step's one; a prompt's block of up to HY4F_BLOCK rows in chunks
 * of HY4F_CHAIN_ROWS) run layer by layer: every chunk of layer i, then the host's part of
 * layer i for all the rows, then layer i + 1.
 *   device, a frame a chunk: the FFN branch of the MoE layer before written into the streams
 *     (routed_up of the host's routed sum, the shared expert, post_ffw_norm, the FFN site's
 *     post gates); the refusal directions (HY4F_ABLATE); the Engram gate (the host's n-gram
 *     rows normed per head, engram_kv and its bias, the signal's norm); the attention site
 *     (hc_attn_fn, the mix, the streams collapsed, attn_norm); the gated MLA: q_a, its norm,
 *     q_b, kv_a, the latent norm, RoPE, the new key rows into the layer's keys, k_b absorbed
 *     into the queries; on a sparse layer the indexer (its key rows, value and gate rows, the
 *     groups the chunk completes pooled, normed and roped, its queries and head weights, the
 *     groups each row keeps: vkc_hy4_select); the attention with the sinks over each row's
 *     list (a sliding layer's window, a sparse layer's groups and its open one), v_b with the
 *     sigmoid gate, attn_output, post_attention_norm and the write back; the FFN site; then a
 *     dense layer's FFN and its write back, or a MoE layer's router logits, its latent rows
 *     (routed_down) and the shared expert.
 *   host, once every chunk of the layer ran: the routing and the routed experts of all the
 *     forward's rows at once (moe_mix: the expert tier's batches, the CPU's share), so a cold
 *     expert is fetched once a layer a forward however many chunks the block has.
 *   device, after the last layer: the head (the last row's streams collapsed by output_hc,
 *     output_norm, the output matrix) when every layer and the head are there; else the
 *     streams come back and the CPU runs the layers after the chain's (a partial chain,
 *     vkc_fit; COLI_VK_CHAIN_LAYERS=n) and the head.
 * The arithmetic is the CPU's in float, its sums in other orders and without the CPU's int8
 * activations, so the logits agree to rounding (tests/test_hy4f_tiny.py).
 *
 * State: the host's stays canonical (the state file, a reused prefix, a lost device). Every
 * layer's new key rows, an indexer's value and gate rows and pooled keys come back once the
 * layer's frames are through. The device mirrors them behind watermarks that every host
 * write lowers (hyc_lower: a CPU forward, a truncation): a sliding layer's keys in a ring of
 * n_swa + HY4F_CHAIN_ROWS rows (no chunk overwrites a row its rows still read), a sparse
 * layer's keys and pooled keys whole, grown with the context. A frame that fails turns the
 * chain off: the forward runs again on the CPU from its input, which the chain leaves as it
 * was until the end.
 *
 * Frames are cut by their work (COLI_VK_CHAIN_SLICE, vkc_slice, 2^35 unless set): amdgpu
 * resets a job past its timeout (2 s by default). COLI_VK_CHAIN=0 keeps the layers on the
 * CPU, 2 runs prompts only. The chain declines HY4F_DUMP's forwards (the CPU's trace). */
#ifndef HY4F_CHAIN_H
#define HY4F_CHAIN_H
#ifdef COLI_VULKAN
#include "vk_chain.h"

typedef struct {
    ColiVkTensor *q_a, *q_b, *kv_a, *k_b, *v_b, *gate, *out, *hca, *hcf;
    ColiVkTensor *ix_k, *ix_v, *ix_g, *ix_q, *ix_w, *en_kv;
    ColiVkTensor *f_gate, *f_up, *f_down, *router, *r_down, *r_up;   /* f_*: the dense FFN or the shared expert */
    /* the layer's vectors in the parameter buffer (floats) */
    int o_an, o_fn, o_qn, o_kn, o_sink, o_pan, o_pfn, o_hca, o_hcf;
    int o_ikn, o_ape, o_cn, o_eg, o_ehs, o_ekb, o_elk, o_epg;
    VkcBuf *keys;    /* a sliding layer's ring of Wd rows, else every position's row */
    VkcBuf *pools;   /* an indexer's pooled keys, every complete group */
    int kcap, kvalid;   /* rows held; positions [0, kvalid) current (no ring) */
    int rlo, rhi;       /* the ring: positions [rlo, rhi) current */
    int pcap, pvalid;   /* groups held; groups [0, pvalid) current */
} HcL;

typedef struct {
    int on, prompts_only, n;   /* layers 0..n-1 on the device */
    int R, B, W, Wd, LW;       /* chunk rows, block rows, window, ring rows, a sparse row's list */
    int ff, nhm, ew, sc_row;
    HcL *L;
    VkcBuf *prm, *dir;
    int o_onorm, o_ohc;
    ColiVkTensor *ohc, *head;
    const float *inv_swa, *inv_full;
    /* the block's rows */
    VkcBuf *xs, *pf, *sh, *mixu, *lgd, *rind, *kd, *vd, *gd, *pld, *cs, *wl, *vv, *vgt, *hl, *xd, *hn;
    /* a chunk's rows */
    VkcBuf *mix, *pre, *pa, *col, *h, *qa, *q, *kv, *qcat, *att, *gt, *av, *y, *fg, *fu, *ik, *iq, *iw, *sc, *sl;
    VkcBuf *er, *ekv, *sig;
    float *hm;   /* the host's routed sums of a block */
    unsigned long long fwd, rows, heads;
    double t_dev, t_host;
    VkcFit fit;
} HyChain;

#define HYC_HEAD_ROWS 4   /* the rows a forward's head takes at most (a verify's) */

static HyChain g_hc;

/* COLI_VK_CHAIN_SLICE: the weighted multiply-adds one submission takes (vkc_slice) */
static long long hyc_slice(void) {
    static long long v = -1;
    if (v < 0) { const char *e = getenv("COLI_VK_CHAIN_SLICE"); v = e && *e ? atoll(e) : 1LL << 35; if (v < 0) v = 0; }
    return v;
}

/* ---- the matrices -------------------------------------------------------------------- */
/* A matrix's device form: Q8_0 as int8 codes and an f32 scale per 32 (13, the same numbers, the
 * codes 16-byte aligned: the decode GEMV reads them at chain_gemv.comp's 16 bytes a lane, where
 * the file's 34-byte blocks took chain_gemv_bd's unaligned words at about half the memory's
 * rate; a prompt's rows go to chain_gemm_q8.comp either way); HY4F_Q8_SPLIT=15 keeps the file's
 * f16 scales two a word (15: 0.5 GB of device memory less, about 270 more tier experts, where
 * the device has those shaders; an RX 6900 XT measured decode at 10.6K 11.35 -> 9.6-9.8 tok/s
 * with it, the CPU's expert steps 35 -> 50 ms a token, cause not found), HY4F_Q8_SPLIT=0 the
 * blocks; any other GGUF block type as its blocks (100 + type), f32 10, bf16 11, f16 14; for the
 * per-head reader (vkc_mla_hgemm) Q8_0 as 13 and any other type as floats. -1: none. */
static int hyc_fmt(int t, int I, int hgemv, int *gs) {
    const int b = gq_r16_base(t), base = b >= 0 ? b : t;
    *gs = 0;
    if (base == GQ_F32) return 10;
    if (base == GQ_Q8_0 && I % 32 == 0 && (hgemv || env_int("HY4F_Q8_SPLIT", 1))) {
        *gs = 32;
        return !hgemv && env_int("HY4F_Q8_SPLIT", 1) == 15 && vkc_i8h_ready() ? 15 : 13;
    }
    if (hgemv) return 10;
    if (base == GQ_BF16) return 11;
    if (base == GQ_F16) return 14;
    const int be = coli_vk_block_elems(100 + base);
    return be > 0 && I % be == 0 ? 100 + base : -1;
}

/* the device bytes of a matrix (vkc_fit), and its payload; 0 when it has no device form */
static size_t hyc_mat_bytes(const Mat *w, int hgemv, size_t *payload) {
    int gs, fmt = hyc_fmt(w->t, w->cols, hgemv, &gs);
    if (fmt < 0) return 0;
    if (payload) *payload += coli_vk_tensor_payload(fmt, w->cols, w->rows, gs);
    return vkc_fit_tensor(fmt, w->cols, w->rows, gs);
}

/* A matrix on the device, its file rows (a 16-row interleave undone); NULL refused. */
static ColiVkTensor *hyc_up(const Mat *w, int hgemv) {
    int gs, fmt = hyc_fmt(w->t, w->cols, hgemv, &gs);
    if (fmt < 0 || !w->w) return NULL;
    const int b = gq_r16_base(w->t), base = b >= 0 ? b : w->t, I = w->cols, O = w->rows;
    const int64_t rb = gq_row_bytes(base, I);
    const uint8_t *src = w->w;
    uint8_t *file = NULL;
    void *conv = NULL;
    float *sc = NULL;
    int ok = rb > 0 && !(b >= 0 && O % 16);
    if (ok && b >= 0) {
        if (!(file = (uint8_t *)malloc((size_t)(rb * O)))) ok = 0;
        else { gq_r16_unpack(w->t, file, w->w, O, I); src = file; }
    }
    const void *weights = src;
    if (ok && (fmt == 13 || fmt == 15)) {   /* Q8_0: the codes and the scales apart */
        const int nb = I / 32;
        int8_t *q = (int8_t *)malloc((size_t)O * I);
        sc = (float *)malloc(sizeof(float) * (fmt == 15 ? ((size_t)O * nb + 1) / 2 : (size_t)O * nb));
        uint16_t *h16 = (uint16_t *)sc;
        if (!q || !sc) { free(q); ok = 0; }
        else {
            if (fmt == 15 && (O * nb) % 2) h16[(size_t)O * nb] = 0;
            for (int r = 0; r < O; r++)
                for (int k = 0; k < nb; k++) {
                    const uint8_t *blk = src + (size_t)r * rb + (size_t)k * 34;
                    uint16_t h; memcpy(&h, blk, 2);
                    if (fmt == 15) h16[(size_t)r * nb + k] = h;
                    else sc[(size_t)r * nb + k] = gq_f16(h);
                    memcpy(q + (size_t)r * I + (size_t)k * 32, blk + 2, 32);
                }
            weights = conv = q;
        }
    } else if (ok && fmt == 10 && base != GQ_F32) {
        float *f = (float *)malloc(sizeof(float) * (size_t)O * I);
        if (!f) ok = 0;
        else {
            for (int r = 0; r < O; r++) gq_dequant_row(base, src + (size_t)r * rb, f + (size_t)r * I, I);
            weights = conv = f;
        }
    }
    ColiVkTensor *t = NULL;
    if (ok && !coli_vk_tensor_ensure(&t, weights, sc, fmt, I, O, gs)) t = NULL;
    free(file); free(conv); free(sc);
    return t;
}

/* ---- the host's writes: the device's copies follow -------------------------------------- */
static void hyc_lower(Model *m, int pos) {
    HyChain *ch = &g_hc;
    if (!ch->L) return;
    for (int il = 0; il < ch->n; il++) {
        HcL *cl = &ch->L[il];
        if (cl->kvalid > pos) cl->kvalid = pos;
        if (cl->rhi > pos) cl->rhi = pos;
        if (m->c.kpool && cl->pvalid > pos / m->c.kpool) cl->pvalid = pos / m->c.kpool;
    }
}

/* the prompt rows a forward takes: the chain's block when it runs the layers */
static int hyc_block(Model *m, int def) { (void)m; return g_hc.on ? g_hc.B : def; }

/* ---- setup ------------------------------------------------------------------------------- */
static const char *hyc_unsupported(const Model *m) {
    const Cfg *c = &m->c;
    const int kw = c->kv_rank + c->n_rot;
    if (kw % 32 || kw > 576) return "a key row past 576 floats or not a multiple of 32";
    if (c->n_swa > 3072) return "a window past 3072 positions";
    for (int il = 0; il < c->n_layer; il++) {
        const Layer *l = &m->L[il];
        if (!l->swa && !l->has_idx) return "a full-attention layer without an indexer";
    }
    if (c->kpool) {
        if (c->idx_nh > 64 || c->idx_nh * c->idx_hd > 4096) return "an indexer past 64 heads or 4096 query floats";
        if ((c->idx_top + 1) * c->kpool > 3072) return "an indexer's top-k past 3072 positions";
    }
    if (c->n_rot > 128) return "a rope part past 128 floats";
    return NULL;
}

/* The layer's matrices as vkc_fit counts them: device bytes, *pay their payload; 0 when one
 * has no device form */
static size_t hyc_layer_mats(const Model *m, int il, size_t *pay) {
    const Layer *l = &m->L[il];
    const Mat *gm[] = { &l->q_a, &l->q_b, &l->kv_a, &l->gate, &l->out, &l->hc_attn.f, &l->hc_ffn.f };
    size_t b = 0, one;
    int bad = 0;
    for (size_t i = 0; i < sizeof gm / sizeof *gm; i++) { b += one = hyc_mat_bytes(gm[i], 0, pay); bad |= !one; }
    b += one = hyc_mat_bytes(&l->k_b, 1, pay); bad |= !one;
    b += one = hyc_mat_bytes(&l->v_b, 1, pay); bad |= !one;
    if (l->has_idx) {
        const Mat *im[] = { &l->ix.k, &l->ix.value, &l->ix.gate, &l->ix.q_b, &l->ix.proj };
        for (size_t i = 0; i < sizeof im / sizeof *im; i++) { b += one = hyc_mat_bytes(im[i], 0, pay); bad |= !one; }
    }
    if (m->c.eng_of[il] >= 0) { b += one = hyc_mat_bytes(&l->en.kv, 0, pay); bad |= !one; }
    const Mat *fm[] = { l->moe ? &l->sh_gate : &l->ffn_gate, l->moe ? &l->sh_up : &l->ffn_up, l->moe ? &l->sh_down : &l->ffn_down };
    for (int i = 0; i < 3; i++) { b += one = hyc_mat_bytes(fm[i], 0, pay); bad |= !one; }
    if (l->moe) {
        const Mat *mm_[] = { &l->gate_inp, &l->routed_down, &l->routed_up };
        for (int i = 0; i < 3; i++) { b += one = hyc_mat_bytes(mm_[i], 0, pay); bad |= !one; }
    }
    return bad ? 0 : b;
}

static int hyc_layer_up(Model *m, int il) {
    const Layer *l = &m->L[il];
    HcL *cl = &g_hc.L[il];
    int ok = (cl->q_a = hyc_up(&l->q_a, 0)) && (cl->q_b = hyc_up(&l->q_b, 0)) && (cl->kv_a = hyc_up(&l->kv_a, 0)) &&
             (cl->k_b = hyc_up(&l->k_b, 1)) && (cl->v_b = hyc_up(&l->v_b, 1)) && (cl->gate = hyc_up(&l->gate, 0)) &&
             (cl->out = hyc_up(&l->out, 0)) && (cl->hca = hyc_up(&l->hc_attn.f, 0)) && (cl->hcf = hyc_up(&l->hc_ffn.f, 0));
    if (ok && l->has_idx)
        ok = (cl->ix_k = hyc_up(&l->ix.k, 0)) && (cl->ix_v = hyc_up(&l->ix.value, 0)) && (cl->ix_g = hyc_up(&l->ix.gate, 0)) &&
             (cl->ix_q = hyc_up(&l->ix.q_b, 0)) && (cl->ix_w = hyc_up(&l->ix.proj, 0));
    if (ok && m->c.eng_of[il] >= 0) ok = (cl->en_kv = hyc_up(&l->en.kv, 0)) != NULL;
    if (ok && l->moe)
        ok = (cl->f_gate = hyc_up(&l->sh_gate, 0)) && (cl->f_up = hyc_up(&l->sh_up, 0)) && (cl->f_down = hyc_up(&l->sh_down, 0)) &&
             (cl->router = hyc_up(&l->gate_inp, 0)) && (cl->r_down = hyc_up(&l->routed_down, 0)) &&
             (cl->r_up = hyc_up(&l->routed_up, 0));
    else if (ok)
        ok = (cl->f_gate = hyc_up(&l->ffn_gate, 0)) && (cl->f_up = hyc_up(&l->ffn_up, 0)) && (cl->f_down = hyc_up(&l->ffn_down, 0));
    if (ok && l->swa) {
        cl->kcap = g_hc.Wd;
        ok = vkc_reserve(&cl->keys, sizeof(float) * (size_t)g_hc.Wd * (m->c.kv_rank + m->c.n_rot), VKC_DEV);
    }
    return ok;
}

static void hyc_layer_free(HcL *cl) {
    ColiVkTensor **t[] = { &cl->q_a, &cl->q_b, &cl->kv_a, &cl->k_b, &cl->v_b, &cl->gate, &cl->out, &cl->hca, &cl->hcf,
                           &cl->ix_k, &cl->ix_v, &cl->ix_g, &cl->ix_q, &cl->ix_w, &cl->en_kv, &cl->f_gate, &cl->f_up,
                           &cl->f_down, &cl->router, &cl->r_down, &cl->r_up };
    VkcBuf **b[] = { &cl->keys, &cl->pools };
    vkc_layer_free(t, (int)(sizeof t / sizeof *t), b, 2);
}

/* Every buffer of the chain but the layers' state: reserved, or with count set only counted
 * (the device's own, VKC_DEV, as vkc_fit takes them). */
static int hyc_bufs(const Model *m, size_t *count) {
    const Cfg *c = &m->c;
    HyChain *ch = &g_hc;
    const size_t n = (size_t)c->n_embd, HD = HY_HC * n, R = (size_t)ch->R, B = (size_t)ch->B;
    const size_t kw = (size_t)(c->kv_rank + c->n_rot), kp = (size_t)(c->kpool ? c->kpool : 1);
    const size_t ih = (size_t)(c->idx_hd ? c->idx_hd : 1), inh = (size_t)(c->idx_nh ? c->idx_nh : 1);
    const size_t nh = (size_t)ch->nhm, kl = (size_t)c->key_len, vl = (size_t)c->val_len, nr = (size_t)c->n_rot;
    struct { VkcBuf **b; size_t f; int k; } t[] = {
        { &ch->xs, B * HD, VKC_DEV }, { &ch->pf, B * HY_HC, VKC_DEV }, { &ch->sh, B * n, VKC_DEV },
        { &ch->mixu, B * (size_t)c->n_lat, VKC_UP }, { &ch->lgd, B * (size_t)c->n_expert, VKC_DOWN },
        { &ch->rind, B * (size_t)c->n_lat, VKC_DOWN }, { &ch->kd, B * kw, VKC_DOWN }, { &ch->vd, B * ih, VKC_DOWN },
        { &ch->gd, B * ih, VKC_DOWN }, { &ch->pld, (B / kp + 2) * ih, VKC_DOWN },
        { &ch->cs, (2 * B + B / kp + 2) * nr, VKC_DEV }, { &ch->wl, B * (size_t)(ch->W + 1), VKC_DEV },
        { &ch->vv, (B + kp) * ih, VKC_DEV }, { &ch->vgt, (B + kp) * ih, VKC_DEV },
        { &ch->hl, (size_t)HYC_HEAD_ROWS * c->n_vocab, VKC_DOWN }, { &ch->hn, B * n, VKC_DOWN },
        { &ch->mix, R * 2 * HY_HC, VKC_DEV }, { &ch->pre, R * HY_HC, VKC_DEV }, { &ch->pa, R * HY_HC, VKC_DEV },
        { &ch->col, R * n, VKC_DEV }, { &ch->h, R * n, VKC_DEV }, { &ch->qa, R * (size_t)c->q_lora, VKC_DEV },
        { &ch->q, R * nh * kl, VKC_DEV }, { &ch->kv, R * kw, VKC_DEV }, { &ch->qcat, R * nh * kw, VKC_DEV },
        { &ch->att, R * nh * kw, VKC_DEV }, { &ch->gt, R * nh * vl, VKC_DEV }, { &ch->av, R * nh * vl, VKC_DEV },
        { &ch->y, R * n, VKC_DEV }, { &ch->fg, R * (size_t)ch->ff, VKC_DEV }, { &ch->fu, R * (size_t)ch->ff, VKC_DEV },
        { &ch->ik, R * ih, VKC_DEV }, { &ch->iq, R * inh * ih, VKC_DEV }, { &ch->iw, R * inh, VKC_DEV },
        { &ch->sl, R * (size_t)ch->LW, VKC_DEV }, { &ch->er, R * (size_t)ch->ew, VKC_DEV },
        { &ch->ekv, R * (HY_HC + 1) * n, VKC_DEV }, { &ch->sig, R * n, VKC_DEV },
    };
    for (size_t i = 0; i < sizeof t / sizeof *t; i++) {
        const size_t bytes = (t[i].f ? t[i].f : 1) * sizeof(float);
        if (count) { if (t[i].k == VKC_DEV) *count += vkc_fit_buf(bytes); }
        else if (!vkc_reserve(t[i].b, bytes, t[i].k)) return 0;
    }
    return 1;
}

static void hyc_report(void) {
    HyChain *ch = &g_hc;
    if (!ch->fwd) return;
    VkcStats st;
    vkc_stats(&st);
    fprintf(stderr, "[VK] hy4f chain: %llu forwards, %llu rows; %.2fs on the device and recording, %.2fs host experts; "
                    "%llu frames, %llu slices, longest frame %.0f ms; head on the device %llu times\n",
            ch->fwd, ch->rows, ch->t_dev, ch->t_host, st.frames, st.slices, vkc_frame_peak(0), ch->heads);
    vkc_prof_print();
}

/* COLI_VULKAN=1, the device open, before the tier sizes itself: the decision, the fit, the
 * matrices and the chain's buffers. */
static void hyc_start(Model *m) {
    const Cfg *c = &m->c;
    HyChain *ch = &g_hc;
    const int L = c->n_layer, n = c->n_embd, kw = c->kv_rank + c->n_rot;
    const int dec = coli_vk_chain_decide("hy4f", vkt_wanted(), COLI_VK_CHAIN_UNMEASURED);
    if (!dec) return;
    const char *why = hyc_unsupported(m);
    if (!why) {
        if (!vkc_init()) why = "the chain's pipelines did not come up";
        else atexit(vkc_shutdown_all);
    }
    if (!why && !(vkc_mla_ready() && vkc_mhc_ready() && vkc_dsv4_ready() && vkc_hy4_ready()))
        why = "the MLA, mHC, DeepSeek or Hy4 shaders are missing (chain_hgemv, chain_mhc, chain_dsv4, chain_hy4)";
    if (why) { fprintf(stderr, "[VK] hy4f: %s: the dense chain stays off\n", why); return; }
    ch->R = env_int("HY4F_CHAIN_ROWS", 256);
    if (ch->R < 1) ch->R = 1;
    /* the block: its host rows (the streams, the experts' inputs and outputs) from the room
     * the expert cache leaves (expert_cap_auto's 3 GB), half of it */
    const double row_host = 4.0 * (6.0 * n + (double)c->eng_n * c->eng_cols * c->eng_hd + c->n_expert +
                                   (3.0 + c->n_used) * c->n_lat + kw + 2.0 * c->idx_hd) + 64;
    int bmax = (int)(1.5e9 / row_host);
    ch->B = env_int("HY4F_BLOCK", 4096);
    if (ch->B > bmax) ch->B = bmax;
    if (ch->B < 1) ch->B = 1;
    if (ch->R > ch->B) ch->R = ch->B;
    ch->W = c->n_swa;
    ch->Wd = c->n_swa + ch->R;
    ch->LW = c->kpool ? 1 + (c->idx_top + 1) * c->kpool : 1;   /* a sparse row's count and slots */
    ch->ew = c->eng_n ? c->eng_cols * c->eng_hd : 1;
    for (int il = 0; il < L; il++) {
        const Layer *l = &m->L[il];
        const int ff = l->moe ? l->sh_gate.rows : l->ffn_gate.rows;
        if (ff > ch->ff) ch->ff = ff;
        if (l->nh > ch->nhm) ch->nhm = l->nh;
        if (l->swa) ch->inv_swa = l->inv_freq; else ch->inv_full = l->inv_freq;
    }
    if (!ch->inv_swa) ch->inv_swa = ch->inv_full;
    if (!ch->inv_full) ch->inv_full = ch->inv_swa;
    /* the fit: each layer's matrices and its ring, the buffers, the head */
    size_t *per = (size_t *)calloc((size_t)L, sizeof(size_t)), *pay = (size_t *)calloc((size_t)L, sizeof(size_t));
    if (!per || !pay) die("out of memory");
    int nfit = L;
    for (int il = 0; il < L; il++) {
        per[il] = hyc_layer_mats(m, il, &pay[il]);
        if (!per[il]) { if (nfit == L) nfit = il; continue; }
        if (m->L[il].swa) per[il] += vkc_fit_buf(sizeof(float) * (size_t)ch->Wd * kw);
    }
    if (nfit < 1) {
        fprintf(stderr, "[VK] hy4f: layer 0's matrices have no device form: the dense chain stays off\n");
        free(per); free(pay);
        return;
    }
    size_t fixed = 0;
    hyc_bufs(m, &fixed);
    size_t nprm = 2 * (size_t)n + 4 * HY_HC;
    for (int il = 0; il < L; il++) nprm += 8 * (size_t)n + c->q_lora + kw + m->L[il].nh + 4 + 4 * HY_HC +
                                           ((size_t)c->kpool + 2) * c->idx_hd + 2 * (size_t)HY_HC * n +
                                           (HY_HC + 1) * (size_t)n + (size_t)ch->ew;
    fixed += vkc_fit_buf(sizeof(float) * nprm);
    if (m->abl.v) fixed += vkc_fit_buf(sizeof(float) * (size_t)(L + 1) * HY_HC * m->abl.k * n);
    size_t tail_pay = 0;
    const size_t tail = hyc_mat_bytes(&m->out_w, 0, &tail_pay) + hyc_mat_bytes(&m->out_hc.f, 0, &tail_pay);
    int N = vkc_fit("hy4f", nfit, per, pay, fixed, tail, &ch->fit);
    free(per); free(pay);
    if (N < 1) { vkc_fit_placed("hy4f", &ch->fit); return; }
    ch->L = (HcL *)calloc((size_t)L, sizeof(HcL));
    if (!ch->L) die("out of memory");
    for (int il = 0; il < N; il++) {
        if (!hyc_layer_up(m, il)) {
            hyc_layer_free(&ch->L[il]);
            vkc_fit_shrink("hy4f", &ch->fit, il, vkc_lost() ? "the device was lost" : "an upload was refused");
            N = il;
            break;
        }
        vkc_fit_mark(&ch->fit, il);
    }
    ch->n = N;
    if (N == L && ch->fit.tail) {
        ch->head = hyc_up(&m->out_w, 0);
        ch->ohc = hyc_up(&m->out_hc.f, 0);
    }
    if (N == L && !ch->ohc) ch->ohc = hyc_up(&m->out_hc.f, 0);
    /* the parameters: every chain layer's vectors, then the head's */
    float *a = (float *)calloc(nprm, sizeof(float));
    if (!a) die("out of memory");
    size_t at = 0;
#define PUT(dst, src, cnt) do { (dst) = (int)at; memcpy(a + at, (src), sizeof(float) * (size_t)(cnt)); at += (size_t)(cnt); } while (0)
    for (int il = 0; il < N; il++) {
        const Layer *l = &m->L[il];
        HcL *cl = &ch->L[il];
        PUT(cl->o_an, l->attn_norm, n); PUT(cl->o_fn, l->ffn_norm, n);
        PUT(cl->o_qn, l->q_a_norm, c->q_lora); PUT(cl->o_kn, l->kv_a_norm, c->kv_rank);
        PUT(cl->o_sink, l->sinks, l->nh); PUT(cl->o_pan, l->post_attn_norm, n); PUT(cl->o_pfn, l->post_ffw_norm, n);
        PUT(cl->o_hca, l->hc_attn.scale, 2); PUT(cl->o_hca, l->hc_attn.base, 2 * HY_HC); cl->o_hca -= 2;
        PUT(cl->o_hcf, l->hc_ffn.scale, 2); PUT(cl->o_hcf, l->hc_ffn.base, 2 * HY_HC); cl->o_hcf -= 2;
        if (l->has_idx) {
            PUT(cl->o_ikn, l->ix.k_norm, c->idx_hd); PUT(cl->o_ape, l->ix.ape, c->kpool * c->idx_hd);
            PUT(cl->o_cn, l->ix.comp_norm, c->idx_hd);
        }
        if (c->eng_of[il] >= 0) {
            PUT(cl->o_eg, l->en.gate, HY_HC * n); PUT(cl->o_ehs, l->en.hc_scale, HY_HC * n);
            PUT(cl->o_ekb, l->en.kv_b, (HY_HC + 1) * n); PUT(cl->o_elk, l->en.lookup_norm, ch->ew);
            PUT(cl->o_epg, l->en.pre_gamma, n);
        }
    }
    PUT(ch->o_onorm, m->out_norm, n);
    PUT(ch->o_ohc, m->out_hc.scale, 1); PUT(ch->o_ohc, m->out_hc.base, HY_HC); ch->o_ohc -= 1;
#undef PUT
    int ok = N > 0 && (ch->prm = vkc_buf(sizeof(float) * (at ? at : 1), VKC_DEV)) && vkc_begin() &&
             vkc_write(ch->prm, 0, a, sizeof(float) * at);
    free(a);
    if (ok && m->abl.v) {
        const size_t na = (size_t)(L + 1) * HY_HC * m->abl.k * n;
        ok = (ch->dir = vkc_buf(sizeof(float) * na, VKC_DEV)) && vkc_write(ch->dir, 0, m->abl.v, sizeof(float) * na);
    }
    ok = ok && hyc_bufs(m, NULL) && (N == L || vkc_reserve(&ch->xd, sizeof(float) * (size_t)ch->B * HY_HC * n, VKC_DOWN)) &&
         vkc_submit(1);
    if (ok) ch->hm = falloc((int64_t)ch->B * c->n_lat);
    if (!ok) {
        fprintf(stderr, "[VK] hy4f: the chain's parameters or buffers did not reach the device: the dense chain stays off\n");
        for (int il = 0; il < N; il++) hyc_layer_free(&ch->L[il]);
        ch->n = 0;
        vkc_fit_placed("hy4f", &ch->fit);
        return;
    }
    ch->on = 1;
    ch->prompts_only = dec == COLI_VK_CHAIN_PREFILL;
    atexit(hyc_report);
    int nsw = 0, nix = 0, nen = 0;
    for (int il = 0; il < N; il++) { nsw += m->L[il].swa; nix += m->L[il].has_idx; nen += c->eng_of[il] >= 0; }
    fprintf(stderr, "[VK] hy4f chain: %d of %d layers on the device (%d sliding, %d indexed, %d Engram), the head on the %s; "
                    "chunks of %d rows, blocks of %d, rings of %d%s\n", N, L, nsw, nix, nen, ch->head ? "device" : "host",
            ch->R, ch->B, ch->Wd, ch->prompts_only ? "; prompts only" : "");
    vkc_fit_placed("hy4f", &ch->fit);
}

/* ---- a forward ---------------------------------------------------------------------------- */
typedef struct { int p0, S, c0, nr, pb; } HcF;   /* the block's positions, the chunk's rows */

static int hyc_norm(VkcBuf *x, int xo, int xrow, int wo, VkcBuf *y, int yo, int yrow, int rows, int D, float eps) {
    VkcNorm p = { rows, D, 1, xo, xrow, D, yo, yrow, D, wo, 0, 0, eps, 1.f };
    return vkc_norm(x, g_hc.prm, y, &p);
}

/* the streams of the chunk += post[s][i] * y[s] (hc_out) */
static int hyc_apply(const Model *m, const HcF *f, VkcBuf *post, int post_off, VkcBuf *y) {
    const int n = m->c.n_embd;
    VkcEw e = { VKC_EW_HC_APPLY, f->nr * HY_HC * n, n, HY_HC, 0, 0, f->c0 * HY_HC * n, post_off, 0, 0, 0, 0.f };
    return vkc_ew(g_hc.xs, post, y, NULL, NULL, &e);
}

/* A site of nr rows at xo of the streams (hc_in): the mix by fn (nm rows: 2H with the post
 * gates into post at post_off, else H), the collapse and the norm (o_norm) into ch->h. */
static int hyc_site(const Model *m, int nr, int xo, ColiVkTensor *fn, int nm, int o_hc, VkcBuf *post, int post_off, int o_norm) {
    const Cfg *c = &m->c;
    HyChain *ch = &g_hc;
    const int n = c->n_embd, HD = HY_HC * n, hp = nm > HY_HC;
    VkcHy4Split sp = { nr, HY_HC, HD, xo, HD, 0, nm, 0, HY_HC, post_off, HY_HC, o_hc, o_hc + (hp ? 2 : 1), hp,
                       c->eps, c->hc_eps, c->hc_mag };
    VkcMhc co = { nr, HY_HC, n, 0, xo, HD, 0, 0, 0, HY_HC, 0, n, 0, 0, c->eps, c->hc_eps, 0.f };
    return vkc_matmul(fn, ch->xs, (size_t)xo, ch->mix, 0, nr) && vkc_hy4_split(ch->xs, ch->mix, ch->prm, ch->pre, post, &sp) &&
           vkc_mhc(VKC_MHC_COLLAPSE, ch->xs, NULL, ch->pre, NULL, ch->col, &co) &&
           hyc_norm(ch->col, 0, n, o_norm, ch->h, 0, n, nr, n, c->eps);
}

/* The FFN branch of MoE layer j into the chunk's streams: routed_up of the host's routed sum,
 * plus the shared expert, post_ffw_norm, the FFN site's post gates. */
static int hyc_ffn_add(const Model *m, int j, const HcF *f) {
    const Cfg *c = &m->c;
    HyChain *ch = &g_hc;
    const HcL *cl = &ch->L[j];
    const int n = c->n_embd;
    VkcEw e = { VKC_EW_ADD, f->nr * n, n, 0, 0, 0, 0, 0, f->c0 * n, 0, 0, 0.f };
    return vkc_matmul(cl->r_up, ch->mixu, (size_t)f->c0 * c->n_lat, ch->y, 0, f->nr) && vkc_ew(ch->y, ch->y, ch->sh, NULL, NULL, &e) &&
           hyc_norm(ch->y, 0, n, cl->o_pfn, ch->y, 0, n, f->nr, n, c->eps) && hyc_apply(m, f, ch->pf, f->c0 * HY_HC, ch->y);
}

/* The Engram module of layer il on the chunk's streams (engram_run), from the host's rows. */
static int hyc_engram(const Model *m, int il, const HcF *f, const float *erows, const unsigned char *elive) {
    const Cfg *c = &m->c;
    HyChain *ch = &g_hc;
    const HcL *cl = &ch->L[il];
    const int n = c->n_embd, e = c->eng_of[il], ew = ch->ew, nk = (HY_HC + 1) * n, nr = f->nr;
    const float *rows = erows + ((size_t)e * f->S + f->c0) * ew;
    VkcNorm ln = { nr * c->eng_cols, c->eng_hd, c->eng_cols, 0, ew, c->eng_hd, 0, ew, c->eng_hd, cl->o_elk, c->eng_cols, 0,
                   HY_ENGRAM_EPS, 1.f };
    VkcNorm sn = { nr, n, 1, HY_HC * n, nk, n, 0, n, n, cl->o_epg, 0, 0, HY_ENGRAM_EPS, 1.f };
    VkcHy4Engram g = { nr, HY_HC, n, f->c0 * HY_HC * n, HY_HC * n, 0, nk, 0, n, cl->o_eg, cl->o_ehs, HY_ENGRAM_EPS };
    int ok = vkc_write(ch->er, 0, rows, sizeof(float) * (size_t)nr * ew) && vkc_norm(ch->er, ch->prm, ch->er, &ln) &&
             vkc_matmul(cl->en_kv, ch->er, 0, ch->ekv, 0, nr) && vkc_hy4_bias(ch->ekv, ch->prm, nr * nk, nk, 0, cl->o_ekb) &&
             vkc_norm(ch->ekv, ch->prm, ch->sig, &sn);
    /* a token without an Engram id adds nothing: its signal 0 */
    for (int s = 0; ok && s < nr; s++)
        if (!elive[(size_t)e * f->S + f->c0 + s]) ok = vkc_zero(ch->sig, (size_t)s * n, (size_t)n);
    return ok && vkc_hy4_engram(ch->xs, ch->ekv, ch->prm, ch->sig, &g);
}

/* Layer il's indexer for the chunk: its value and gate rows, the groups the chunk completes
 * pooled, normed and roped, then each row's list into ch->sl. *cnt: the list's width the
 * chunk's rows reach. */
static int hyc_indexer(const Model *m, int il, const HcF *f, int *cnt) {
    const Cfg *c = &m->c;
    HyChain *ch = &g_hc;
    const HcL *cl = &ch->L[il];
    const Layer *l = &m->L[il];
    const int ih = c->idx_hd, inh = c->idx_nh, kp = c->kpool, nrot = c->n_rot, nr = f->nr, pb = f->pb;
    const int gsB = f->p0 / kp * kp, gB0 = f->p0 / kp, g0 = pb / kp, g1 = (pb + nr) / kp, np = g1 - g0;
    int ok = 1;
    if (f->c0 == 0 && f->p0 > gsB) {   /* the open group's rows before the block, from the host */
        const int k = f->p0 - gsB;
        float *v = falloc((int64_t)2 * k * ih);
        for (int s = 0; s < k; s++) {
            memcpy(v + (size_t)s * ih, l->vg + (size_t)(gsB + s) * 2 * ih, sizeof(float) * (size_t)ih);
            memcpy(v + (size_t)(k + s) * ih, l->vg + (size_t)(gsB + s) * 2 * ih + ih, sizeof(float) * (size_t)ih);
        }
        ok = vkc_write(ch->vv, 0, v, sizeof(float) * (size_t)k * ih) && vkc_write(ch->vgt, 0, v + (size_t)k * ih, sizeof(float) * (size_t)k * ih);
        free(v);
    }
    const size_t ro = (size_t)(pb - gsB) * ih;
    ok = ok && vkc_matmul(cl->ix_k, ch->h, 0, ch->ik, 0, nr) && hyc_norm(ch->ik, 0, ih, cl->o_ikn, ch->ik, 0, ih, nr, ih, c->eps) &&
         vkc_matmul(cl->ix_v, ch->ik, 0, ch->vv, ro, nr) && vkc_matmul(cl->ix_g, ch->ik, 0, ch->vgt, ro, nr) &&
         vkc_copy(ch->vd, (size_t)f->c0 * ih, ch->vv, ro, (size_t)nr * ih) && vkc_copy(ch->gd, (size_t)f->c0 * ih, ch->vgt, ro, (size_t)nr * ih);
    if (ok && np > 0) {
        VkcDsaPool pp = { np, kp, g0, ih, -gsB * ih, ih, cl->o_ape, 0, -gsB * ih, ih };
        VkcDsRope rp = { np, 1, nrot, g0 * ih + ih - nrot, ih, 0, (2 * f->S + g0 - gB0) * nrot, nrot, 0, 0 };
        ok = vkc_dsa_pool_keys(ch->vv, ch->vgt, ch->prm, cl->pools, &pp) &&
             hyc_norm(cl->pools, g0 * ih, ih, cl->o_cn, cl->pools, g0 * ih, ih, np, ih, c->eps) && vkc_dsv4_rope(cl->pools, ch->cs, &rp) &&
             vkc_copy(ch->pld, (size_t)(g0 - gB0) * ih, cl->pools, (size_t)g0 * ih, (size_t)np * ih);
    }
    VkcDsRope qr = { nr * inh, inh, nrot, ih - nrot, inh * ih, ih, (f->S + f->c0) * nrot, nrot, 0, 0 };
    VkcHy4Select sp = { nr, pb, inh, ih, c->idx_top, kp, 0, inh * ih, 0, inh, 0, ch->sc_row, 0, ch->LW };
    ok = ok && vkc_matmul(cl->ix_q, ch->qa, 0, ch->iq, 0, nr) && vkc_dsv4_rope(ch->iq, ch->cs, &qr) &&
         vkc_matmul(cl->ix_w, ch->h, 0, ch->iw, 0, nr) && vkc_hy4_select(ch->iq, ch->iw, cl->pools, ch->sc, ch->sl, &sp);
    const int last = (pb + nr - 1) / kp;
    *cnt = (last < c->idx_top ? last : c->idx_top) * kp + kp;
    return ok;
}

/* Layer il's attention for the chunk (attention()): into ch->y, normed */
static int hyc_attention(const Model *m, int il, const HcF *f) {
    const Cfg *c = &m->c;
    HyChain *ch = &g_hc;
    HcL *cl = &ch->L[il];
    const Layer *l = &m->L[il];
    const int nh = l->nh, kl = c->key_len, kr = c->kv_rank, nrot = c->n_rot, kw = kr + nrot, nope = kl - nrot;
    const int vl = c->val_len, ql = c->q_lora, nr = f->nr, pb = f->pb, n = c->n_embd;
    const int tab = (l->swa ? 0 : f->S) * nrot + f->c0 * nrot;   /* the chunk's rows of the layer's rope table */
    VkcDsRope qr = { nr * nh, nh, nrot, nope, nh * kl, kl, tab, nrot, 0, 0 };
    VkcDsRope kr_ = { nr, 1, nrot, kr, kw, 0, tab, nrot, 0, 0 };
    int ok = vkc_matmul(cl->q_a, ch->h, 0, ch->qa, 0, nr) && hyc_norm(ch->qa, 0, ql, cl->o_qn, ch->qa, 0, ql, nr, ql, c->eps) &&
             vkc_matmul(cl->q_b, ch->qa, 0, ch->q, 0, nr) && vkc_matmul(cl->kv_a, ch->h, 0, ch->kv, 0, nr) &&
             hyc_norm(ch->kv, 0, kw, cl->o_kn, ch->kv, 0, kw, nr, kr, c->eps) && vkc_matmul(cl->gate, ch->h, 0, ch->gt, 0, nr) &&
             vkc_dsv4_rope(ch->q, ch->cs, &qr) && vkc_dsv4_rope(ch->kv, ch->cs, &kr_) &&
             vkc_copy(ch->kd, (size_t)f->c0 * kw, ch->kv, 0, (size_t)nr * kw);
    if (ok && l->swa) {   /* into the ring: one wrap at most (nr < Wd) */
        const int first = pb % ch->Wd, n1 = nr < ch->Wd - first ? nr : ch->Wd - first;
        ok = vkc_copy(cl->keys, (size_t)first * kw, ch->kv, 0, (size_t)n1 * kw) &&
             (n1 == nr || vkc_copy(cl->keys, 0, ch->kv, (size_t)n1 * kw, (size_t)(nr - n1) * kw));
    } else if (ok) ok = vkc_copy(cl->keys, (size_t)pb * kw, ch->kv, 0, (size_t)nr * kw);
    /* the queries against the key rows: k_b absorbed, the rotated part after it */
    VkcHgemv ab = { 0, nr, nh, kr, kr, 0, 0, nh * kl, kl, 0, nh * kw, kw, 0, 0, 0 };
    VkcRegion *rg = (VkcRegion *)malloc(sizeof(VkcRegion) * (size_t)nr * nh);
    if (!rg) die("out of memory");
    for (int i = 0; i < nr * nh; i++) rg[i] = (VkcRegion){ (size_t)i * kw + kr, (size_t)i * kl + nope, (size_t)nrot };
    ok = ok && vkc_mla_hgemm(cl->k_b, ch->q, ch->qcat, NULL, &ab) && vkc_copy_regions(ch->qcat, ch->q, rg, nr * nh);
    free(rg);
    /* each row's list: its count, then its entries (a sliding layer's window, the newest first,
     * as ring rows; a sparse layer's groups and its open one, as positions) */
    int cnt = 0;
    VkcBuf *list = ch->wl;
    int l_off = f->c0 * (ch->W + 1), l_row = ch->W + 1, nwin = ch->Wd;
    if (ok && l->has_idx) {
        ok = hyc_indexer(m, il, f, &cnt);
        list = ch->sl; l_off = 0; l_row = ch->LW; nwin = cl->kcap;
    } else cnt = pb + nr < ch->W ? pb + nr : ch->W;
    const float scale = 1.0f / sqrtf((float)kl);
    if (!ok) return 0;
    if (nr <= 4) {   /* a decode step: the core over blocks of the list's entries, a workgroup each */
        VkcMlaCore mc = { nr, nh, kr, nrot, pb, 0, 0, nh * kw, kw, kr, nh * kw, kw, 0, kw, kr, kw, l_off, l_row,
                          0, nh * kw, kw, scale };
        ok = vkc_mla_core_sink(ch->qcat, ch->qcat, cl->keys, cl->keys, list, ch->att, ch->prm, cl->o_sink, &mc);
    } else {         /* a prompt's rows: the heads as tiled GEMMs over the listed rows (chain_mqattn),
                      * else the listed rows shared by the heads (chain_dsattn); v_b reads the latent */
        VkcMqAttn qa = { nr, nh, kw, kr, cnt, l_off, l_row, 0, nh * kw, 0, nh * kw, cl->o_sink, 0, kw, scale };
        VkcDsAttn a = { nr, nh, kw, cnt, l_off + 1, l_row, nwin, 0, 0, 0, nh * kw, 0, nh * kw, cl->o_sink, 0, scale };
        ok = vkc_mqa_attn(ch->qcat, cl->keys, list, ch->prm, ch->att, &qa) ||
             vkc_dsv4_attn(ch->qcat, cl->keys, NULL, list, ch->prm, ch->att, &a);
    }
    VkcHgemv vb = { 0, nr, nh, vl, vl, 0, 0, nh * kw, kw, 0, nh * vl, vl, 0, nh * vl, 1 };
    return ok && vkc_mla_hgemm(cl->v_b, ch->att, ch->av, ch->gt, &vb) && vkc_matmul(cl->out, ch->av, 0, ch->y, 0, nr) &&
           hyc_norm(ch->y, 0, n, cl->o_pan, ch->y, 0, n, nr, n, c->eps);
}

/* Layer il for the chunk, from the refusal directions to the FFN's device part */
static int hyc_layer(const Model *m, int il, const HcF *f, const float *erows, const unsigned char *elive) {
    const Cfg *c = &m->c;
    HyChain *ch = &g_hc;
    const HcL *cl = &ch->L[il];
    const Layer *l = &m->L[il];
    const int n = c->n_embd, HD = HY_HC * n, xo = f->c0 * HD, nr = f->nr;
    int ok = 1;
    if (m->abl.v) {
        VkcHy4Ablate ap = { nr, HY_HC, n, xo, HD, il * HY_HC * m->abl.k * n, m->abl.k, m->abl.scale };
        ok = vkc_hy4_ablate(ch->xs, ch->dir, &ap);
    }
    if (ok && c->eng_of[il] >= 0) ok = hyc_engram(m, il, f, erows, elive);
    ok = ok && hyc_site(m, nr, xo, cl->hca, 2 * HY_HC, cl->o_hca, ch->pa, 0, cl->o_an) && hyc_attention(m, il, f) &&
         hyc_apply(m, f, ch->pa, 0, ch->y) &&
         hyc_site(m, nr, xo, cl->hcf, 2 * HY_HC, cl->o_hcf, ch->pf, f->c0 * HY_HC, cl->o_fn);
    if (!ok) return 0;
    const int ff = l->moe ? l->sh_gate.rows : l->ffn_gate.rows;
    VkcEw sw = { VKC_EW_SWIGLU, nr * ff, ff, 0, 0, 0, 0, 0, 0, 0, 0, 0.f };
    ok = vkc_matmul(cl->f_gate, ch->h, 0, ch->fg, 0, nr) && vkc_matmul(cl->f_up, ch->h, 0, ch->fu, 0, nr) &&
         vkc_ew(ch->fg, ch->fg, ch->fu, NULL, NULL, &sw);
    if (!l->moe)
        return ok && vkc_matmul(cl->f_down, ch->fg, 0, ch->y, 0, nr) && hyc_norm(ch->y, 0, n, cl->o_pfn, ch->y, 0, n, nr, n, c->eps) &&
               hyc_apply(m, f, ch->pf, f->c0 * HY_HC, ch->y);
    return ok && vkc_matmul(cl->f_down, ch->fg, 0, ch->sh, (size_t)f->c0 * n, nr) &&
           vkc_matmul(cl->router, ch->h, 0, ch->lgd, (size_t)f->c0 * c->n_expert, nr) &&
           vkc_matmul(cl->r_down, ch->h, 0, ch->rind, (size_t)f->c0 * c->n_lat, nr);
}

/* The head's site on the chunk's last nr rows (output_hc, output_norm) into ch->h; keep: those
 * normed rows into ch->hn too (the draft layer reads them); then the output matrix on the
 * last nhead of them (or those normed rows down, for the host's). */
static int hyc_head_rec(const Model *m, const HcF *f, int nr, int nhead, int keep) {
    const Cfg *c = &m->c;
    HyChain *ch = &g_hc;
    const int n = c->n_embd, HD = HY_HC * n, r0 = f->c0 + f->nr - nr, xo = r0 * HD;
    int ok = 1;
    if (m->abl.v) {
        VkcHy4Ablate ap = { nr, HY_HC, n, xo, HD, c->n_layer * HY_HC * m->abl.k * n, m->abl.k, m->abl.scale };
        ok = vkc_hy4_ablate(ch->xs, ch->dir, &ap);
    }
    const size_t ho = (size_t)(nr - nhead) * n;
    return ok && hyc_site(m, nr, xo, ch->ohc, HY_HC, ch->o_ohc, NULL, 0, ch->o_onorm) &&
           (!keep || vkc_copy(ch->hn, (size_t)r0 * n, ch->h, 0, (size_t)nr * n)) &&
           (!nhead || (ch->head ? vkc_matmul(ch->head, ch->h, ho, ch->hl, 0, nhead) : vkc_copy(ch->hl, 0, ch->h, ho, (size_t)nhead * n)));
}

/* The output matrix on the device for one normed row h of the host's (the draft layer's):
 * logits; 0 when the chain has no device head (the host's then). */
static int hyc_head_row(const Model *m, const float *h, float *logits) {
    HyChain *ch = &g_hc;
    if (!ch->on || !ch->head) return 0;
    const int ok = vkc_begin() && vkc_write(ch->h, 0, h, sizeof(float) * (size_t)m->c.n_embd) &&
                   vkc_matmul(ch->head, ch->h, 0, ch->hl, 0, 1) && vkc_submit(0) && vkc_finish();
    if (ok) memcpy(logits, vkc_ptr(ch->hl), sizeof(float) * (size_t)m->c.n_vocab);
    return ok;
}

/* The device's copies of layer il's state before a forward from p0 of S rows: room for its
 * rows and the host's rows since the watermarks (recorded into the open frame). */
static int hyc_sync(Model *m, int il, int p0, int S) {
    const Cfg *c = &m->c;
    HyChain *ch = &g_hc;
    HcL *cl = &ch->L[il];
    const Layer *l = &m->L[il];
    const int kw = c->kv_rank + c->n_rot;
    int ok = 1;
    if (l->swa) {
        const int lo = p0 - ch->W + 1 > 0 ? p0 - ch->W + 1 : 0, hi = cl->rhi < p0 ? cl->rhi : p0;
        if (lo < p0 && !(cl->rlo <= lo && hi >= p0)) {
            for (int t = lo; ok && t < p0; ) {   /* runs of rows up to the ring's end */
                const int r = t % ch->Wd, k = p0 - t < ch->Wd - r ? p0 - t : ch->Wd - r;
                ok = vkc_write(cl->keys, (size_t)r * kw, l->keys + (size_t)t * kw, sizeof(float) * (size_t)k * kw);
                t += k;
            }
            cl->rlo = lo; cl->rhi = p0;
        }
    } else {
        if (cl->kcap < p0 + S) {
            int cap = cl->kcap ? cl->kcap : 1024;
            while (cap < p0 + S) cap *= 2;
            if (cap > m->max_ctx) cap = m->max_ctx;
            if (!vkc_reserve(&cl->keys, sizeof(float) * (size_t)cap * kw, VKC_DEV)) return 0;
            cl->kcap = cap; cl->kvalid = 0;
        }
        if (cl->kvalid < p0)
            ok = vkc_write(cl->keys, (size_t)cl->kvalid * kw, l->keys + (size_t)cl->kvalid * kw,
                           sizeof(float) * (size_t)(p0 - cl->kvalid) * kw);
        cl->kvalid = p0;
    }
    if (ok && l->has_idx) {
        const int ih = c->idx_hd, kp = c->kpool, need = (p0 + S) / kp + 1, have = p0 / kp;
        if (cl->pcap < need) {
            int cap = cl->pcap ? cl->pcap : 256;
            while (cap < need) cap *= 2;
            if (!vkc_reserve(&cl->pools, sizeof(float) * (size_t)cap * ih, VKC_DEV)) return 0;
            cl->pcap = cap; cl->pvalid = 0;
        }
        if (cl->pvalid < have)
            ok = vkc_write(cl->pools, (size_t)cl->pvalid * ih, l->pools + (size_t)cl->pvalid * ih,
                           sizeof(float) * (size_t)(have - cl->pvalid) * ih);
        cl->pvalid = have;
    }
    return ok;
}

/* The block's tables, uploaded once a forward: the rope's (cos, sin) pairs of its positions
 * at the sliding layers' base, at the others', and of its groups' first positions; and the
 * sliding layers' lists (a row's count, then the window's ring rows, the newest first, -1
 * before position 0). */
static int hyc_tables(const Model *m, int p0, int S) {
    const Cfg *c = &m->c;
    HyChain *ch = &g_hc;
    const int nrot = c->n_rot, h2 = nrot / 2, kp = c->kpool ? c->kpool : 1, gB0 = p0 / kp, ng = (p0 + S) / kp - gB0 + 1;
    float *cs = falloc((int64_t)(2 * S + ng) * nrot);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < 2 * S + ng; r++) {
        const float *inv = r < S ? ch->inv_swa : ch->inv_full;
        const int pos = r < 2 * S ? p0 + r % S : (gB0 + r - 2 * S) * kp;
        for (int i = 0; i < h2; i++) {
            const float th = (float)pos * inv[i];
            cs[(size_t)r * nrot + 2 * i] = cosf(th);
            cs[(size_t)r * nrot + 2 * i + 1] = sinf(th);
        }
    }
    const int W = ch->W, wr = W + 1;
    int32_t *wl = (int32_t *)malloc(sizeof(int32_t) * (size_t)S * wr);
    if (!wl) die("out of memory");
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < S; s++) {
        int32_t *row = wl + (size_t)s * wr;
        row[0] = p0 + s + 1 < W ? p0 + s + 1 : W;
        for (int j = 0; j < W; j++) {
            const int t = p0 + s - j;
            row[1 + j] = t >= 0 ? t % ch->Wd : -1;
        }
    }
    const int ok = vkc_write(ch->cs, 0, cs, sizeof(float) * (size_t)(2 * S + ng) * nrot) &&
                   vkc_write(ch->wl, 0, wl, sizeof(int32_t) * (size_t)S * wr);
    free(cs); free(wl);
    return ok;
}

/* Layer il's state back into the host's (its frames are through), the watermarks up */
static void hyc_pull(Model *m, int il, int p0, int S) {
    const Cfg *c = &m->c;
    HyChain *ch = &g_hc;
    HcL *cl = &ch->L[il];
    Layer *l = &m->L[il];
    const int kw = c->kv_rank + c->n_rot;
    memcpy(l->keys + (size_t)p0 * kw, vkc_ptr(ch->kd), sizeof(float) * (size_t)S * kw);
    if (l->swa) {
        cl->rhi = p0 + S;
        if (cl->rlo < cl->rhi - ch->Wd) cl->rlo = cl->rhi - ch->Wd;
    } else cl->kvalid = p0 + S;
    if (!l->has_idx) return;
    const int ih = c->idx_hd, kp = c->kpool, gB0 = p0 / kp, g1 = (p0 + S) / kp;
    const float *v = (const float *)vkc_ptr(ch->vd), *g = (const float *)vkc_ptr(ch->gd);
    for (int s = 0; s < S; s++) {
        memcpy(l->vg + (size_t)(p0 + s) * 2 * ih, v + (size_t)s * ih, sizeof(float) * (size_t)ih);
        memcpy(l->vg + (size_t)(p0 + s) * 2 * ih + ih, g + (size_t)s * ih, sizeof(float) * (size_t)ih);
    }
    if (g1 > gB0) memcpy(l->pools + (size_t)gB0 * ih, vkc_ptr(ch->pld), sizeof(float) * (size_t)(g1 - gB0) * ih);
    cl->pvalid = g1;
}

static int hyc_run(Model *m, float *x, int S, int p0, const float *erows, const unsigned char *elive, float *logits, int nlog,
                   float *hout) {
    const Cfg *c = &m->c;
    HyChain *ch = &g_hc;
    const int n = c->n_embd, HD = HY_HC * n, N = ch->n, L = c->n_layer, R = ch->R, nch = (S + R - 1) / R;
    const int kp = c->kpool ? c->kpool : 1;
    /* the indexer's score rows: doubled as the context grows (a buffer that grows is made
     * again, after the frames that read it: not every few decode steps) */
    while (ch->sc_row < (p0 + S) / kp + 1) ch->sc_row = ch->sc_row ? 2 * ch->sc_row : 1024;
    if (!vkc_reserve(&ch->sc, sizeof(float) * (size_t)R * ch->sc_row, VKC_DEV) || !vkc_begin()) return 0;
    for (int il = 0; il < N; il++) if (!hyc_sync(m, il, p0, S)) return 0;
    if (!hyc_tables(m, p0, S) || !vkc_write(ch->xs, 0, x, sizeof(float) * (size_t)S * HD)) return 0;
    const int want_head = N == L && (logits || hout);
    for (int il = 0; il <= N; il++) {
        double t0 = now_s();
        for (int k = 0; k < nch; k++) {
            HcF f = { p0, S, k * R, S - k * R < R ? S - k * R : R, p0 + k * R };
            if (!vkc_begin()) return 0;
            if (il > 0 && m->L[il - 1].moe && !hyc_ffn_add(m, il - 1, &f)) return 0;
            if (il < N && !hyc_layer(m, il, &f, erows, elive)) return 0;
            if (il == N && N < L && !vkc_copy(ch->xd, (size_t)f.c0 * HD, ch->xs, (size_t)f.c0 * HD, (size_t)f.nr * HD)) return 0;
            /* the head's site: every row when their normed rows are kept, else the last nlog */
            const int last = k == nch - 1, nhead = last && logits ? nlog : 0;
            if (il == N && want_head && (hout || last) && !hyc_head_rec(m, &f, hout ? f.nr : nlog, nhead, hout != NULL)) return 0;
            if (!vkc_submit(0)) return 0;
            /* while a prompt layer's last chunk runs, the tier loads the experts it will likely stream */
            if (il < N && k == nch - 1 && S > 1 && m->L[il].moe && vkt_ready()) vkt_stream_prefetch(il, S);
        }
        if (!vkc_finish()) return 0;
        ch->t_dev += now_s() - t0;
        m->t_attn += now_s() - t0;
        if (il == N) break;
        hyc_pull(m, il, p0, S);
        if (m->L[il].moe) {
            const double t1 = now_s();
            float *lg = falloc((int64_t)S * c->n_expert), *rin = falloc((int64_t)S * c->n_lat);
            memcpy(lg, vkc_ptr(ch->lgd), sizeof(float) * (size_t)S * c->n_expert);
            memcpy(rin, vkc_ptr(ch->rind), sizeof(float) * (size_t)S * c->n_lat);
            moe_mix(m, il, lg, rin, S, ch->hm);
            memcpy(vkc_ptr(ch->mixu), ch->hm, sizeof(float) * (size_t)S * c->n_lat);
            free(lg); free(rin);
            ch->t_host += now_s() - t1;
            m->t_moe += now_s() - t1;
        }
    }
    if (N < L) memcpy(x, vkc_ptr(ch->xd), sizeof(float) * (size_t)S * HD);
    else if (want_head) {
        if (logits && ch->head) memcpy(logits, vkc_ptr(ch->hl), sizeof(float) * (size_t)nlog * c->n_vocab);
        else if (logits) {
            float *hr = falloc((int64_t)nlog * n);
            memcpy(hr, vkc_ptr(ch->hl), sizeof(float) * (size_t)nlog * n);
            mm(logits, &m->out_w, hr, nlog);
            free(hr);
        }
        if (hout) memcpy(hout, vkc_ptr(ch->hn), sizeof(float) * (size_t)S * n);
        ch->heads += logits && ch->head != NULL;
    }
    return 1;
}

/* The chain's layers for the forward's S rows (positions p0..) from the streams x: the
 * first layer the CPU runs (0: not taken, x untouched; c->n_layer: every layer, and *head
 * set when the logits are in, or none were asked for). */
static int hyc_forward(Model *m, float *x, int S, int p0, const float *erows, const unsigned char *elive, float *logits, int nlog,
                       float *hout, int *head) {
    HyChain *ch = &g_hc;
    *head = 0;
    if (!ch->on || g_dump || S > ch->B || (ch->prompts_only && S <= 2)) return 0;
    /* a decode step or a verify (the draft layer's): the decode's GEMVs for every row, its
     * bits; the GEMM took a 2-row verify's [3072 x 16384] in 2.7 ms against 0.24 */
    const int dec = S <= HYC_HEAD_ROWS;
    const long long prev = dec ? vkc_slice_step(hyc_slice()) : vkc_slice(hyc_slice());
    if (dec) vkc_gemm_rows(0);
    const int ok = hyc_run(m, x, S, p0, erows, elive, logits, nlog, hout);
    if (dec) { vkc_gemm_rows(-1); vkc_slice_step(prev); } else vkc_slice(prev);
    if (!ok) {
        fprintf(stderr, "[VK] hy4f chain: a frame failed (%s): the CPU runs the layers from now on\n",
                vkc_lost() ? "the device was lost" : "an op refused");
        vkc_finish();
        ch->on = 0;
        hyc_lower(m, 0);
        return 0;
    }
    ch->fwd++;
    ch->rows += (unsigned long long)S;
    *head = ch->n == m->c.n_layer;
    return ch->n;
}

#else
static inline void hyc_start(Model *m) { (void)m; }
static inline void hyc_lower(Model *m, int pos) { (void)m; (void)pos; }
static inline int hyc_block(Model *m, int def) { (void)m; return def; }
static inline int hyc_head_row(const Model *m, const float *h, float *logits) { (void)m; (void)h; (void)logits; return 0; }
static inline int hyc_forward(Model *m, float *x, int S, int p0, const float *erows, const unsigned char *elive, float *logits,
                              int nlog, float *hout, int *head) {
    (void)m; (void)x; (void)S; (void)p0; (void)erows; (void)elive; (void)logits; (void)nlog; (void)hout;
    *head = 0;
    return 0;
}
#endif /* COLI_VULKAN */
#endif /* HY4F_CHAIN_H */

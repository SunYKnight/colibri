/* ernie55_chain.h -- ERNIE 5.5 Flash's layers as a dense chain on the Vulkan device (vk_chain.h). Included once by
 * ernie55.c in a COLI_VULKAN build, before forward(), whose layer loop it stands in for; COLI_VK_CHAIN decides
 * (coli_vk_chain_decide; an integrated GPU's default COLI_VK_CHAIN_UNMEASURED: off, not measured there).
 *
 * The residual is hc_mult streams per position (mHC); unlike DeepSeek V4.1 a site collapses them with its OWN pre,
 * and its mix logits are scaled by 1 / (rms + eps) (chain_mhc's split with n & 1). What runs where, per layer, for
 * one chunk of rows (decode: one row; a prompt in chunks of COLI_VK_CHAIN_ROWS, 512 unless set):
 *   device, frame A1: the previous layer's FFN branch (fc2 of the routed latent sum from the host, plus the shared
 *     expert) written back into the streams (mHC post); the attention site: its mix, the split with Sinkhorn, the
 *     collapse, the RMSNorm; then
 *       an HCA layer: wq_a, its norm, wq_b, the per-head RMS, RoPE (YaRN at compress_rope_theta), wkv, its norm,
 *       RoPE, the new rows into the window ring; the compressor (its group on the device, APE on the scores, the
 *       pooled latent's norm and RoPE at the group's first position); the sparse attention with the sink over the
 *       window and every closed group; the inverse RoPE, VHA's head mix, wo_a by output group times the sigmoid of
 *       gate_proj(q latent), o_proj;
 *       a DSA layer: q_a, its norm, the gate, q_b with RoPE on q_pe, kv_a: the normalized latent and the rotated
 *       k_pe into the latent cache, the indexer's key (LayerNorm with bias, NEOX RoPE) into its cache; the
 *       indexer's queries, head weights, scores over the positions older than the window and their top-k beside
 *       the window; the absorbed query (q_nope through kv_b's key rows) and the attention with the sink over the
 *       [latent | k_pe] rows; the latent through kv_b's value rows, VHA, the gate, o_proj;
 *     mHC post; the FFN site's split, collapse and norm; then layer 0's dense SiTU-GLU and its post in the same
 *     frame, or a MoE layer's routers (router0 over router1, one matmul) and fc1 into the latent, down to the host.
 *     Then the frame is waited for.
 *   host: the routing and the routed experts in the latent (moe_latent: the expert tier's batch and the CPU's
 *     share, summed in rank order, latent_norm), up for fc2.
 *   device, frame A2 (not waited for): the shared expert (SiTU-GLU) while the host computes.
 * A step of up to VKC_DMOE_ROWS rows (decode) keeps the MoE layers in the frame instead (e55c_moe_record): the
 * routing and the tier's residents on the device, the other experts on the host between two events, one frame a
 * layer that nothing waits for (COLI_VK_CHAIN_MOE=0: the steps above).
 * After the chain's last layer the streams come back to the host, which runs mHC's head and the final norm; the
 * head (lm_head, bf16) runs on the device when its copy fits (e55c_head), multimax on the host.
 *
 * State, and who owns it: the host's stays canonical. What a forward changes there (the window ring and its
 * position map, the closed groups' latents, the compressor's group slots, the DSA layers' latent rows and index
 * keys) is pulled back once the forward's last chunk is through, as the CPU would have left it, so a lost device,
 * a reset, a checkpoint or a CPU forward never has to rebuild anything. The device mirrors it: the window rings
 * (window + chunk rows, so no row of a chunk overwrites one an earlier row still reads) and the compressor's groups
 * behind the watermark `valid`, each layer's latents (HCA) or latent rows and keys (DSA) behind its own `cvalid`.
 * Every host write lowers them (e55c_lower: a CPU forward, a reset, a restored checkpoint, which replaces the state
 * from position 0); a forward first copies up what its rows read below its start that the device lacks. The rings
 * hold only the newest positions, so `valid` above the lowered position drops to 0: the device's rings may hold
 * positions past it, in rows and slots the positions below it still need.
 *
 * The chain declines (the CPU runs the forward, the watermarks follow) for a forward whose window and closed groups
 * pass the attention's 3072 entries (about 376k positions), and stays off for a model its ops do not take (a head
 * past 1024 floats, HCA layers of more than one ratio, a DSA latent row past 1024, more than 8 streams). A frame
 * that fails marks the device lost: the forward runs again on the CPU from its input, which the chain leaves
 * untouched until it is through, and the CPU runs from there. */
#include "vk_chain.h"
#include "vk_dmoe.h"

#define E55C_LIST_MAX 3072 /* chain_dsv4's attention: entries a row's list may hold */

typedef struct {
    ColiVkTensor *fna, *fnf;                                                    /* the mHC mixes as [mix][hc*dim] f32 */
    ColiVkTensor *wq_a, *wq_b, *wkv, *wo_a, *comp_wkv, *comp_wgate;             /* HCA */
    ColiVkTensor *q_a, *q_b, *kv_a, *k_b, *v_b, *idx_wq_b, *idx_wk, *idx_wproj; /* DSA */
    ColiVkTensor *gate_o, *wo;
    ColiVkTensor *mlp_gate, *mlp_up, *mlp_down;                 /* a dense layer's FFN */
    ColiVkTensor *router, *fc1, *fc2, *sh_w1, *sh_w3, *sh_w2; /* a MoE layer's (router: router0 over router1) */
    VkcBuf *win, *ring, *ckv; /* HCA: window ring, compressor group, latents */
    VkcBuf *mla, *ikey;       /* DSA: [latent | k_pe] rows, index keys */
    int ccap, cvalid;         /* rows the mirror holds room for, and the host's */
    size_t o_an, o_fn, o_hca, o_hcf, o_sink, o_vha, o_qn, o_kn, o_cn, o_ape, o_ikw, o_ikb; /* in prm */
    size_t o_lat, o_eb; /* a MoE layer's latent_norm, and its e_bias then e_scale */
} E55cLayer;

typedef struct {
    int ok, failed, n;         /* layers 0..n-1 on the device */
    int rows, W, Wd, ratio, K; /* chunk rows, window, device ring rows, the HCA ratio, the DSA top-k slots */
    int valid;                 /* rings and groups hold the host's state up to this position */
    int iscw;                  /* the indexer's score scratch, floats a chunk */
    E55cLayer *L;
    VkcBuf *prm;
    VkcBuf *xs, *xn, *mix, *hpa, *hpf, *col, *nrm, *br, *fo;
    VkcBuf *qa, *qr, *q, *kv, *heads, *mixed, *gate, *grp, *craw, *cscr;
    VkcBuf *dq, *kva, *ik, *qrow, *lat, *o, *iq, *ihw, *isc;
    VkcBuf *gs, *us, *hs, *ds;
    VkcBuf *cs, *hlist, *dlist;
    VkcBuf *l0d, *zd, *zs, *xd, *pull; /* the host's step: logits and latent rows down, the routed sum up */
    VkcBuf *lx, *lhp, *lds;            /* layer by layer: every row's streams, FFN split, shared expert (e55c_lw) */
    VkcBuf *lrg, *lz, *lzs;            /* every row's routers' logits and latent down, the routed sum up */
    VkcBuf *rl, *zl, *rid, *rw, *hid, *ym, *ys; /* the in-frame step: logits, latent, route, experts, the sum */
    VkcBuf *hx, *lg; /* the head's rows up and its logits down */
    ColiVkTensor *head;
    unsigned long long forwards, head_runs, declined, dsteps, dframes;
    double host_ms, dsec, dwait, ddev;
    unsigned long long lw_fwd, lw_rows; /* prompt forwards layer by layer, their rows */
    /* the routed experts in the frame (e55c_moe): the tier's residents on the device, the rest merged from the
     * host; the step's ids a layer ([L][VKC_DMOE_ROWS][K]) for the tier's books after it, the host's scratch */
    VkcDmoe dm;
    int dmoe;
    int *sids;
    float *swt, *contrib, *ysum;
    unsigned long long msteps, mdev, mhost;
    double mpoll_ms;
    /* E55_LOOKAHEAD (e55c_look_k): the next MoE layer's routers on this layer's FFN input, down beside the route;
     * the host reads the guess's experts the device does not hold ahead of that layer's route. look[l][k]: the
     * guess for layer l, its hits counted at l's route */
    VkcBuf *rlk;
    int lk, (*look)[VKC_ROUTE_KMAX];
    unsigned long long look_named, look_hit, look_read;
} E55Chain;

static E55Chain *g_e55c;
static int g_e55c_on; /* COLI_VK_CHAIN's decision, while the chain runs */
static VkcFit g_e55c_fit;
static int g_e55c_inited; /* vkc_init came up: the chain's context goes at exit */

/* COLI_VK_CHAIN_ROWS: a prompt chunk's rows (512 unless set): the fp8 GEMMs of 256 rows ran at 7.6 TFLOPS on a
 * Radeon RX 6900 XT, of 512 at 9.4 (COLI_VK_CHAIN_BENCH=gemm); a 7.3k-token prompt 138.7 -> 146.8 tok/s, 1.8k
 * 83.3 -> 85.2, for 36 of the expert tier's 508 slots (1024 rows: 152.9 and 84.1 for 124 of them). */
static int e55c_rows_env(void) {
    const char *e = getenv("COLI_VK_CHAIN_ROWS");
    const int v = e && *e && strcmp(e, "auto") ? atoi(e) : 512;
    return v < 1 ? 1 : v > 8192 ? 8192 : v;
}
/* COLI_VK_CHAIN_SLICE: the weighted multiply-adds one submission of a prompt takes (vkc_slice), 2^35 unless set:
 * far below the 2 s after which amdgpu resets a job. */
static long long e55c_slice(void) {
    static long long v = -1;
    if (v < 0) {
        const char *e = getenv("COLI_VK_CHAIN_SLICE");
        v = e && *e ? atoll(e) : 1LL << 35;
        if (v < 0) v = 0;
    }
    return v;
}
/* The context the DSA mirrors and the indexer's scratch are first sized for; they grow past it. */
static int e55c_ctx0(const Cfg *c) { return c->max_positions < 8192 ? c->max_positions : 8192; }

/* ---- the matrices on the device ------------------------------------------------------------------------------- */
/* A checkpoint matrix in its own format: e4m3 as fmt 12 with each 128 x 128 block's scale written out for its rows
 * (a scale per row per bi columns), bf16 as fmt 11, f32 as fmt 10. NULL: the device refused it. */
static ColiVkTensor *e55c_up(const WM *w) {
    ColiVkTensor *t = NULL;
    int ok = 0;
    if (w->w && w->fmt == WM_FP8 && w->I % w->bi == 0) {
        const int groups = w->I / w->bi;
        float *s = malloc((size_t)w->O * groups * sizeof(float));
        for (int o = 0; s && o < w->O; o++)
            for (int g = 0; g < groups; g++) s[(size_t)o * groups + g] = w->s[(size_t)(o / w->bo) * w->si + g];
        ok = s && coli_vk_tensor_ensure(&t, w->w, s, 12, w->I, w->O, w->bi);
        free(s);
    } else if (w->w && w->fmt != WM_FP8)
        ok = coli_vk_tensor_ensure(&t, w->w, NULL, w->fmt == WM_BF16 ? 11 : 10, w->I, w->O, 0);
    return ok ? t : NULL;
}
/* Two matrices of one format and width stacked (a's rows, then b's) as one: the two routers in one matmul, a row's
 * logits [router0 | router1] as the device's routing reads them (chain_route's kind 3). */
static int e55c_stackable(const WM *a, const WM *b) {
    return a->w && b->w && a->fmt == b->fmt && a->I == b->I &&
           (a->fmt != WM_FP8 || (a->bo == b->bo && a->bi == b->bi && a->si == b->si && a->O % a->bo == 0));
}
static ColiVkTensor *e55c_up_stack(const WM *a, const WM *b) {
    if (!e55c_stackable(a, b)) return NULL;
    const size_t es = a->fmt == WM_FP8 ? 1 : a->fmt == WM_BF16 ? 2 : 4, na = (size_t)a->O * a->I * es;
    WM w = *a;
    w.O = a->O + b->O;
    w.w = malloc(na + (size_t)b->O * b->I * es);
    w.s = NULL;
    if (w.w && a->fmt == WM_FP8) {
        const size_t sa = (size_t)(a->O / a->bo) * a->si, sb = (size_t)((b->O + b->bo - 1) / b->bo) * b->si;
        if ((w.s = malloc((sa + sb) * sizeof(float)))) {
            memcpy(w.s, a->s, sa * sizeof(float));
            memcpy(w.s + sa, b->s, sb * sizeof(float));
        }
    }
    ColiVkTensor *t = NULL;
    if (w.w && (a->fmt != WM_FP8 || w.s)) {
        memcpy(w.w, a->w, na);
        memcpy((uint8_t *)w.w + na, b->w, (size_t)b->O * b->I * es);
        t = e55c_up(&w);
    }
    free(w.w);
    free(w.s);
    return t;
}
/* A matrix as vkc_fit counts it: its device bytes into *b, its payload (coli_vk_mem_info's count) into *mm */
static void e55c_count_t(size_t *b, size_t *mm, int fmt, int I, int O, int gs) {
    *b += vkc_fit_tensor(fmt, I, O, gs);
    *mm += coli_vk_tensor_payload(fmt, I, O, gs);
}
static void e55c_count_wm(size_t *b, size_t *mm, const WM *w) {
    if (w->fmt == WM_FP8) e55c_count_t(b, mm, 12, w->I, w->O, w->bi);
    else e55c_count_t(b, mm, w->fmt == WM_BF16 ? 11 : 10, w->I, w->O, 0);
}
/* f32 rows from the host, O x I */
static ColiVkTensor *e55c_f32(const float *rows, int O, int I) {
    ColiVkTensor *t = NULL;
    return coli_vk_tensor_ensure(&t, rows, NULL, 10, I, O, 0) ? t : NULL;
}
/* An mHC site's mix stored [hc*dim][mix] as the device's [mix][hc*dim]. */
static ColiVkTensor *e55c_mix(const Cfg *c, const WF *fn) {
    const int flat = c->hc_mult * c->dim, nm = (2 + c->hc_mult) * c->hc_mult;
    float *t = malloc((size_t)flat * nm * sizeof(float));
    if (!t) return NULL;
    for (int i = 0; i < flat; i++)
        for (int r = 0; r < nm; r++) t[(size_t)r * flat + i] = fn->w[(size_t)i * nm + r];
    ColiVkTensor *d = e55c_f32(t, nm, flat);
    free(t);
    return d;
}

static const char *e55c_unsupported(const Model *m) {
    const Cfg *c = &m->c;
    int ratio = 0;
    for (int i = 0; i < c->n_layers; i++) {
        if (m->L[i].dsa) continue;
        if (ratio && c->compress_ratio[i] != ratio) return "HCA layers of more than one compression ratio";
        ratio = c->compress_ratio[i];
    }
    if (c->head_dim > 1024 || c->rope_dim < 2 || c->hc_mult > 8 || c->hc_iters < 1)
        return "a geometry its ops do not take";
    if (c->mla_kv_lora + c->mla_rope > 1024 || c->mla_nope > 1024 || c->index_n_heads > 256)
        return "a DSA geometry its ops do not take";
    if (c->window + c->index_topk > E55C_LIST_MAX) return "a window and top-k past the attention's list";
    if (c->situ_lbeta <= 0.0f) return "a SiTU-GLU without the up projection's clamp";
    for (int i = c->first_dense; i < c->n_layers; i++)
        if (!e55c_stackable(&m->L[i].router0, &m->L[i].router1)) return "two routers that do not stack";
    return NULL;
}

/* ---- the host's writes: the device's copies follow ----------------------------------------------------------- */
static void e55c_lower(Model *m, int pos) {
    E55Chain *ch = g_e55c;
    if (!ch || !ch->ok) return;
    if (pos < 0) pos = 0;
    if (ch->valid > pos) ch->valid = 0;
    for (int i = 0; i < ch->n; i++) {
        const int lim = m->L[i].dsa ? pos : pos / m->c.compress_ratio[i];
        if (ch->L[i].cvalid > lim) ch->L[i].cvalid = lim;
    }
}

/* ---- sizes ------------------------------------------------------------------------------------------------------ */
/* What layer i puts on the device at setup (its matrices, its mHC mixes, its state at the first context), as vkc_fit
 * counts it; *mat its matrices' payload. */
static size_t e55c_layer_bytes(const Model *m, int i, int Wd, size_t *mat) {
    const Cfg *c = &m->c;
    const Layer *l = &m->L[i];
    const int HD = c->hc_mult * c->dim, nm = (2 + c->hc_mult) * c->hc_mult, hd = c->head_dim, P = e55c_ctx0(c);
    size_t b = 0, mm = 0;
    e55c_count_t(&b, &mm, 10, HD, nm, 0);
    e55c_count_t(&b, &mm, 10, HD, nm, 0);
    const WM *w[] = {&l->gate_o,   &l->wo,         &l->wq_a,     &l->wq_b,   &l->wkv,      &l->wo_a,
                     &l->comp_wkv, &l->comp_wgate, &l->q_a,      &l->q_b,    &l->kv_a,     &l->idx_wq_b,
                     &l->idx_wk,   &l->idx_wproj,  &l->mlp_gate, &l->mlp_up, &l->mlp_down, &l->router0,
                     &l->router1,  &l->fc1,        &l->fc2,      &l->sh_w1,  &l->sh_w3,    &l->sh_w2};
    for (size_t k = 0; k < sizeof w / sizeof *w; k++)
        if (w[k]->w) e55c_count_wm(&b, &mm, w[k]);
    if (!l->dsa) {
        const int r = c->compress_ratio[i];
        b += vkc_fit_buf((size_t)Wd * hd * 4) + vkc_fit_buf((size_t)2 * r * hd * 4) +
             vkc_fit_buf((size_t)(P / r + 1) * hd * 4);
    } else {
        const int H = c->mla_heads, L = c->mla_kv_lora;
        e55c_count_t(&b, &mm, 10, L, H * c->mla_nope, 0);
        e55c_count_t(&b, &mm, 10, L, H * c->mla_v, 0);
        b += vkc_fit_buf((size_t)P * (L + c->mla_rope) * 4) + vkc_fit_buf((size_t)P * c->index_head_dim * 4);
    }
    *mat = mm;
    return b;
}

/* The scratch of a chunk of `rows` rows (reserve 1: made, else only counted), its bytes. */
static long long g_e55c_count = -1;
static int e55c_res(VkcBuf **b, size_t floats, int kind) {
    if (g_e55c_count >= 0) {
        g_e55c_count += (long long)(floats ? floats : 1) * 4;
        return 1;
    }
    return vkc_reserve(b, (floats ? floats : 1) * sizeof(float), kind);
}
static int e55c_scratch(E55Chain *ch, const Model *m, int rows) {
    const Cfg *c = &m->c;
    const size_t r = (size_t)rows, D = c->dim, HD = (size_t)c->hc_mult * D, nm = (size_t)(2 + c->hc_mult) * c->hc_mult;
    const size_t hr = 2 * (size_t)c->hc_mult + (size_t)c->hc_mult * c->hc_mult, hd = c->head_dim, nh = c->n_heads;
    const size_t QL = (size_t)(c->q_lora > c->mla_q_lora ? c->q_lora : c->mla_q_lora),
                 GR = (size_t)c->o_groups * c->o_lora;
    const size_t H = c->mla_heads, row = (size_t)c->mla_kv_lora + c->mla_rope, qk = (size_t)c->mla_nope + c->mla_rope;
    const size_t vd = c->mla_v, ihd = c->index_head_dim, inh = c->index_n_heads > 0 ? c->index_n_heads : 1;
    const size_t inter = (size_t)(c->inter > c->moe_inter ? c->inter : c->moe_inter), E = c->n_routed;
    const size_t big = nh * hd > H * row ? nh * hd : H * row, gates = GR > H * vd ? GR : H * vd;
    const size_t groups = r / (size_t)(ch->ratio > 0 ? ch->ratio : 1) + 2, rd = c->rope_dim, mrd = c->mla_rope;
    const size_t lat = c->moe_latent, K = c->n_activated, dr = VKC_DMOE_ROWS; /* dr: an in-frame step's rows */
    return e55c_res(&ch->xs, r * HD, VKC_DEV) && e55c_res(&ch->xn, r * HD, VKC_DEV) &&
           e55c_res(&ch->mix, r * nm, VKC_DEV) && e55c_res(&ch->hpa, r * hr, VKC_DEV) &&
           e55c_res(&ch->hpf, r * hr, VKC_DEV) && e55c_res(&ch->col, r * D, VKC_DEV) &&
           e55c_res(&ch->nrm, r * D, VKC_DEV) && e55c_res(&ch->br, r * D, VKC_DEV) &&
           e55c_res(&ch->fo, r * D, VKC_DEV) && e55c_res(&ch->qa, r * QL, VKC_DEV) &&
           e55c_res(&ch->qr, r * QL, VKC_DEV) && e55c_res(&ch->q, r * big, VKC_DEV) &&
           e55c_res(&ch->kv, r * hd, VKC_DEV) && e55c_res(&ch->heads, r * big, VKC_DEV) &&
           e55c_res(&ch->mixed, r * (nh * hd > H * vd ? nh * hd : H * vd), VKC_DEV) &&
           e55c_res(&ch->gate, r * gates, VKC_DEV) && e55c_res(&ch->grp, r * GR, VKC_DEV) &&
           e55c_res(&ch->craw, r * hd, VKC_DEV) && e55c_res(&ch->cscr, r * hd, VKC_DEV) &&
           e55c_res(&ch->dq, r * H * qk, VKC_DEV) && e55c_res(&ch->kva, r * row, VKC_DEV) &&
           e55c_res(&ch->ik, r * ihd, VKC_DEV) && e55c_res(&ch->o, r * H * vd, VKC_DEV) &&
           e55c_res(&ch->iq, r * inh * ihd, VKC_DEV) && e55c_res(&ch->ihw, r * inh, VKC_DEV) &&
           e55c_res(&ch->isc, (size_t)ch->iscw, VKC_DEV) && e55c_res(&ch->gs, r * inter, VKC_DEV) &&
           e55c_res(&ch->us, r * inter, VKC_DEV) && e55c_res(&ch->hs, r * inter, VKC_DEV) &&
           e55c_res(&ch->ds, r * D, VKC_DEV) && e55c_res(&ch->cs, r * (rd + mrd) + groups * rd, VKC_DEV) &&
           e55c_res(&ch->dlist, r * (size_t)(ch->K + ch->W), VKC_DEV) && e55c_res(&ch->l0d, r * 2 * E, VKC_DOWN) &&
           e55c_res(&ch->zd, r * lat, VKC_DOWN) && e55c_res(&ch->zs, r * lat, VKC_UP) &&
           e55c_res(&ch->xd, r * HD, VKC_DOWN) && e55c_res(&ch->rl, dr * 2 * E, VKC_DEV) &&
           e55c_res(&ch->zl, dr * lat, VKC_DEV) && e55c_res(&ch->rid, dr * K, VKC_DOWN) &&
           e55c_res(&ch->rw, dr * K, VKC_DOWN) && e55c_res(&ch->hid, dr * K * ((size_t)c->moe_inter + lat), VKC_DEV) &&
           e55c_res(&ch->ym, dr * lat, VKC_DEV) && e55c_res(&ch->ys, dr * lat, VKC_DEV) &&
           e55c_res(&ch->rlk, 2 * E, VKC_DOWN);
}
static size_t e55c_scratch_bytes(E55Chain *ch, const Model *m, int rows) {
    g_e55c_count = 0;
    e55c_scratch(ch, m, rows);
    const size_t b = (size_t)g_e55c_count;
    g_e55c_count = -1;
    return b;
}

/* ---- setup ------------------------------------------------------------------------------------------------------ */
static int e55c_layer_up(E55Chain *ch, Model *m, int i) {
    const Cfg *c = &m->c;
    Layer *l = &m->L[i];
    E55cLayer *d = &ch->L[i];
    const int hd = c->head_dim, P = e55c_ctx0(c);
    int ok = (d->fna = e55c_mix(c, &l->hc_attn_fn)) && (d->fnf = e55c_mix(c, &l->hc_ffn_fn)) &&
             (d->gate_o = e55c_up(&l->gate_o)) && (d->wo = e55c_up(&l->wo));
    if (ok && !l->dsa) {
        const int r = c->compress_ratio[i];
        ok = (d->wq_a = e55c_up(&l->wq_a)) && (d->wq_b = e55c_up(&l->wq_b)) && (d->wkv = e55c_up(&l->wkv)) &&
             (d->wo_a = e55c_up(&l->wo_a)) && (d->comp_wkv = e55c_up(&l->comp_wkv)) &&
             (d->comp_wgate = e55c_up(&l->comp_wgate)) && (d->win = vkc_buf((size_t)ch->Wd * hd * 4, VKC_DEV)) &&
             (d->ring = vkc_buf((size_t)2 * r * hd * 4, VKC_DEV)) &&
             (d->ckv = vkc_buf((size_t)(P / r + 1) * hd * 4, VKC_DEV));
        d->ccap = P / r + 1;
    } else if (ok) {
        const int H = c->mla_heads, L = c->mla_kv_lora;
        ok = (d->q_a = e55c_up(&l->q_a)) && (d->q_b = e55c_up(&l->q_b)) && (d->kv_a = e55c_up(&l->kv_a)) &&
             (d->idx_wq_b = e55c_up(&l->idx_wq_b)) && (d->idx_wk = e55c_up(&l->idx_wk)) &&
             (d->idx_wproj = e55c_up(&l->idx_wproj)) && (d->k_b = e55c_f32(l->k_b, H * c->mla_nope, L)) &&
             (d->v_b = e55c_f32(l->v_b, H * c->mla_v, L)) &&
             (d->mla = vkc_buf((size_t)P * (L + c->mla_rope) * 4, VKC_DEV)) &&
             (d->ikey = vkc_buf((size_t)P * c->index_head_dim * 4, VKC_DEV));
        d->ccap = P;
    }
    if (ok && i < c->first_dense)
        ok = (d->mlp_gate = e55c_up(&l->mlp_gate)) && (d->mlp_up = e55c_up(&l->mlp_up)) &&
             (d->mlp_down = e55c_up(&l->mlp_down));
    else if (ok)
        ok = (d->router = e55c_up_stack(&l->router0, &l->router1)) &&
             (d->fc1 = e55c_up(&l->fc1)) && (d->fc2 = e55c_up(&l->fc2)) && (d->sh_w1 = e55c_up(&l->sh_w1)) &&
             (d->sh_w3 = e55c_up(&l->sh_w3)) && (d->sh_w2 = e55c_up(&l->sh_w2));
    d->cvalid = 0;
    return ok;
}
static void e55c_layer_free(E55Chain *ch, int i) {
    E55cLayer *d = &ch->L[i];
    ColiVkTensor **t[] = {&d->fna,        &d->fnf,       &d->wq_a,   &d->wq_b, &d->wkv,      &d->wo_a,   &d->comp_wkv,
                          &d->comp_wgate, &d->q_a,       &d->q_b,    &d->kv_a, &d->k_b,      &d->v_b,    &d->idx_wq_b,
                          &d->idx_wk,     &d->idx_wproj, &d->gate_o, &d->wo,   &d->mlp_gate, &d->mlp_up, &d->mlp_down,
                          &d->router,     &d->fc1,       &d->fc2,    &d->sh_w1, &d->sh_w3,   &d->sh_w2};
    VkcBuf **b[] = {&d->win, &d->ring, &d->ckv, &d->mla, &d->ikey};
    vkc_layer_free(t, (int)(sizeof t / sizeof *t), b, (int)(sizeof b / sizeof *b));
    d->ccap = d->cvalid = 0;
}

/* The parameter arena's layout for the first n layers: per layer its norms, mHC scales and bases, sinks, VHA's mix
 * and the compressor's APE. Its floats. */
static size_t e55c_layout(E55Chain *ch, const Model *m, int n_layers) {
    const Cfg *c = &m->c;
    const int D = c->dim, nm = (2 + c->hc_mult) * c->hc_mult;
    size_t n = 0;
    for (int i = 0; i < n_layers; i++) {
        const Layer *l = &m->L[i];
        E55cLayer *d = &ch->L[i];
        const int heads = l->dsa ? c->mla_heads : c->n_heads;
        d->o_an = n;
        n += D;
        d->o_fn = n;
        n += D;
        d->o_hca = n;
        n += 3 + nm;
        d->o_hcf = n;
        n += 3 + nm;
        d->o_sink = n;
        n += heads;
        d->o_vha = n;
        n += (size_t)heads * heads;
        if (!l->dsa) {
            d->o_qn = n;
            n += c->q_lora;
            d->o_kn = n;
            n += c->head_dim;
            d->o_cn = n;
            n += c->head_dim;
            d->o_ape = n;
            n += (size_t)c->compress_ratio[i] * c->head_dim;
        } else {
            d->o_qn = n;
            n += c->mla_q_lora;
            d->o_kn = n;
            n += c->mla_kv_lora;
            d->o_ikw = n;
            n += c->index_head_dim;
            d->o_ikb = n;
            n += c->index_head_dim;
        }
        if (i >= c->first_dense) {
            d->o_lat = n;
            n += c->moe_latent;
            d->o_eb = n;
            n += 2 * (size_t)c->n_routed;
        }
    }
    return n;
}
static int e55c_params(E55Chain *ch, Model *m) {
    const Cfg *c = &m->c;
    const int D = c->dim, nm = (2 + c->hc_mult) * c->hc_mult;
    const size_t n = e55c_layout(ch, m, ch->n);
    float *a = calloc(n ? n : 1, sizeof(float));
    if (!a || !(ch->prm = vkc_buf((n ? n : 1) * sizeof(float), VKC_DEV))) {
        free(a);
        return 0;
    }
    for (int i = 0; i < ch->n; i++) {
        const Layer *l = &m->L[i];
        const E55cLayer *d = &ch->L[i];
        const int heads = l->dsa ? c->mla_heads : c->n_heads;
        memcpy(a + d->o_an, l->attn_norm.w, (size_t)D * 4);
        memcpy(a + d->o_fn, l->ffn_norm.w, (size_t)D * 4);
        memcpy(a + d->o_hca, l->hc_attn_scale, 12);
        memcpy(a + d->o_hca + 3, l->hc_attn_base.w, (size_t)nm * 4);
        memcpy(a + d->o_hcf, l->hc_ffn_scale, 12);
        memcpy(a + d->o_hcf + 3, l->hc_ffn_base.w, (size_t)nm * 4);
        memcpy(a + d->o_sink, l->sink.w, (size_t)heads * 4);
        memcpy(a + d->o_vha, l->vha, (size_t)heads * heads * 4);
        if (!l->dsa) {
            memcpy(a + d->o_qn, l->q_norm.w, (size_t)c->q_lora * 4);
            memcpy(a + d->o_kn, l->kv_norm.w, (size_t)c->head_dim * 4);
            memcpy(a + d->o_cn, l->comp_norm.w, (size_t)c->head_dim * 4);
            memcpy(a + d->o_ape, l->comp_ape.w, (size_t)c->compress_ratio[i] * c->head_dim * 4);
        } else {
            memcpy(a + d->o_qn, l->q_a_norm.w, (size_t)c->mla_q_lora * 4);
            memcpy(a + d->o_kn, l->kv_a_norm.w, (size_t)c->mla_kv_lora * 4);
            memcpy(a + d->o_ikw, l->idx_knorm_w.w, (size_t)c->index_head_dim * 4);
            memcpy(a + d->o_ikb, l->idx_knorm_b.w, (size_t)c->index_head_dim * 4);
        }
        if (i >= c->first_dense) {
            if (l->latent_norm.w) memcpy(a + d->o_lat, l->latent_norm.w, (size_t)c->moe_latent * 4);
            memcpy(a + d->o_eb, l->e_bias.w, (size_t)c->n_routed * 4);
            memcpy(a + d->o_eb + c->n_routed, l->e_scale.w, (size_t)c->n_routed * 4);
        }
    }
    const int ok = vkc_begin() && vkc_write(ch->prm, 0, a, n * sizeof(float)) && vkc_submit(1);
    free(a);
    return ok;
}

/* The decision and the placement, before the expert tier sizes itself (the trunk's device copies and the chain's
 * scratch count as used). */
static void e55c_start(Model *m) {
    const Cfg *c = &m->c;
    if (!g_vk_ready) return;
    /* chain_mhcd's hyper-connections unless COLI_VK_MHC_DEC says otherwise: the same bits, and a decode step 158 ms
     * against 168 on a Radeon RX 6900 XT (the split's Sinkhorn rounds, 86 a step, in registers) */
    setenv("COLI_VK_MHC_DEC", "7", 0);
    const int on = coli_vk_chain_decide("ernie55", vkt_wanted() && c->n_routed > 0, COLI_VK_CHAIN_UNMEASURED);
    const char *why = e55c_unsupported(m);
    if (on && why) fprintf(stderr, "[VK] ernie55 chain: %s; the CPU runs the layers\n", why);
    if (!on || why) return;
    if (!(g_e55c_inited = vkc_init()) ||
        !(vkc_mhc_ready() && vkc_dsv4_ready() && vkc_mla_ready() && vkc_ares_ready())) {
        fprintf(stderr, "[VK] ernie55: the chain's pipelines did not come up (chain_mhc, chain_dsv4, chain_mla, "
                        "chain_ares): the dense chain stays off\n");
        return;
    }
    E55Chain *ch = calloc(1, sizeof *ch);
    if (!ch || !(ch->L = calloc((size_t)c->n_layers, sizeof *ch->L))) {
        free(ch);
        return;
    }
    ch->rows = e55c_rows_env();
    ch->W = c->window;
    ch->Wd = ch->W + ch->rows;
    ch->K = c->index_topk;
    for (int i = 0; i < c->n_layers; i++)
        if (!m->L[i].dsa) ch->ratio = c->compress_ratio[i];
    ch->iscw = ch->rows * e55c_ctx0(c);
    /* how many layers fit beside the scratch and the parameters, the head (the tail) when every layer does */
    size_t *per = calloc((size_t)c->n_layers, sizeof(size_t)), *mat = calloc((size_t)c->n_layers, sizeof(size_t));
    if (!per || !mat) {
        free(per);
        free(mat);
        free(ch->L);
        free(ch);
        return;
    }
    for (int i = 0; i < c->n_layers; i++) per[i] = e55c_layer_bytes(m, i, ch->Wd, &mat[i]);
    const size_t fixed = e55c_scratch_bytes(ch, m, ch->rows) + vkc_fit_buf(e55c_layout(ch, m, c->n_layers) * 4);
    size_t tail = 0, tail_mat = 0;
    e55c_count_wm(&tail, &tail_mat, &m->head);
    ch->n = vkc_fit("ernie55", c->n_layers, per, mat, fixed, tail, &g_e55c_fit);
    free(per);
    free(mat);
    int n = ch->n;
    for (int i = 0; i < n; i++) {
        if (e55c_layer_up(ch, m, i)) vkc_fit_mark(&g_e55c_fit, i);
        else { /* the chain stops before it */ e55c_layer_free(ch, i);
            vkc_fit_shrink("ernie55", &g_e55c_fit, i,
                           vkc_lost() ? "the device was lost" : "a matrix the device refused");
            n = i;
        }
    }
    ch->n = n;
    if (n == c->n_layers && g_e55c_fit.tail) ch->head = e55c_up(&m->head);
    if (n < 1 || !e55c_params(ch, m) || !e55c_scratch(ch, m, ch->rows)) {
        for (int i = 0; i < n; i++) e55c_layer_free(ch, i);
        if (n > 0)
            fprintf(stderr, "[VK] ernie55 chain: its parameters or scratch did not reach the device; the CPU "
                            "runs the layers\n");
        coli_vk_tensor_free(ch->head);
        free(ch->L);
        free(ch);
        return;
    }
    vkc_fit_placed("ernie55", &g_e55c_fit);
    ch->ok = 1;
    g_e55c = ch;
    g_e55c_on = on;
    /* the routed experts in the frame (COLI_VK_CHAIN_MOE=0: the host's step a layer); chain_moe's pipeline made
     * now, before the tier fills the device */
    ch->dmoe = vkc_dmoe_wanted() && n > c->first_dense && c->n_routed <= VKC_ROUTE_EMAX &&
               c->n_activated <= VKC_ROUTE_KMAX && vkc_route_ready() && vkc_moe_ready() && vkc_ev_ready();
    if (ch->dmoe) {
        VkcPrewarm pw = {0};
        pw.moe = 1;
        pw.moe_d = c->moe_latent;
        pw.moe_i = c->moe_inter;
        vkc_prewarm(&pw);
    }
    int dsa = 0;
    for (int i = 0; i < n; i++) dsa += m->L[i].dsa;
    size_t bytes = 0, tensors = 0;
    coli_vk_mem_info(&bytes, &tensors);
    fprintf(stderr,
            "[VK] ernie55 chain: %d of %d layers on the device (%d HCA, %d DSA), %d streams, prompt chunks of "
            "%d rows, the head %s, the routed experts %s; %zu matrices (%.1f MiB)\n",
            n, c->n_layers, n - dsa, dsa, c->hc_mult, ch->rows, ch->head ? "on the device" : "on the CPU",
            ch->dmoe ? "in the frame" : "a host step a layer", tensors, bytes / 1048576.0);
}

/* ---- one layer's pieces --------------------------------------------------------------------------------------- */
static int e55c_norm(E55Chain *ch, VkcBuf *x, size_t xo, int xrow, size_t wo, VkcBuf *y, size_t yo, int yrow, int rows,
                     int D, float eps) {
    VkcNorm p = {rows, D, 1, (int)xo, xrow, D, (int)yo, yrow, D, (int)wo, 0, 0, eps, 1.f};
    return vkc_norm(x, ch->prm, y, &p);
}
/* An mHC site: the mix, the split (ERNIE's factor) into hp, the collapse with its own pre, the norm into nrm. */
static int e55c_pre(E55Chain *ch, const Cfg *c, ColiVkTensor *fn, size_t hco, VkcBuf *hp, size_t lno, int n) {
    const int H = c->hc_mult, D = c->dim, HD = H * D, nm = (2 + H) * H, hr = 2 * H + H * H;
    VkcMhc sp = {n, H, D, c->hc_iters, 0, HD, 0, nm, 0, hr, 0, D, (int)hco, 1, c->norm_eps, c->hc_eps, 0.f};
    return vkc_matmul(fn, ch->xs, 0, ch->mix, 0, n) &&
           vkc_mhc(VKC_MHC_SPLIT, ch->xs, ch->mix, hp, ch->prm, NULL, &sp) &&
           vkc_mhc_norm(ch->xs, hp, ch->prm, ch->col, ch->nrm, &sp, (int)lno, c->norm_eps);
}
/* mHC's exit: xn = comb(xs) + post * br (ffn: br = fo + ds, the routed part and the shared expert), then swap */
static int e55c_post(E55Chain *ch, const Cfg *c, VkcBuf *hp, int n, int ffn) {
    const int H = c->hc_mult, D = c->dim, HD = H * D, hr = 2 * H + H * H;
    VkcMhc po = {n, H, D, c->hc_iters, 0, HD, 0, D, 0, hr, 0, HD, 0, 0, c->norm_eps, c->hc_eps, 0.f};
    if (!(ffn ? vkc_mhc_post2(ch->xs, ch->fo, ch->ds, ch->br, hp, ch->xn, &po)
              : vkc_mhc(VKC_MHC_POST, ch->xs, ch->br, hp, NULL, ch->xn, &po)))
        return 0;
    VkcBuf *t = ch->xs;
    ch->xs = ch->xn;
    ch->xn = t;
    return 1;
}
/* RoPE on interleaved pairs in place: nseg segments, per_row a row, the table's rows at cs_off */
static int e55c_rope(E55Chain *ch, VkcBuf *x, int nseg, int per_row, int rd, int x_off, int x_row, int x_seg,
                     int cs_off, int inverse) {
    VkcDsRope p = {nseg, per_row, rd, x_off, x_row, x_seg, cs_off, rd, inverse, 0};
    return vkc_dsv4_rope(x, ch->cs, &p);
}

/* The forward being recorded: its positions, the chunk's, and where the chunk's tables sit in ch->cs. */
typedef struct {
    int start, n, pb, nr, cs_mla, cs_grp, LRh;
} E55cFwd;

/* COLI_VK_MQATTN (1 unless 0): a prompt chunk's HCA attention (8 rows or more) on chain_mqattn.comp (vkc_mqa_attn),
 * 32 heads of a row a workgroup as two tiled GEMMs over the listed rows they all share (MQA), instead of
 * chain_dsattn.comp's multiply-add a float read from shared memory: a 1739-row prompt spent 11.3 of its 19.4 s of
 * device time in that attention on a Radeon RX 6900 XT. Its sums run in another order (the low bits of a prompt's
 * rows); decode steps keep chain_dsattn, their 64 heads would fill 2 workgroups. */
static int e55c_mqattn_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("COLI_VK_MQATTN");
        on = !(e && *e == '0');
    }
    return on;
}
/* An HCA layer's attention for the chunk, into br. */
static int e55c_hca(E55Chain *ch, Model *m, int i, const E55cFwd *f) {
    const Cfg *c = &m->c;
    E55cLayer *d = &ch->L[i];
    const int hd = c->head_dim, nh = c->n_heads, rd = c->rope_dim, QL = c->q_lora, r = c->compress_ratio[i];
    const int nr = f->nr, pb = f->pb, qrow = nh * hd, G = c->o_groups, R = c->o_lora;
    VkcNorm qn = {nr * nh, hd, nh, 0, qrow, hd, 0, qrow, hd, 0, 0, 2, c->norm_eps, 1.f}; /* per head, no weight */
    int ok = vkc_matmul(d->wq_a, ch->nrm, 0, ch->qa, 0, nr) &&
             e55c_norm(ch, ch->qa, 0, QL, d->o_qn, ch->qr, 0, QL, nr, QL, c->norm_eps) &&
             vkc_matmul(d->wq_b, ch->qr, 0, ch->q, 0, nr) && vkc_norm(ch->q, ch->prm, ch->q, &qn) &&
             e55c_rope(ch, ch->q, nr * nh, nh, rd, hd - rd, qrow, hd, 0, 0) &&
             vkc_matmul(d->wkv, ch->nrm, 0, ch->kv, 0, nr) &&
             e55c_norm(ch, ch->kv, 0, hd, d->o_kn, ch->kv, 0, hd, nr, hd, c->norm_eps) &&
             e55c_rope(ch, ch->kv, nr, 1, rd, hd - rd, hd, 0, 0, 0);
    VkcRegion *rg = ok ? malloc((size_t)nr * sizeof *rg) : NULL; /* the new rows into the window ring */
    if (!rg) return 0;
    for (int s = 0; s < nr; s++) rg[s] = (VkcRegion){(size_t)((pb + s) % ch->Wd) * hd, (size_t)s * hd, (size_t)hd};
    ok = vkc_copy_regions(d->win, ch->kv, rg, nr);
    free(rg);
    /* the compressor: its group on the device, the groups this chunk closes pooled into ckv, normed, rotated at
     * their first position */
    const int g0 = pb / r, np = (pb + nr) / r - g0;
    VkcDsComp cp = {nr, pb, r, hd, hd, 0, 0, hd, 0, hd, (int)d->o_ape, 0, hd, 0};
    ok = ok && vkc_matmul(d->comp_wkv, ch->nrm, 0, ch->craw, 0, nr) &&
         vkc_matmul(d->comp_wgate, ch->nrm, 0, ch->cscr, 0, nr) &&
         vkc_dsv4_compress(ch->craw, ch->cscr, d->ring, ch->prm, d->ckv, &cp) &&
         (np == 0 ||
          (e55c_norm(ch, d->ckv, (size_t)g0 * hd, hd, d->o_cn, d->ckv, (size_t)g0 * hd, hd, np, hd, c->norm_eps) &&
           e55c_rope(ch, d->ckv, np, 1, rd, g0 * hd + hd - rd, hd, 0, f->cs_grp, 0)));
    if (!ok) return 0;
    VkcDsAttn a = {nr, nh, hd,   f->LRh, 0,    f->LRh,         ch->Wd, 0,
                   0,  0,  qrow, 0,      qrow, (int)d->o_sink, 0,      1.0f / sqrtf((float)hd)};
    VkcEw mix = {VKC_EW_HEADMIX, nr * nh * hd, hd, nh, 0, 0, 0, 0, 0, 0, (int)d->o_vha, 1.f};
    VkcHgemv g = {0, nr, G, R, R, 0, 0, qrow, qrow / G, 0, G * R, R, 0, G * R, 1};
    return ((nr >= 8 && e55c_mqattn_on() && vkc_mqa_attn(ch->q, d->win, d->ckv, ch->hlist, ch->prm, ch->heads, &a)) ||
            vkc_dsv4_attn(ch->q, d->win, d->ckv, ch->hlist, ch->prm, ch->heads, &a)) &&
           e55c_rope(ch, ch->heads, nr * nh, nh, rd, hd - rd, qrow, hd, 0, 1) &&
           vkc_ew(ch->mixed, ch->heads, NULL, NULL, ch->prm, &mix) &&
           vkc_matmul(d->gate_o, ch->qr, 0, ch->gate, 0, nr) &&
           vkc_mla_hgemm(d->wo_a, ch->mixed, ch->grp, ch->gate, &g) && vkc_matmul(d->wo, ch->grp, 0, ch->br, 0, nr);
}

/* E55_DSSCORE (1 unless 0): a prompt chunk's indexer scores (8 rows or more) as a tiled GEMM
 * (vkc_dsv4_score_tiled): chain_dsv4's one thread a (key, head) ran at 0.3 TFLOPS, 9 of a 7.3k-token prompt's 30 s
 * of device time; a decode step's row keeps it. */
static int e55c_dsscore_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("E55_DSSCORE");
        on = !(e && *e == '0');
    }
    return on;
}
/* A DSA layer's attention for the chunk, into br. */
static int e55c_dsa(E55Chain *ch, Model *m, int i, const E55cFwd *f) {
    const Cfg *c = &m->c;
    E55cLayer *d = &ch->L[i];
    const int H = c->mla_heads, L = c->mla_kv_lora, nope = c->mla_nope, rd = c->mla_rope, vd = c->mla_v,
              ql = c->mla_q_lora;
    const int row = L + rd, qk = nope + rd, ihd = c->index_head_dim, inh = c->index_n_heads, nr = f->nr, pb = f->pb;
    const int E = f->start + f->n, width = E - ch->W > 0 ? E - ch->W : 0, LR = ch->K + ch->W;
    int ok = vkc_matmul(d->q_a, ch->nrm, 0, ch->qa, 0, nr) &&
             e55c_norm(ch, ch->qa, 0, ql, d->o_qn, ch->qr, 0, ql, nr, ql, c->norm_eps) &&
             vkc_matmul(d->gate_o, ch->qr, 0, ch->gate, 0, nr) && vkc_matmul(d->q_b, ch->qr, 0, ch->dq, 0, nr) &&
             vkc_matmul(d->kv_a, ch->nrm, 0, ch->kva, 0, nr) && vkc_matmul(d->idx_wk, ch->nrm, 0, ch->ik, 0, nr) &&
             e55c_rope(ch, ch->dq, nr * H, H, rd, nope, H * qk, qk, f->cs_mla, 0) &&
             e55c_norm(ch, ch->kva, 0, row, d->o_kn, d->mla, (size_t)pb * row, row, nr, L, c->norm_eps);
    VkcRegion *rg = ok ? malloc((size_t)nr * H * sizeof *rg) : NULL;
    if (!rg) return 0;
    for (int s = 0; s < nr; s++) rg[s] = (VkcRegion){(size_t)(pb + s) * row + L, (size_t)s * row + L, (size_t)rd};
    ok = vkc_copy_regions(d->mla, ch->kva, rg, nr) &&
         e55c_rope(ch, d->mla, nr, 1, rd, pb * row + L, row, 0, f->cs_mla, 0);
    /* the indexer's keys: LayerNorm with bias, NEOX RoPE on the head's leading rope dims */
    VkcMlaRow kn = {nr, 1, 0, ihd, 0, 0, ihd, 0, pb * ihd, ihd, 0, 0, 0, (int)d->o_ikw, (int)d->o_ikb, 1, 1e-6f};
    VkcMlaRow kr = {nr, 1, rd, ihd, VKC_ROPE_HALF, pb * ihd, ihd, 0, pb * ihd, ihd, 0, f->cs_mla, rd, 0, 0, 0, 0.f};
    ok = ok && vkc_mla_lnorm(ch->ik, ch->prm, d->ikey, &kn) && vkc_mla_rope(d->ikey, ch->cs, d->ikey, &kr);
    if (ok && width > 0) { /* the indexer's scores over the positions older than the window, and their top-k */
        VkcMlaRow qr = {nr * inh, inh, rd, ihd, VKC_ROPE_HALF, 0, inh * ihd, ihd, 0, inh * ihd, ihd, f->cs_mla, rd,
                        0,        0,   0,  0.f};
        const float wscale = (1.0f / sqrtf((float)ihd)) * (1.0f / sqrtf((float)inh));
        VkcDsScore sp = {nr, pb - ch->W, 1, inh,   ihd,    width, 0, inh * ihd, 0, inh,
                         0,  ihd,        0, width, wscale, 0,     0, 0,         0};
        VkcDsTopk tp = {nr, width, ch->K, width, 0, LR, 0, 0, 0};
        ok = vkc_matmul(d->idx_wq_b, ch->qr, 0, ch->iq, 0, nr) && vkc_mla_rope(ch->iq, ch->cs, ch->iq, &qr) &&
             vkc_matmul(d->idx_wproj, ch->nrm, 0, ch->ihw, 0, nr) &&
             ((nr >= 8 && e55c_dsscore_on() && vkc_dsv4_score_tiled(ch->iq, ch->ihw, d->ikey, ch->isc, &sp)) ||
              vkc_dsv4_score(ch->iq, ch->ihw, d->ikey, NULL, ch->isc, &sp)) &&
             vkc_dsv4_topk(ch->isc, ch->dlist, &tp);
    }
    /* the absorbed query: [q_nope k_b | q_pe] a head */
    VkcHgemv ab = {1, nr, H, nope, nope, 0, 0, H * qk, qk, 0, H * row, row, 0, 0, 0};
    for (int s = 0; s < nr; s++)
        for (int h = 0; h < H; h++)
            rg[s * H + h] = (VkcRegion){((size_t)s * H + h) * row + L, ((size_t)s * H + h) * qk + nope, (size_t)rd};
    ok = ok && vkc_mla_hgemv(d->k_b, ch->dq, ch->q, NULL, &ab) && vkc_copy_regions(ch->q, ch->dq, rg, nr * H);
    free(rg);
    if (!ok) return 0;
    VkcDsAttn a = {nr, H, row, LR, 0, LR, 0, 0, 0, 0, H * row, 0, H * row, (int)d->o_sink, 0, 1.0f / sqrtf((float)qk)};
    VkcHgemv vb = {0, nr, H, vd, vd, 0, 0, H * row, row, 0, H * vd, vd, 0, 0, 0};
    VkcEw mix = {VKC_EW_HEADMIX, nr * H * vd, vd, H, 0, 0, 0, 0, 0, 0, (int)d->o_vha, 1.f};
    VkcEw gt = {VKC_EW_SIGMUL, nr * H * vd, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
    /* a prompt chunk's: chain_mqattn's tiled form over the rows every head shares (COLI_VK_MQATTN), its values
     * through the latent alone, the dims v_b reads (a 1739-row prompt's DSA attention took most of its 11 s); v_b
     * tiled from 8 rows (vkc_mla_hgemm; a decode step's row keeps the GEMV) */
    return ((nr >= 8 && e55c_mqattn_on() &&
             vkc_mqa_attn_mla(ch->q, d->mla, d->mla, ch->dlist, ch->prm, ch->heads, &a, L)) ||
            vkc_dsv4_attn(ch->q, d->mla, d->mla, ch->dlist, ch->prm, ch->heads, &a)) &&
           vkc_mla_hgemm(d->v_b, ch->heads, ch->o, NULL, &vb) && vkc_ew(ch->mixed, ch->o, NULL, NULL, ch->prm, &mix) &&
           vkc_ew(ch->mixed, ch->mixed, ch->gate, NULL, NULL, &gt) && vkc_matmul(d->wo, ch->mixed, 0, ch->br, 0, nr);
}

/* SiTU-GLU through three matrices (layer 0's FFN, the shared expert): nrm -> out */
static int e55c_glu(E55Chain *ch, const Cfg *c, ColiVkTensor *wg, ColiVkTensor *wu, ColiVkTensor *wd, int inter, int nr,
                    VkcBuf *out) {
    VkcSitu sp = {nr * inter, 0, 0, 0, c->situ_beta, c->situ_lbeta};
    return vkc_matmul(wg, ch->nrm, 0, ch->gs, 0, nr) && vkc_matmul(wu, ch->nrm, 0, ch->us, 0, nr) &&
           vkc_situ(ch->gs, ch->us, ch->hs, &sp) && vkc_matmul(wd, ch->hs, 0, out, 0, nr);
}

/* ---- the routed experts in the frame ----------------------------------------------------------------------------- */
/* A step of up to VKC_DMOE_ROWS rows (decode) keeps each MoE layer in the frame: the routers' logits, the routing
 * (chain_route's kind 3), fc1, the tier's residents through chain_moe (vk_dmoe.h's table, partial: a zero entry is
 * an expert the device does not hold) and the shared expert, while the host computes the other experts from its
 * cache between the device's event and its own (e55c_moe_host); then the two sums, latent_norm and fc2 on the
 * device. The frames go off a layer apart and nothing waits for one: the host records layer i + 1 while the device
 * runs layer i. The tier's books and promotions wait for the step's end (Model.note_hold), since its frames read the
 * residents by address and a promotion may evict one. */

/* E55_LOOKAHEAD=k (0 unless set): a decode step reads the k likeliest experts of the next MoE layer into the RAM
 * cache while its own layer's experts are computed. The guess is the next layer's routing on this layer's FFN
 * input, which the device multiplies beside the route (one router matmul a layer). On a Radeon RX 6900 XT with 100
 * cache slots a layer, k = 4 named routed experts 91% of the time, yet decode ran 6.16 tok/s against 6.41 without:
 * the reads it moved ahead were mostly ones the step's own misses would have queued as early, and its wrong
 * guesses took drive time. */
static int e55c_look_k(int topk) {
    const char *e = getenv("E55_LOOKAHEAD");
    const int k = e && *e ? atoi(e) : 0;
    return k < 0 ? 0 : k > topk ? topk : k > VKC_ROUTE_KMAX ? VKC_ROUTE_KMAX : k;
}
/* At `layer`'s route (ids, one row): the guess made for it counted, and the next MoE layer's guess made and read. */
static void e55c_look(E55Chain *ch, Model *m, int layer, const int *ids) {
    const Cfg *c = &m->c;
    const int E = c->n_routed, K = c->n_activated, nx = layer + 1, k = ch->lk;
    int *had = ch->look[layer];
    for (int j = 0; j < k && had[0] >= 0; j++) {
        ch->look_named++;
        for (int r = 0; r < K; r++) ch->look_hit += ids[r] == had[j];
    }
    had[0] = -1; /* counted once: a step without this layer's guess (a prompt's) counts nothing stale */
    if (nx >= ch->n || nx < c->first_dense) return;
    const float *lg = vkc_ptr(ch->rlk), *bias = m->L[nx].e_bias.w;
    const uint32_t *tab = ch->dm.tabh + (size_t)(nx - ch->dm.lo) * E * COLI_VK_XB_ENTRY;
    float best[VKC_ROUTE_KMAX];
    int *g = ch->look[nx], rd[VKC_ROUTE_KMAX], nrd = 0;
    for (int j = 0; j < k; j++) g[j] = -1;
    for (int e = 0; e < E; e++) { /* the k best by score + bias, as the route orders them */
        const float v = sigmoidf(lg[e]) + sigmoidf(lg[E + e]) + bias[e];
        int at = k;
        while (at > 0 && (g[at - 1] < 0 || v > best[at - 1])) at--;
        if (at >= k) continue;
        for (int j = k - 1; j > at; j--) {
            g[j] = g[j - 1];
            best[j] = best[j - 1];
        }
        g[at] = e;
        best[at] = v;
    }
    for (int j = 0; j < k; j++)
        if (g[j] >= 0 && !tab[(size_t)g[j] * COLI_VK_XB_ENTRY + 18]) rd[nrd++] = g[j];
    if (nrd) mes_prefetch(&m->es, nx, rd, nrd, 0, 0);
    ch->look_read += (unsigned long long)nrd;
}

/* The step's table, read again or patched when the tier's residents changed. 0: the host's step a layer. */
static int e55c_moe_ready(E55Chain *ch, Model *m, int rows) {
    const Cfg *c = &m->c;
    VkcDmoe *d = &ch->dm;
    if (!ch->dmoe || d->off || rows > VKC_DMOE_ROWS || !vkt_ready() || vkc_device_now() != 0) return 0;
    if (!d->tab) {
        const size_t K = (size_t)c->n_activated, lat = (size_t)c->moe_latent, R = VKC_DMOE_ROWS;
        d->partial = 1;
        d->lo = c->first_dense;
        d->L = ch->n - c->first_dense;
        d->E = c->n_routed;
        d->K = c->n_activated;
        d->D = c->moe_latent;
        d->I = c->moe_inter;
        ch->sids = malloc((size_t)c->n_layers * R * K * sizeof(int));
        ch->swt = malloc(R * K * sizeof(float));
        ch->contrib = malloc(R * K * lat * sizeof(float));
        ch->ysum = malloc(R * lat * sizeof(float));
        ch->look = malloc((size_t)c->n_layers * sizeof *ch->look);
        ch->lk = e55c_look_k(c->n_activated);
        for (int i = 0; ch->look && i < c->n_layers; i++)
            for (int k = 0; k < VKC_ROUTE_KMAX; k++) ch->look[i][k] = -1;
        if (!ch->sids || !ch->swt || !ch->contrib || !ch->ysum || !ch->look ||
            !(d->tab = vkc_buf((size_t)d->L * d->E * COLI_VK_XB_ENTRY * sizeof(uint32_t), VKC_DEV))) {
            d->off = 1;
            return 0;
        }
    }
    vkt_settle();
    return vkc_dmoe_read(d);
}

/* Layer i's FFN branch for nr rows, from the FFN site's norm to its mHC post; step g's events around the host's
 * experts. A barrier before each event: an event's own barrier orders the device's work against the host only, and
 * the chain's tracking starts over after it, so chain_moe's reads of the route and the sum's read of its rows would
 * otherwise not wait for their writers. */
static int e55c_moe_record(E55Chain *ch, const Cfg *c, int i, int nr, uint64_t g) {
    E55cLayer *d = &ch->L[i];
    const int E = c->n_routed, K = c->n_activated, lat = c->moe_latent, li = i - ch->dm.lo;
    const int look = ch->lk > 0 && nr == 1 && i + 1 < ch->n && i + 1 >= c->first_dense;
    VkcRoute rt = {nr, E, K, 3, 0, 2 * E, (int)d->o_eb, 1, 0, K, 0, K, 1, 1, 1, 1.f, 1.f, 0.f, 0};
    VkcMoe mp = {0};
    mp.S = nr;
    mp.K = K;
    mp.D = lat;
    mp.I = c->moe_inter;
    mp.act = 1;
    mp.a = c->situ_beta;
    mp.b = c->situ_lbeta;
    mp.t_off = li * E;
    mp.x_row = mp.y_row = lat;
    mp.i_row = mp.w_row = K;
    mp.gfmt = vkc_dmoe_fmt(&ch->dm, li, 12);
    mp.dfmt = vkc_dmoe_fmt(&ch->dm, li, 15);
    VkcEw add = {VKC_EW_ADD, nr * lat, lat, 1, 0, 0, 0, 0, 0, 0, 0, 1.f};
    return vkc_matmul(d->router, ch->nrm, 0, ch->rl, 0, nr) && vkc_route(ch->rl, ch->prm, ch->rid, ch->rw, &rt) &&
           vkc_matmul(d->fc1, ch->nrm, 0, ch->zl, 0, nr) && vkc_copy(ch->zd, 0, ch->zl, 0, (size_t)nr * lat) &&
           (!look || vkc_matmul(ch->L[i + 1].router, ch->nrm, 0, ch->rlk, 0, 1)) && vkc_barrier() &&
           vkc_ev_signal(g) &&
           e55c_glu(ch, c, d->sh_w1, d->sh_w3, d->sh_w2, c->moe_inter, nr, ch->ds) &&
           vkc_moe(ch->zl, ch->rid, ch->rw, ch->dm.tab, ch->hid, ch->ym, &mp) && vkc_barrier() && vkc_ev_wait(g) &&
           vkc_ew(ch->ym, ch->ym, ch->zs, NULL, NULL, &add) &&
           (c->latent_norm ? e55c_norm(ch, ch->ym, 0, lat, d->o_lat, ch->ys, 0, lat, nr, lat, c->norm_eps)
                           : vkc_copy(ch->ys, 0, ch->ym, 0, (size_t)nr * lat)) &&
           vkc_matmul(d->fc2, ch->ys, 0, ch->fo, 0, nr) && e55c_post(ch, c, ch->hpf, nr, 1);
}

/* The host's part of step g at `layer`: once the device's event is set, the experts its table lacks, their weighted
 * sum in rank order up for the device, the host's event. run 0: only the event (the frame that would set the
 * device's never went, or is dropped); the event is set whatever happened, since a frame may wait for it. 0: not
 * run, the device's event never came (20 s), or the host's could not be set. */
static int e55c_moe_host(E55Chain *ch, Model *m, int layer, int nr, uint64_t g, int run) {
    const Cfg *c = &m->c;
    const int E = c->n_routed, K = c->n_activated, lat = c->moe_latent, draws = nr * K;
    const double t0 = now_s(), e0 = m->t_expert, k0 = m->es.t_disk;
    int r = 0;
    while (run && !(r = vkc_ev_host_done(g)) && now_s() - t0 <= 20.0) {
    }
    const int got = r > 0;
    const double t1 = now_s();
    ch->mpoll_ms += (t1 - t0) * 1e3;
    if (got) {
        int *ids = ch->sids + (size_t)layer * VKC_DMOE_ROWS * K;
        const uint32_t *tab = ch->dm.tabh + (size_t)(layer - ch->dm.lo) * E * COLI_VK_XB_ENTRY;
        uint8_t want[VKC_DMOE_ROWS * VKC_ROUTE_KMAX];
        int host = 0, dev = 0;
        memcpy(ids, vkc_ptr(ch->rid), (size_t)draws * sizeof(int));
        memcpy(ch->swt, vkc_ptr(ch->rw), (size_t)draws * sizeof(float));
        for (int d = 0; d < draws; d++) {
            const int e = ids[d];
            want[d] = e >= 0 && e < E && !tab[(size_t)e * COLI_VK_XB_ENTRY + 18];
            host += want[d];
            if (e >= 0 && e < E && !want[d]) {
                dev++;
                mes_mark(&m->es, layer, e);
            }
        }
        for (int r = 0; r < nr; r++) rt_count(layer, ids + (size_t)r * K, K);
        if (nr == 1 && ch->lk > 0) e55c_look(ch, m, layer, ids);
        if (nr == 1) {
            m->dec_routes += (uint64_t)K;
            m->dec_dev += (uint64_t)dev;
        }
        ch->mdev += (unsigned long long)dev;
        ch->mhost += (unsigned long long)host;
        /* the sum in cached RAM, then one copy into the device's write-combined upload memory */
        float *ys = ch->ysum;
        memset(ys, 0, (size_t)nr * lat * sizeof(float));
        if (host) {
            experts_cpu(m, layer, vkc_ptr(ch->zd), nr, ids, ch->swt, want, ch->contrib);
            for (int d = 0; d < draws; d++)
                if (want[d]) {
                    float *y = ys + (size_t)(d / K) * lat;
                    const float *s = ch->contrib + (size_t)d * lat;
                    for (int j = 0; j < lat; j++) y[j] += s[j];
                }
        }
        memcpy(vkc_ptr(ch->zs), ys, (size_t)nr * lat * sizeof(float));
        /* the upload memory may be the card's own behind the BAR, the event in system RAM: after the write-combined
         * copy is out (the fences), a read back of its last word lands only after the posted writes before it, which
         * the event's write does not wait for (a Radeon RX 6900 XT summed the layer before's rows when the host set
         * its event right after the copy) */
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_sfence();
#endif
        (void)((volatile const float *)vkc_ptr(ch->zs))[(size_t)nr * lat - 1];
        const double spent = now_s() - t1;
        m->t_dense += spent - (m->t_expert - e0) - (m->es.t_disk - k0);
        if (nr == 1) ch->host_ms += spent * 1e3;
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST); /* the sum before the event (the mapping may be write-combined) */
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_sfence();
#endif
    return vkc_ev_host_set(g) && got;
}

/* After an in-frame step's last frame: the tier's books of the routes (heat, served), then the promotions held. */
static void e55c_moe_books(E55Chain *ch, Model *m, int nr, int ok) {
    const int K = m->c.n_activated;
    for (int i = ch->dm.lo; ok && i < ch->n; i++) vkt_dev_count(i, nr, K, ch->sids + (size_t)i * VKC_DMOE_ROWS * K);
    m->note_hold = 0;
    e55_notes_flush(m);
}

/* ---- the forward ------------------------------------------------------------------------------------------------ */
/* Room for the mirrors of a forward reaching E positions: a DSA layer's rows and keys, an HCA layer's latents,
 * doubled from what they hold (their contents up again from the host's: cvalid 0). Room the expert tier holds is
 * given back first when the free memory is short. 0: refused. */
static int e55c_grow(E55Chain *ch, Model *m, int E) {
    const Cfg *c = &m->c;
    int ok = 1;
    for (int i = 0; ok && i < ch->n; i++) {
        E55cLayer *d = &ch->L[i];
        const int dsa = m->L[i].dsa, want = dsa ? E : E / c->compress_ratio[i] + 1;
        if (d->ccap >= want) continue;
        int cap = d->ccap > 0 ? d->ccap : 64;
        while (cap < want) cap *= 2;
        if (dsa && cap > c->max_positions) cap = c->max_positions;
        const size_t a = dsa ? (size_t)c->mla_kv_lora + c->mla_rope : (size_t)c->head_dim;
        const size_t bytes = (size_t)cap * (a + (dsa ? (size_t)c->index_head_dim : 0)) * 4;
        double used = 0, bud = 0;
        if (coli_vk_mem_budget(&used, &bud) && (bud - used) * 1e9 < (double)bytes + 512e6) {
            vkt_decode_shrink();
            vkt_give_back(bytes);
        }
        if (dsa) {
            vkc_free(d->mla);
            vkc_free(d->ikey);
            d->mla = vkc_buf((size_t)cap * a * 4, VKC_DEV);
            d->ikey = vkc_buf((size_t)cap * c->index_head_dim * 4, VKC_DEV);
            ok = d->mla && d->ikey;
        } else {
            vkc_free(d->ckv);
            ok = (d->ckv = vkc_buf((size_t)cap * a * 4, VKC_DEV)) != NULL;
        }
        d->ccap = ok ? cap : 0;
        d->cvalid = 0;
    }
    return ok;
}

/* The device's copies made the host's for what a forward from `start` reads below it. */
static int e55c_sync(E55Chain *ch, Model *m, int start) {
    const Cfg *c = &m->c;
    const int W = ch->W, hd = c->head_dim;
    int ok = 1, first = -1;
    if (ch->valid > start) ch->valid = 0; /* a forward past `start` the host did not keep (a stop): from scratch */
    for (int i = 0; i < ch->n && first < 0; i++)
        if (!m->L[i].dsa) first = i;
    for (int q = ch->valid > start - W + 1 ? ch->valid : start - W + 1; q < start && ok && first >= 0; q++) {
        if (q < 0 || m->L[first].window_pos[q % W] != q) continue;
        for (int i = 0; i < ch->n && ok; i++)
            if (!m->L[i].dsa)
                ok = vkc_write(ch->L[i].win, (size_t)(q % ch->Wd) * hd, m->L[i].window + (size_t)(q % W) * hd,
                               (size_t)hd * 4);
    }
    for (int i = 0; i < ch->n && ok; i++) {
        const Layer *l = &m->L[i];
        E55cLayer *d = &ch->L[i];
        if (!l->dsa) {
            const int r = c->compress_ratio[i], g1 = start / r;
            if (ch->valid < start)
                ok = vkc_write(d->ring, 0, l->cstate_kv, (size_t)r * hd * 4) &&
                     vkc_write(d->ring, (size_t)r * hd, l->cstate_score, (size_t)r * hd * 4);
            if (ok && d->cvalid < g1)
                ok = vkc_write(d->ckv, (size_t)d->cvalid * hd, l->ckv + (size_t)d->cvalid * hd,
                               (size_t)(g1 - d->cvalid) * hd * 4);
            if (ok) d->cvalid = g1;
        } else if (d->cvalid < start) {
            const size_t row = (size_t)c->mla_kv_lora + c->mla_rope, ihd = c->index_head_dim, t0 = (size_t)d->cvalid;
            ok = vkc_write(d->mla, t0 * row, l->mla_cache + t0 * row, (size_t)(start - d->cvalid) * row * 4) &&
                 vkc_write(d->ikey, t0 * ihd, l->idx_key + t0 * ihd, (size_t)(start - d->cvalid) * ihd * 4);
            if (ok) d->cvalid = start;
        }
    }
    if (ok) ch->valid = start;
    return ok;
}

/* A chunk's tables: the HCA and MLA RoPE rows of its positions, the HCA rows of the groups it closes, the HCA list
 * (the window's ring rows oldest first, -1 where the host's ring does not hold the position, then every group
 * closed by the row's position) and the DSA list's window half (its positions; the top-k half -1 until the
 * indexer writes it). */
static int e55c_tables(E55Chain *ch, Model *m, E55cFwd *f) {
    const Cfg *c = &m->c;
    const int nr = f->nr, pb = f->pb, rd = c->rope_dim, mrd = c->mla_rope, W = ch->W, K = ch->K, r = ch->ratio;
    const int g0 = r > 0 ? pb / r : 0, ng = r > 0 ? (pb + nr) / r - g0 : 0, E = f->start + f->n;
    f->cs_mla = nr * rd;
    f->cs_grp = nr * (rd + mrd);
    f->LRh = W + (r > 0 ? E / r : 0);
    const size_t ncs = (size_t)nr * (rd + mrd) + (size_t)(ng > 0 ? ng : 0) * rd;
    float *cs = malloc(ncs * sizeof(float));
    int32_t *hl = malloc((size_t)nr * f->LRh * sizeof(int32_t)), *dl = malloc((size_t)nr * (K + W) * sizeof(int32_t));
    int ok = cs && hl && dl && vkc_reserve(&ch->hlist, (size_t)nr * f->LRh * 4, VKC_DEV);
    for (int s = 0; ok && s < nr; s++) {
        const int p = pb + s;
        memcpy(cs + (size_t)s * rd, m->rope_hca + (size_t)p * rd, (size_t)rd * 4);
        memcpy(cs + f->cs_mla + (size_t)s * mrd, m->rope_mla + (size_t)p * mrd, (size_t)mrd * 4);
        const Layer *l0 = NULL;
        for (int i = 0; i < ch->n && !l0; i++)
            if (!m->L[i].dsa) l0 = &m->L[i];
        int32_t *hrow = hl + (size_t)s * f->LRh, *drow = dl + (size_t)s * (K + W);
        for (int k = 0; k < W; k++) {
            const int q = p - W + 1 + k;
            hrow[k] = q >= 0 && (q >= f->start || (l0 && l0->window_pos[q % W] == q)) ? q % ch->Wd : -1;
            drow[K + k] = q >= 0 ? q : -1;
        }
        for (int g = 0; g < f->LRh - W; g++) hrow[W + g] = g < (p + 1) / r ? ch->Wd + g : -1;
        for (int k = 0; k < K; k++) drow[k] = -1;
    }
    for (int g = 0; ok && g < ng; g++)
        memcpy(cs + f->cs_grp + (size_t)g * rd, m->rope_hca + (size_t)(g0 + g) * r * rd, (size_t)rd * 4);
    ok = ok && vkc_write(ch->cs, 0, cs, ncs * 4) && vkc_write(ch->hlist, 0, hl, (size_t)nr * f->LRh * 4) &&
         vkc_write(ch->dlist, 0, dl, (size_t)nr * (K + W) * 4);
    free(cs);
    free(hl);
    free(dl);
    return ok;
}

/* What the host's state gets back once the last chunk is through, as regions of the pull buffer: per HCA layer
 * the window rows of the last W positions this forward wrote, the groups it closed, the compressor's slots of its
 * last positions (kv, then score); per DSA layer its rows and keys. *bytes: the pull's floats. */
typedef struct {
    size_t win, ckv, slot, mla, ikey;
} E55cPull;
static size_t e55c_pull_plan(E55Chain *ch, Model *m, int start, int E, E55cPull *pl) {
    const Cfg *c = &m->c;
    const int hd = c->head_dim, W = ch->W, q0 = E - W > start ? E - W : start;
    size_t n = 0;
    for (int i = 0; i < ch->n; i++) {
        if (!m->L[i].dsa) {
            const int r = c->compress_ratio[i], s0 = E - r > start ? E - r : start;
            pl[i].win = n;
            n += (size_t)(E - q0) * hd;
            pl[i].ckv = n;
            n += (size_t)(E / r - start / r) * hd;
            pl[i].slot = n;
            n += (size_t)(E - s0) * 2 * hd;
        } else {
            pl[i].mla = n;
            n += (size_t)(E - start) * (c->mla_kv_lora + c->mla_rope);
            pl[i].ikey = n;
            n += (size_t)(E - start) * c->index_head_dim;
        }
    }
    return n;
}
/* Layer i's part of the pull (a forward layer by layer records it in the layer's last frame). */
static int e55c_pull_layer(E55Chain *ch, Model *m, int i, int start, int E, const E55cPull *pl) {
    const Cfg *c = &m->c;
    const int hd = c->head_dim, W = ch->W, q0 = E - W > start ? E - W : start;
    const E55cLayer *d = &ch->L[i];
    int ok = 1;
    if (!m->L[i].dsa) {
        const int r = c->compress_ratio[i], s0 = E - r > start ? E - r : start, g0 = start / r, ng = E / r - g0;
        const int nq = E - q0, ns = E - s0;
        VkcRegion *rg = malloc((size_t)(nq > 2 * ns ? nq : 2 * ns) * sizeof *rg);
        if (!rg) return 0;
        for (int q = q0; q < E; q++)
            rg[q - q0] = (VkcRegion){pl[i].win + (size_t)(q - q0) * hd, (size_t)(q % ch->Wd) * hd, (size_t)hd};
        ok = vkc_copy_regions(ch->pull, d->win, rg, nq);
        if (ok && ng > 0) ok = vkc_copy(ch->pull, pl[i].ckv, d->ckv, (size_t)g0 * hd, (size_t)ng * hd);
        for (int q = s0; q < E; q++) {
            const size_t slot = (size_t)(q % r) * hd;
            rg[2 * (q - s0)] = (VkcRegion){pl[i].slot + (size_t)(q - s0) * 2 * hd, slot, (size_t)hd};
            rg[2 * (q - s0) + 1] =
                (VkcRegion){pl[i].slot + (size_t)(q - s0) * 2 * hd + hd, (size_t)r * hd + slot, (size_t)hd};
        }
        ok = ok && vkc_copy_regions(ch->pull, d->ring, rg, 2 * ns);
        free(rg);
    } else {
        const size_t row = (size_t)c->mla_kv_lora + c->mla_rope, ihd = c->index_head_dim;
        ok = vkc_copy(ch->pull, pl[i].mla, d->mla, (size_t)start * row, (size_t)(E - start) * row) &&
             vkc_copy(ch->pull, pl[i].ikey, d->ikey, (size_t)start * ihd, (size_t)(E - start) * ihd);
    }
    return ok;
}
static int e55c_pull(E55Chain *ch, Model *m, int start, int E, const E55cPull *pl) {
    int ok = 1;
    for (int i = 0; ok && i < ch->n; i++) ok = e55c_pull_layer(ch, m, i, start, E, pl);
    return ok;
}
static void e55c_pull_apply(E55Chain *ch, Model *m, int start, int E, const E55cPull *pl) {
    const Cfg *c = &m->c;
    const int hd = c->head_dim, W = ch->W, q0 = E - W > start ? E - W : start;
    const float *src = vkc_ptr(ch->pull);
    for (int i = 0; i < ch->n; i++) {
        Layer *l = &m->L[i];
        if (!l->dsa) {
            const int r = c->compress_ratio[i], s0 = E - r > start ? E - r : start, g0 = start / r, ng = E / r - g0;
            for (int q = q0; q < E; q++) {
                memcpy(l->window + (size_t)(q % W) * hd, src + pl[i].win + (size_t)(q - q0) * hd, (size_t)hd * 4);
                l->window_pos[q % W] = q;
            }
            if (ng > 0) memcpy(l->ckv + (size_t)g0 * hd, src + pl[i].ckv, (size_t)ng * hd * 4);
            for (int q = s0; q < E; q++) {
                memcpy(l->cstate_kv + (size_t)(q % r) * hd, src + pl[i].slot + (size_t)(q - s0) * 2 * hd,
                       (size_t)hd * 4);
                memcpy(l->cstate_score + (size_t)(q % r) * hd, src + pl[i].slot + (size_t)(q - s0) * 2 * hd + hd,
                       (size_t)hd * 4);
            }
            ch->L[i].cvalid = E / r;
        } else {
            const size_t row = (size_t)c->mla_kv_lora + c->mla_rope, ihd = c->index_head_dim;
            memcpy(l->mla_cache + (size_t)start * row, src + pl[i].mla, (size_t)(E - start) * row * 4);
            memcpy(l->idx_key + (size_t)start * ihd, src + pl[i].ikey, (size_t)(E - start) * ihd * 4);
            ch->L[i].cvalid = E;
        }
    }
    ch->valid = E;
}

static void e55c_off(E55Chain *ch, const char *why) {
    ch->failed = 1;
    g_e55c_on = 0;
    fprintf(stderr,
            "[VK] ernie55 chain: %s; the CPU runs this forward again and from here on (the host's state is "
            "current: there is nothing to rebuild)\n",
            why);
}

/* ---- a prompt layer by layer ------------------------------------------------------------------------------------
 * A prompt of more chunks than one ran every layer for each chunk, so each chunk fetched a layer's routed experts
 * again (the RAM cache, the drives, the tier's streaming slots): a chunk of 256 rows routes 2560 rows over 512
 * experts, five an expert, below the tier's streaming threshold, so the CPU read and multiplied nearly every expert
 * of every layer once a chunk. E55_CHAIN_LAYERWISE (1 unless 0) runs such a prompt layer by layer instead, as
 * deepseek_v41_chain.h's v41c_lw does: layer i over every chunk in order, then the routed experts once for all the
 * forward's rows (moe_latent: one big step, each cold expert streamed to the device once a layer), then layer i + 1.
 * A chunk's frame of layer i first finishes layer i - 1's FFN branch (fc2 of the routed sum plus the shared
 * expert's rows, mHC post), then runs layer i up to its FFN site, the shared expert, the routers and fc1. Between
 * frames a forward's buffers keep, a row: the streams after the attention's post, the FFN site's split, the shared
 * expert's rows (lx, lhp, lds: only the frames touch them, in the host's memory or with E55_LW_DEV the device's),
 * the routers' logits and the latent (lrg, lz: down for the host) and the routed sum (lzs, up), so nothing of a
 * chunk passes through the host's hands and the frames of a layer go to the device back to back: the host routes
 * chunk k while chunk k + 1 runs, and waits only before the layer's routed experts (a 1.7k-token prompt's frames
 * held the device idle 5 of 14 s while the host copied each chunk's 64 KiB a row out and in). Causality holds: a
 * chunk's attention reads its own layer's window ring, compressor groups and DSA rows of the chunks before it,
 * which ran first. The device's ops are the chunk-by-chunk ones on the same rows; what changes is the tier's choice
 * per expert (streamed to the device, or the CPU's) with more rows at once, and with it the last bits. */
static int e55c_lw_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("E55_CHAIN_LAYERWISE");
        on = !(e && *e == '0');
    }
    return on;
}

/* E55_LW_DEV (auto unless 0 or 1): a forward's streams, FFN splits and shared-expert rows between its layers in the
 * device's memory (1; auto: where the driver's budget has their room beside 512 MiB) instead of the host's (0:
 * cached, read and written over the bus by the frames' copies: a 7.3k-token prompt's device time 31.7 s, not 28.6);
 * refused room falls back to the host's. Every forward gives its buffers back, so a decode after a prompt has the
 * room for its tier. */
static int e55c_lw_dev(size_t bytes) {
    static int mode = -2;
    if (mode == -2) {
        const char *e = getenv("E55_LW_DEV");
        mode = e && *e == '0' ? 0 : e && *e == '1' ? 1 : -1;
    }
    double used = 0, bud = 0;
    return mode == 1 || (mode < 0 && coli_vk_mem_budget(&used, &bud) && (bud - used) * 1e9 >= (double)bytes + 512e6);
}

/* floats from src to dst, a big copy over the threads (a forward's streams are 64 KiB a row) */
static void e55c_rows_copy(float *dst, const float *src, size_t floats) {
    const size_t piece = (size_t)1 << 18;
    const long np = (long)((floats + piece - 1) / piece);
    #pragma omp parallel for schedule(static) if (np > 4)
    for (long p = 0; p < np; p++) {
        const size_t a = (size_t)p * piece, b = a + piece < floats ? a + piece : floats;
        memcpy(dst + a, src + a, (b - a) * sizeof(float));
    }
}

/* E55_STREAM_AHEAD's read-ahead, layer by layer: a chunk's routes (pick) counted into cnt, the layer's so far; with
 * chunks of the layer still to come, the experts those routes take past the tier's streaming threshold and the
 * device does not hold, the most routed first, are the layer's plan (mes_plan): the reader pool reads them while
 * the other chunks' frames run, and each is streamed whatever the later rows route, so no read is for nothing. */
static void e55c_ahead(Model *m, int layer, const int *pick, int nr, int *cnt, int more) {
    const int NR = m->c.n_routed, R = vkt_stream_rows();
    for (size_t d = 0; d < (size_t)nr * m->c.n_activated; d++)
        if (pick[d] >= 0 && pick[d] < NR) cnt[pick[d]]++;
    int *ids = more && R > 0 ? malloc((size_t)NR * sizeof(int)) : NULL, n = 0;
    if (!ids) return;
    for (int e = 0; e < NR; e++) {
        if (cnt[e] < R || vkt_resident(layer, e)) continue;
        int at = n++;
        while (at > 0 && cnt[ids[at - 1]] < cnt[e]) {
            ids[at] = ids[at - 1];
            at--;
        }
        ids[at] = e;
    }
    mes_plan(&m->es, layer, ids, n);
    free(ids);
}

/* Chunk k of layer i routed once its frames are through (the device runs the chunks after it meanwhile). */
static int e55c_lw_route(Model *m, E55Chain *ch, int i, int k, int nch, int rows, int n, const unsigned long long *ser,
                         int *chosen, float *weights, int *cnt) {
    const Cfg *c = &m->c;
    const int NR = c->n_routed, K = c->n_activated, c0 = k * rows, nr = n - c0 < rows ? n - c0 : rows;
    if (!vkc_wait_serial(ser[k])) return 0;
    const float *lg = (const float *)vkc_ptr(ch->lrg) + (size_t)c0 * 2 * NR;
    moe_route_rows(c, &m->L[i], lg, lg + NR, 2 * NR, nr, chosen + (size_t)c0 * K, weights + (size_t)c0 * K);
    if (cnt) e55c_ahead(m, i, chosen + (size_t)c0 * K, nr, cnt, k < nch - 1);
    return 1;
}

/* The forward's layers layer by layer in chunks of `rows`: xm gets every row's streams after the last layer. 1 done,
 * 0 a served prompt's STOP or CANCEL, -1 a frame failed, 2 not taken (no memory: nothing ran). */
static int e55c_lw(Model *m, E55Chain *ch, const float *h, int n, int start, int rows, E55cFwd *f,
                   const E55cPull *pl, float *xm) {
    const Cfg *c = &m->c;
    const int L = ch->n, D = c->dim, H = c->hc_mult, HD = H * D, hr = 2 * H + H * H, NR = c->n_routed;
    const int lat = c->moe_latent, K = c->n_activated, E = start + n, nch = (n + rows - 1) / rows;
    float *zsum = malloc((size_t)n * lat * sizeof(float)), *weights = malloc((size_t)n * K * sizeof(float));
    int *chosen = malloc((size_t)n * K * sizeof(int));
    int *cnt = g_e55_sa_on && vkt_ready() ? calloc((size_t)NR, sizeof(int)) : NULL;
    unsigned long long *ser = malloc((size_t)nch * sizeof *ser);
    int kind = e55c_lw_dev((size_t)n * (HD + hr + D) * 4) ? VKC_DEV : VKC_DOWN;
    if (kind == VKC_DEV && !(vkc_reserve(&ch->lx, (size_t)n * HD * 4, VKC_DEV) &&
                             vkc_reserve(&ch->lhp, (size_t)n * hr * 4, VKC_DEV) &&
                             vkc_reserve(&ch->lds, (size_t)n * D * 4, VKC_DEV)))
        kind = VKC_DOWN;
    int ret = zsum && weights && chosen && ser && (cnt || !g_e55_sa_on || !vkt_ready()) &&
                      vkc_reserve(&ch->lx, (size_t)n * HD * 4, kind) &&
                      vkc_reserve(&ch->lhp, (size_t)n * hr * 4, kind) &&
                      vkc_reserve(&ch->lds, (size_t)n * D * 4, kind) &&
                      vkc_reserve(&ch->lrg, (size_t)n * 2 * NR * 4, VKC_DOWN) &&
                      vkc_reserve(&ch->lz, (size_t)n * lat * 4, VKC_DOWN) &&
                      vkc_reserve(&ch->lzs, (size_t)n * lat * 4, VKC_UP)
                  ? 1
                  : 2;
    VkcStats s0, s1;
    VktStepTimes q0, q1;
    vkc_stats(&s0);
    vkt_step_times(&q0);
    const double t0 = now_s(), e0 = m->t_expert, k0 = m->es.t_disk;
    double frames = 0, routed = 0;
    for (int i = 0; i <= L && ret == 1; i++) {
        /* the layer before left its FFN branch to this layer's frames; i == L: only that, for the last layer */
        const int pend = i > 0 && i - 1 >= c->first_dense, moe = i < L && i >= c->first_dense;
        if (i == L && !pend) break;
        E55cLayer *d = i < L ? &ch->L[i] : NULL;
        const Layer *l = i < L ? &m->L[i] : NULL;
        if (cnt) memset(cnt, 0, (size_t)NR * sizeof(int));
        /* the layer before's routed sums up: every frame that read the earlier ones is through (its experts
         * waited for them) */
        if (pend) e55c_rows_copy(vkc_ptr(ch->lzs), zsum, (size_t)n * lat);
        const double tf = now_s();
        int routed_k = 0; /* the chunks of this layer routed so far */
        for (int k = 0; k < nch && ret == 1; k++) {
            if (coli_prompt_break()) {
                ret = 0;
                break;
            }
            const int c0 = k * rows, nr = n - c0 < rows ? n - c0 : rows, last = k == nch - 1;
            const size_t xo = (size_t)c0 * HD;
            f->pb = start + c0;
            f->nr = nr;
            int ok = vkc_begin() && (i == 0 ? vkc_write(ch->xs, 0, h + xo, (size_t)nr * HD * 4)
                                            : vkc_copy(ch->xs, 0, ch->lx, xo, (size_t)nr * HD));
            if (ok && pend)
                ok = vkc_copy(ch->hpf, 0, ch->lhp, (size_t)c0 * hr, (size_t)nr * hr) &&
                     vkc_copy(ch->ds, 0, ch->lds, (size_t)c0 * D, (size_t)nr * D) &&
                     vkc_matmul(ch->L[i - 1].fc2, ch->lzs, (size_t)c0 * lat, ch->fo, 0, nr) &&
                     e55c_post(ch, c, ch->hpf, nr, 1);
            if (ok && i < L) {
                ok = e55c_tables(ch, m, f) && (i > 0 || k > 0 || e55c_sync(ch, m, start)) &&
                     e55c_pre(ch, c, d->fna, d->o_hca, ch->hpa, d->o_an, nr) &&
                     (l->dsa ? e55c_dsa(ch, m, i, f) : e55c_hca(ch, m, i, f)) && e55c_post(ch, c, ch->hpa, nr, 0) &&
                     e55c_pre(ch, c, d->fnf, d->o_hcf, ch->hpf, d->o_fn, nr);
                if (ok && !moe)
                    ok = e55c_glu(ch, c, d->mlp_gate, d->mlp_up, d->mlp_down, c->inter, nr, ch->br) &&
                         e55c_post(ch, c, ch->hpf, nr, 0);
                else if (ok)
                    ok = e55c_glu(ch, c, d->sh_w1, d->sh_w3, d->sh_w2, c->moe_inter, nr, ch->ds) &&
                         vkc_matmul(d->router, ch->nrm, 0, ch->lrg, (size_t)c0 * 2 * NR, nr) &&
                         vkc_matmul(d->fc1, ch->nrm, 0, ch->lz, (size_t)c0 * lat, nr) &&
                         vkc_copy(ch->lhp, (size_t)c0 * hr, ch->hpf, 0, (size_t)nr * hr) &&
                         vkc_copy(ch->lds, (size_t)c0 * D, ch->ds, 0, (size_t)nr * D);
                if (ok && last) ok = e55c_pull_layer(ch, m, i, start, E, pl);
            }
            ok = ok && vkc_copy(ch->lx, xo, ch->xs, 0, (size_t)nr * HD) && vkc_submit(0);
            if (ok) ser[k] = vkc_serial();
            while (ok && moe && routed_k < k)
                ok = e55c_lw_route(m, ch, i, routed_k++, nch, rows, n, ser, chosen, weights, cnt);
            if (ok && moe && last && cnt) { /* the tier's slots filled while the layer's last frame runs */
                const MesPlan *pa = &m->es.plan;
                if (pa->layer == i && pa->n > 0) vkt_stream_prefetch_ids(i, pa->want, pa->n);
                else vkt_stream_prefetch(i, n);
            }
            if (!ok) ret = -1;
        }
        while (ret == 1 && moe && routed_k < nch)
            if (!e55c_lw_route(m, ch, i, routed_k++, nch, rows, n, ser, chosen, weights, cnt)) ret = -1;
        frames += now_s() - tf;
        if (ret == 1 && moe) { /* the routed experts, once for the layer's rows */
            const double tm = now_s();
            moe_latent(m, i, vkc_ptr(ch->lz), n, chosen, weights, NULL, NULL, zsum);
            routed += now_s() - tm;
        }
    }
    if (m->es.plan.layer >= 0) mes_plan_end(&m->es); /* a forward stopped between two chunks leaves a plan */
    if (ret == 0) vkc_finish(); /* a stop: nothing still writes what the state's restart reuses */
    if (ret == 1) {
        const double tf = now_s();
        if (kind == VKC_DEV) ret = vkc_read(ch->lx, 0, xm, (size_t)n * HD * 4) ? 1 : -1;
        else if (vkc_finish()) e55c_rows_copy(xm, vkc_ptr(ch->lx), (size_t)n * HD);
        else ret = -1;
        frames += now_s() - tf;
    }
    if (ret == 1) {
        vkc_stats(&s1);
        vkt_step_times(&q1);
        ch->lw_fwd++;
        ch->lw_rows += (unsigned long long)n;
        const double ex = m->t_expert - e0, dk = m->es.t_disk - k0;
        fprintf(stderr,
                "[VK] ernie55 chain: a prompt forward of %d rows layer by layer in %d chunks of %d: %.2f s | frames "
                "%.2f s (%.2f s of them on the device) | routed experts %.2f s: the tier's loads %.2f s, "
                "conversions %.2f, commits %.2f, sub-batches recorded %.2f, waits %.2f, device %.2f; the CPU's "
                "experts %.2f s, disk %.2f s\n",
                n, nch, rows, now_s() - t0, frames, (s1.frame_ms - s0.frame_ms) / 1e3, routed,
                (q1.load_ms - q0.load_ms) / 1e3, (q1.conv_ms - q0.conv_ms) / 1e3, (q1.commit_ms - q0.commit_ms) / 1e3,
                (q1.submit_ms - q0.submit_ms) / 1e3, (q1.wait_ms - q0.wait_ms) / 1e3,
                (q1.dev_ms - q0.dev_ms) / 1e3, ex, dk);
    }
    free(zsum);
    free(weights);
    free(chosen);
    free(cnt);
    free(ser);
    VkcBuf **bufs[6] = {&ch->lx, &ch->lhp, &ch->lds, &ch->lrg, &ch->lz, &ch->lzs};
    for (int b = 0; b < 6; b++) {
        vkc_free(*bufs[b]);
        *bufs[b] = NULL;
    }
    return ret;
}

/* The chain's layers (0..n-1) for n rows of streams h at positions start..: the streams after its last layer back
 * into h (every row when `all` or when CPU layers follow, else the last). Returns the layers that ran; 0 = not
 * taken (h untouched: the CPU runs every layer), -1 = a served prompt's STOP or CANCEL between two layers (the
 * caller starts the state over). */
static int e55c_forward(Model *m, float *h, int n, int start, int all) {
    E55Chain *ch = g_e55c;
    if (!g_e55c_on || !ch || !ch->ok || ch->failed) return 0;
    if (g_e55c_on == COLI_VK_CHAIN_PREFILL && n <= 2) return 0;
    if (vkc_lost()) {
        e55c_off(ch, "the device was lost");
        return 0;
    }
    const Cfg *c = &m->c;
    const int L = ch->n, D = c->dim, H = c->hc_mult, HD = H * D, E = start + n;
    if (ch->ratio > 0 && ch->W + E / ch->ratio > E55C_LIST_MAX) {
        ch->declined++;
        return 0;
    }
    if (L < c->n_layers) all = 1;
    const int prompt = n > 1;
    if (prompt) vkt_decode_shrink(); /* COLI_VK_TIER_DECODE_GB: decode's room back before a prompt */
    if (!e55c_grow(ch, m, E)) {
        e55c_off(ch, "device memory for the KV mirrors refused");
        return 0;
    }
    /* chunk rows: the scratch's, and as many as the indexer's scores of the whole context take; the scores' scratch
     * grows to the chunk first (a 32k context's scores of 256 rows are 32 MiB, and chunks of 64 rows ran the
     * prompt's GEMMs at a quarter of their rows) */
    int rows = n < ch->rows ? n : ch->rows;
    if (E - ch->W > 0 && (long long)rows * (E - ch->W) > ch->iscw) {
        const long long want = (long long)rows * (E - ch->W);
        if (want <= INT_MAX && vkc_reserve(&ch->isc, (size_t)want * 4, VKC_DEV)) ch->iscw = (int)want;
        else {
            const int fit = (int)(ch->iscw / (E - ch->W));
            if (fit >= 1) rows = fit;
            else {
                const size_t one = (size_t)(E - ch->W) * 2;
                if (vkc_reserve(&ch->isc, one * 4, VKC_DEV)) {
                    ch->iscw = (int)one;
                    rows = 1;
                } else {
                    e55c_off(ch, "device memory for the indexer's scores refused");
                    return 0;
                }
            }
        }
    }
    if (ch->Wd < ch->W + rows) {
        e55c_off(ch, "a chunk larger than the window rings");
        return 0;
    }
    E55cPull *pl = calloc((size_t)L, sizeof *pl);
    float *outs = malloc((size_t)(all ? n : 1) * HD * sizeof(float));
    int *chosen = malloc((size_t)rows * c->n_activated * sizeof(int));
    float *weights = malloc((size_t)rows * c->n_activated * sizeof(float));
    /* the routed sum is built in cached RAM: ch->zs is the device's write-combined upload memory, where every read
     * of the sum's read-modify-write crossed the bus (3.4 ms a layer of a decode step on a Radeon RX 6900 XT) */
    float *zsum = malloc((size_t)rows * c->moe_latent * sizeof(float));
    const size_t pn = pl ? e55c_pull_plan(ch, m, start, E, pl) : 0;
    const int lw = prompt && n > rows && e55c_lw_on();
    int ok = pl && outs && chosen && weights && zsum && vkc_reserve(&ch->pull, (pn ? pn : 1) * 4, VKC_DOWN);
    if (!ok) {
        free(pl);
        free(outs);
        free(chosen);
        free(weights);
        free(zsum);
        ch->declined++;
        return 0;
    }
    const long long slice_was = prompt ? vkc_slice(e55c_slice()) : vkc_slice_step(e55c_slice());
    VkcStats st0;
    vkc_stats(&st0);
    const double fwd0 = now_s();
    int stopped = 0;
    E55cFwd f = {start, n, 0, 0, 0, 0, 0};
    int lwr = 2; /* layer by layer: 1 done, 0 stopped, -1 a frame failed, 2 not taken */
    if (lw) {
        float *xm = all ? outs : malloc((size_t)n * HD * sizeof(float));
        if (xm) lwr = e55c_lw(m, ch, h, n, start, rows, &f, pl, xm);
        if (lwr == 1 && !all) memcpy(outs, xm + (size_t)(n - 1) * HD, (size_t)HD * sizeof(float));
        if (!all) free(xm);
        if (lwr == 2)
            fprintf(stderr, "[VK] ernie55 chain: no host memory for %d rows layer by layer; chunk by chunk\n", n);
        stopped = lwr == 0;
        ok = lwr != -1;
    }
    for (int c0 = 0; lwr == 2 && ok && c0 < n && !stopped; c0 += rows) {
        if (coli_prompt_break()) {
            stopped = 1;
            break;
        }
        const int nr = n - c0 < rows ? n - c0 : rows, last = c0 + nr == n;
        f.pb = start + c0;
        f.nr = nr;
        const int inf = e55c_moe_ready(ch, m, nr); /* the routed experts in the frame */
        m->note_hold = inf;
        ok = vkc_begin() && vkc_write(ch->xs, 0, h + (size_t)c0 * HD, (size_t)nr * HD * 4) && e55c_tables(ch, m, &f) &&
             (c0 > 0 || e55c_sync(ch, m, start)) && (!inf || vkc_dmoe_upload(&ch->dm));
        int pending = 0, hp = -1; /* hp: the in-frame layer whose host part is still to run, at step hg */
        uint64_t hg = 0;
        for (int i = 0; ok && i < L; i++) {
            const Layer *l = &m->L[i];
            E55cLayer *d = &ch->L[i];
            if (i > 0 && prompt && coli_prompt_break()) {
                if (hp >= 0) e55c_moe_host(ch, m, hp, nr, hg, 0); /* the frames waiting for it are dropped */
                hp = -1;
                vkc_finish();
                stopped = 1;
                break;
            }
            double ta = now_s();
            if (pending) { /* the FFN branch of the MoE layer before */
                ok = vkc_matmul(ch->L[i - 1].fc2, ch->zs, 0, ch->fo, 0, nr) && e55c_post(ch, c, ch->hpf, nr, 1);
                pending = 0;
            }
            ok = ok && e55c_pre(ch, c, d->fna, d->o_hca, ch->hpa, d->o_an, nr) &&
                 (l->dsa ? e55c_dsa(ch, m, i, &f) : e55c_hca(ch, m, i, &f)) && e55c_post(ch, c, ch->hpa, nr, 0) &&
                 e55c_pre(ch, c, d->fnf, d->o_hcf, ch->hpf, d->o_fn, nr);
            if (ok && i < c->first_dense) { /* the dense FFN, in this frame */
                ok = e55c_glu(ch, c, d->mlp_gate, d->mlp_up, d->mlp_down, c->inter, nr, ch->br) &&
                     e55c_post(ch, c, ch->hpf, nr, 0);
                m->t_attn += now_s() - ta;
                continue;
            }
            if (inf) { /* this layer recorded, then the frame with layer hp's wait goes and its host part runs */
                const uint64_t g = ++g_vkc_hyb_seq;
                ok = ok && e55c_moe_record(ch, c, i, nr, g);
                m->t_attn += now_s() - ta;
                if (hp >= 0) {
                    const int sent = ok && vkc_submit(0);
                    ok = e55c_moe_host(ch, m, hp, nr, hg, sent) && sent && vkc_begin();
                }
                hp = i;
                hg = g;
                if (!ok) { /* nothing waits for layer i's event now */
                    e55c_moe_host(ch, m, hp, nr, hg, 0);
                    hp = -1;
                }
                ch->msteps++;
                continue;
            }
            /* A1 through: the routers' logits and the latent down */
            ok = ok && vkc_matmul(d->router, ch->nrm, 0, ch->l0d, 0, nr) &&
                 vkc_matmul(d->fc1, ch->nrm, 0, ch->zd, 0, nr) && vkc_submit(1);
            m->t_attn += now_s() - ta;
            /* A2: the shared expert while the host computes the routed experts */
            ok = ok && vkc_begin() && e55c_glu(ch, c, d->sh_w1, d->sh_w3, d->sh_w2, c->moe_inter, nr, ch->ds) &&
                 vkc_submit(0);
            if (!ok) break;
            const double t1 = now_s(), e0 = m->t_expert, k0 = m->es.t_disk, w0 = m->t_tier;
            const float *lg = vkc_ptr(ch->l0d);
            if (nr == 1) m->dec_routes += (uint64_t)c->n_activated;
            moe_route_rows(c, l, lg, lg + c->n_routed, 2 * c->n_routed, nr, chosen, weights);
            moe_latent(m, i, vkc_ptr(ch->zd), nr, chosen, weights, NULL, NULL, zsum);
            memcpy(vkc_ptr(ch->zs), zsum, (size_t)nr * c->moe_latent * sizeof(float));
            const double spent = now_s() - t1;
            m->t_dense += spent - (m->t_expert - e0) - (m->es.t_disk - k0) - (m->t_tier - w0);
            if (!prompt) ch->host_ms += spent * 1e3;
            ok = vkc_begin();
            pending = 1;
        }
        if (ok && !stopped && pending)
            ok = vkc_matmul(ch->L[L - 1].fc2, ch->zs, 0, ch->fo, 0, nr) && e55c_post(ch, c, ch->hpf, nr, 1);
        if (!stopped) {
            ok = ok && vkc_copy(ch->xd, 0, ch->xs, 0, (size_t)nr * HD) && (!last || e55c_pull(ch, m, start, E, pl));
            if (hp >= 0) { /* the last layer's host part, with its frame and the copies off */
                const int sent = ok && vkc_submit(0);
                ok = e55c_moe_host(ch, m, hp, nr, hg, sent) && sent && vkc_finish();
            } else
                ok = ok && vkc_submit(1);
        }
        if (inf) e55c_moe_books(ch, m, nr, ok && !stopped);
        if (stopped || !ok) break;
        const float *xd = vkc_ptr(ch->xd);
        if (all) memcpy(outs + (size_t)c0 * HD, xd, (size_t)nr * HD * 4);
        else if (last) memcpy(outs, xd + (size_t)(nr - 1) * HD, (size_t)HD * 4);
    }
    vkc_slice(slice_was);
    int ran = 0;
    if (stopped) ran = -1;
    else if (!ok) {
        if (!vkc_lost()) {
            vkc_finish();
            coli_vk_mark_lost();
        }
        e55c_off(ch, "a frame failed (the device was lost)");
    } else {
        e55c_pull_apply(ch, m, start, E, pl);
        if (all) memcpy(h, outs, (size_t)n * HD * 4);
        else memcpy(h + (size_t)(n - 1) * HD, outs, (size_t)HD * 4);
        ch->forwards++;
        ran = L;
        if (!prompt) { /* a decode step: toward its turn's line */
            VkcStats st1;
            vkc_stats(&st1);
            ch->dsteps++;
            ch->dsec += now_s() - fwd0;
            ch->dframes += st1.frames - st0.frames;
            ch->dwait += st1.wait_ms - st0.wait_ms;
            ch->ddev += st1.frame_ms - st0.frame_ms;
        }
    }
    free(pl);
    free(outs);
    free(chosen);
    free(weights);
    free(zsum);
    return ran;
}

/* The head on the device for `rows` normed final rows x: bf16 rows into logits (multimax after, on the host). 0: not
 * taken, the caller multiplies them. */
static int e55c_head(Model *m, const float *x, int rows, float *logits) {
    E55Chain *ch = g_e55c;
    if (!g_e55c_on || !ch || !ch->ok || ch->failed || !ch->head || rows < 1 || rows > 16 || vkc_lost()) return 0;
    const Cfg *c = &m->c;
    int ok = vkc_reserve(&ch->hx, (size_t)rows * c->dim * 4, VKC_DEV) &&
             vkc_reserve(&ch->lg, (size_t)rows * c->vocab * 4, VKC_DOWN) && vkc_begin() &&
             vkc_write(ch->hx, 0, x, (size_t)rows * c->dim * 4) && vkc_matmul(ch->head, ch->hx, 0, ch->lg, 0, rows) &&
             vkc_submit(1);
    if (ok) {
        memcpy(logits, vkc_ptr(ch->lg), (size_t)rows * c->vocab * 4);
        ch->head_runs++;
    } else if (!vkc_lost()) vkc_finish();
    return ok;
}

/* COLI_VK_TIER_DECODE_GB (vk_tier.c, vkt_decode_grow): the engine's part. From the fifth decode step after a prompt,
 * tried every eighth step until it took, into what the driver's budget has free beside 512 MiB and a pool block. */
static int g_e55c_tier_steps;
static void e55c_tier_step(void) {
    const int at = g_e55c_tier_steps++;
    if (at < 4 || at % 8 != 4 || !vkt_decode_want()) return;
    double used = 0, bud = 0;
    if (!coli_vk_mem_budget(&used, &bud)) return;
    const double room = (bud - used) * 1e9 - 512e6 - (double)coli_vk_block_bytes((size_t)256 << 20);
    if (room > 0) vkt_decode_grow((size_t)room);
}

/* A turn's decode steps: their frames, the host's waits and the frames' time on the device. */
static void e55c_turn(void) {
    E55Chain *ch = g_e55c;
    if (!ch || !ch->ok || !ch->dsteps) return;
    const double ns = (double)ch->dsteps;
    fprintf(stderr,
            "[VK] ernie55 chain: a decode turn of %llu steps: %.1f submissions, %.2f ms waiting for the device, "
            "%.2f ms of frames on the device, %.1f ms of routed experts on the host a step\n",
            ch->dsteps, ch->dframes / ns, ch->dwait / ns, ch->ddev / ns, ch->host_ms / ns);
    if (ch->look_named)
        fprintf(stderr,
                "[VK] ernie55 chain: lookahead (E55_LOOKAHEAD=%d): %.1f%% of its guesses routed, %.1f experts read "
                "ahead a step\n",
                ch->lk, 100.0 * (double)ch->look_hit / (double)ch->look_named, (double)ch->look_read / ns);
    ch->look_named = ch->look_hit = ch->look_read = 0;
    ch->dsteps = ch->dframes = 0;
    ch->dsec = ch->dwait = ch->ddev = ch->host_ms = 0;
    g_e55c_tier_steps = 0;
}
static void e55c_report(void) {
    E55Chain *ch = g_e55c;
    if (!ch || !ch->ok || !ch->forwards) return;
    VkcStats st;
    vkc_stats(&st);
    fprintf(stderr,
            "[VK] ernie55 chain: %llu forwards, %llu frames (%llu ops, %llu matmuls, %llu tiled GEMM), %.1f ms "
            "waiting for the device, %.1f MiB of chain buffers, %llu frames cut by COLI_VK_CHAIN_SLICE, the longest "
            "frame %.1f ms; the head on the device %llu times; %llu forwards declined\n",
            ch->forwards, st.frames, st.ops, st.matmuls, st.gemms, st.wait_ms, st.dev_bytes / 1048576.0, st.slices,
            st.frame_max_ms, ch->head_runs, ch->declined);
    if (ch->lw_fwd)
        fprintf(stderr, "[VK] ernie55 chain: %llu prompt forwards layer by layer (%llu rows)\n", ch->lw_fwd,
                ch->lw_rows);
    if (ch->msteps)
        fprintf(stderr,
                "[VK] ernie55 chain: %llu MoE layer steps with the routed experts in the frame: %llu routes on the "
                "device, %llu merged from the host; %.1f ms polling for the device's events\n",
                ch->msteps, ch->mdev, ch->mhost, ch->mpoll_ms);
    vkc_dmoe_hyb_report("ernie55", &ch->dm);
    vkc_prof_print();
}
/* After the tier's start: at exit the report, then the chain goes, then the device (atexit runs the last
 * registered first). */
static void e55c_atexit(void) {
    if (!g_e55c_inited) return;
    atexit(vkc_shutdown);
    atexit(e55c_report);
}

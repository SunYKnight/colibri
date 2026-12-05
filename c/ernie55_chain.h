/* ernie55_chain.h -- ERNIE 5.5 Flash's layers as a dense chain on the Vulkan device (vk_chain.h). Included once by
 * ernie55.c in a COLI_VULKAN build, before forward(), whose layer loop it stands in for; COLI_VK_CHAIN decides
 * (coli_vk_chain_decide; an integrated GPU's default COLI_VK_CHAIN_UNMEASURED: off, not measured there).
 *
 * The residual is hc_mult streams per position (mHC); unlike DeepSeek V4.1 a site collapses them with its OWN pre,
 * and its mix logits are scaled by 1 / (rms + eps) (chain_mhc's split with n & 1). What runs where, per layer, for
 * one chunk of rows (decode: one row; a prompt in chunks of COLI_VK_CHAIN_ROWS, 256 unless set):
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
 *     frame, or a MoE layer's two routers and fc1 into the latent, down to the host. Then the frame is waited for.
 *   host: the routing and the routed experts in the latent (moe_latent: the expert tier's batch and the CPU's
 *     share, summed in rank order, latent_norm), up for fc2.
 *   device, frame A2 (not waited for): the shared expert (SiTU-GLU) while the host computes.
 * After the chain's last layer the streams come back to the host, which runs mHC's head and the final norm; the
 * head (lm_head, bf16) runs on the device when its copy fits (e55c_head), multimax on the host.
 *
 * State, and who owns it: the host's stays canonical. What a forward changes there (the window ring and its
 * position map, the closed groups' latents, the compressor's group slots, the DSA layers' latent rows and index
 * keys) is pulled back once the forward's last chunk is through, as the CPU would have left it, so a lost device,
 * a reset, a checkpoint or a CPU forward never has to rebuild anything. The device mirrors it: the window rings
 * (window + chunk rows, so no row of a chunk overwrites one an earlier row still reads) and the compressor's groups
 * behind the watermark `valid`, each layer's latents (HCA) or latent rows and keys (DSA) behind its own `cvalid`.
 * Every host write lowers them (e55c_lower: a CPU forward, a reset, a restored checkpoint); a forward first copies
 * up what its rows read below its start that the device lacks.
 *
 * The chain declines (the CPU runs the forward, the watermarks follow) for a forward whose window and closed groups
 * pass the attention's 3072 entries (about 376k positions), and stays off for a model its ops do not take (a head
 * past 1024 floats, HCA layers of more than one ratio, a DSA latent row past 1024, more than 8 streams). A frame
 * that fails marks the device lost: the forward runs again on the CPU from its input, which the chain leaves
 * untouched until it is through, and the CPU runs from there. */
#include "vk_chain.h"

#define E55C_LIST_MAX 3072 /* chain_dsv4's attention: entries a row's list may hold */

typedef struct {
    ColiVkTensor *fna, *fnf;                                                    /* the mHC mixes as [mix][hc*dim] f32 */
    ColiVkTensor *wq_a, *wq_b, *wkv, *wo_a, *comp_wkv, *comp_wgate;             /* HCA */
    ColiVkTensor *q_a, *q_b, *kv_a, *k_b, *v_b, *idx_wq_b, *idx_wk, *idx_wproj; /* DSA */
    ColiVkTensor *gate_o, *wo;
    ColiVkTensor *mlp_gate, *mlp_up, *mlp_down;                          /* a dense layer's FFN */
    ColiVkTensor *router0, *router1, *fc1, *fc2, *sh_w1, *sh_w3, *sh_w2; /* a MoE layer's */
    VkcBuf *win, *ring, *ckv; /* HCA: window ring, compressor group, latents */
    VkcBuf *mla, *ikey;       /* DSA: [latent | k_pe] rows, index keys */
    int ccap, cvalid;         /* rows the mirror holds room for, and the host's */
    size_t o_an, o_fn, o_hca, o_hcf, o_sink, o_vha, o_qn, o_kn, o_cn, o_ape, o_ikw, o_ikb; /* in prm */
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
    VkcBuf *l0d, *l1d, *zd, *zs, *xd, *pull;
    VkcBuf *hx, *lg; /* the head's rows up and its logits down */
    ColiVkTensor *head;
    unsigned long long forwards, head_runs, declined, dsteps, dframes;
    double host_ms, dsec, dwait, ddev;
} E55Chain;

static E55Chain *g_e55c;
static int g_e55c_on; /* COLI_VK_CHAIN's decision, while the chain runs */
static VkcFit g_e55c_fit;
static int g_e55c_inited; /* vkc_init came up: the chain's context goes at exit */

/* COLI_VK_CHAIN_ROWS: a prompt chunk's rows (256 unless set). */
static int e55c_rows_env(void) {
    const char *e = getenv("COLI_VK_CHAIN_ROWS");
    const int v = e && *e && strcmp(e, "auto") ? atoi(e) : 256;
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
    return NULL;
}

/* ---- the host's writes: the device's copies follow ----------------------------------------------------------- */
static void e55c_lower(Model *m, int pos) {
    E55Chain *ch = g_e55c;
    if (!ch || !ch->ok) return;
    if (pos < 0) pos = 0;
    if (ch->valid > pos) ch->valid = pos;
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
           e55c_res(&ch->dlist, r * (size_t)(ch->K + ch->W), VKC_DEV) && e55c_res(&ch->l0d, r * E, VKC_DOWN) &&
           e55c_res(&ch->l1d, r * E, VKC_DOWN) && e55c_res(&ch->zd, r * (size_t)c->moe_latent, VKC_DOWN) &&
           e55c_res(&ch->zs, r * (size_t)c->moe_latent, VKC_UP) && e55c_res(&ch->xd, r * HD, VKC_DOWN);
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
        ok = (d->router0 = e55c_up(&l->router0)) && (d->router1 = e55c_up(&l->router1)) &&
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
                          &d->router0,    &d->router1,   &d->fc1,    &d->fc2,  &d->sh_w1,    &d->sh_w3,  &d->sh_w2};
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
    int dsa = 0;
    for (int i = 0; i < n; i++) dsa += m->L[i].dsa;
    size_t bytes = 0, tensors = 0;
    coli_vk_mem_info(&bytes, &tensors);
    fprintf(stderr,
            "[VK] ernie55 chain: %d of %d layers on the device (%d HCA, %d DSA), %d streams, prompt chunks of "
            "%d rows, the head %s; %zu matrices (%.1f MiB)\n",
            n, c->n_layers, n - dsa, dsa, c->hc_mult, ch->rows, ch->head ? "on the device" : "on the CPU", tensors,
            bytes / 1048576.0);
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
    return vkc_dsv4_attn(ch->q, d->win, d->ckv, ch->hlist, ch->prm, ch->heads, &a) &&
           e55c_rope(ch, ch->heads, nr * nh, nh, rd, hd - rd, qrow, hd, 0, 1) &&
           vkc_ew(ch->mixed, ch->heads, NULL, NULL, ch->prm, &mix) &&
           vkc_matmul(d->gate_o, ch->qr, 0, ch->gate, 0, nr) &&
           vkc_mla_hgemm(d->wo_a, ch->mixed, ch->grp, ch->gate, &g) && vkc_matmul(d->wo, ch->grp, 0, ch->br, 0, nr);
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
             vkc_dsv4_score(ch->iq, ch->ihw, d->ikey, NULL, ch->isc, &sp) && vkc_dsv4_topk(ch->isc, ch->dlist, &tp);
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
    return vkc_dsv4_attn(ch->q, d->mla, d->mla, ch->dlist, ch->prm, ch->heads, &a) &&
           vkc_mla_hgemv(d->v_b, ch->heads, ch->o, NULL, &vb) && vkc_ew(ch->mixed, ch->o, NULL, NULL, ch->prm, &mix) &&
           vkc_ew(ch->mixed, ch->mixed, ch->gate, NULL, NULL, &gt) && vkc_matmul(d->wo, ch->mixed, 0, ch->br, 0, nr);
}

/* SiTU-GLU through three matrices (layer 0's FFN, the shared expert): nrm -> out */
static int e55c_glu(E55Chain *ch, const Cfg *c, ColiVkTensor *wg, ColiVkTensor *wu, ColiVkTensor *wd, int inter, int nr,
                    VkcBuf *out) {
    VkcSitu sp = {nr * inter, 0, 0, 0, c->situ_beta, c->situ_lbeta};
    return vkc_matmul(wg, ch->nrm, 0, ch->gs, 0, nr) && vkc_matmul(wu, ch->nrm, 0, ch->us, 0, nr) &&
           vkc_situ(ch->gs, ch->us, ch->hs, &sp) && vkc_matmul(wd, ch->hs, 0, out, 0, nr);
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
                ok = vkc_write(ch->L[i].win, (size_t)(q % ch->Wd) * hd * 4, m->L[i].window + (size_t)(q % W) * hd,
                               (size_t)hd * 4);
    }
    for (int i = 0; i < ch->n && ok; i++) {
        const Layer *l = &m->L[i];
        E55cLayer *d = &ch->L[i];
        if (!l->dsa) {
            const int r = c->compress_ratio[i], g1 = start / r;
            if (ch->valid < start)
                ok = vkc_write(d->ring, 0, l->cstate_kv, (size_t)r * hd * 4) &&
                     vkc_write(d->ring, (size_t)r * hd * 4, l->cstate_score, (size_t)r * hd * 4);
            if (ok && d->cvalid < g1)
                ok = vkc_write(d->ckv, (size_t)d->cvalid * hd * 4, l->ckv + (size_t)d->cvalid * hd,
                               (size_t)(g1 - d->cvalid) * hd * 4);
            if (ok) d->cvalid = g1;
        } else if (d->cvalid < start) {
            const size_t row = (size_t)c->mla_kv_lora + c->mla_rope, ihd = c->index_head_dim, t0 = (size_t)d->cvalid;
            ok = vkc_write(d->mla, t0 * row * 4, l->mla_cache + t0 * row, (size_t)(start - d->cvalid) * row * 4) &&
                 vkc_write(d->ikey, t0 * ihd * 4, l->idx_key + t0 * ihd, (size_t)(start - d->cvalid) * ihd * 4);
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
static int e55c_pull(E55Chain *ch, Model *m, int start, int E, const E55cPull *pl) {
    const Cfg *c = &m->c;
    const int hd = c->head_dim, W = ch->W, q0 = E - W > start ? E - W : start;
    int ok = 1;
    for (int i = 0; ok && i < ch->n; i++) {
        const E55cLayer *d = &ch->L[i];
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
    }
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
    /* chunk rows: the scratch's, and as many as the indexer's scores of the whole context take */
    int rows = n < ch->rows ? n : ch->rows;
    if (E - ch->W > 0 && (long long)rows * (E - ch->W) > ch->iscw) {
        const int fit = (int)(ch->iscw / (E - ch->W));
        if (fit >= 1) rows = fit;
        else {
            const size_t want = (size_t)(E - ch->W) * 2;
            if (vkc_reserve(&ch->isc, want * 4, VKC_DEV)) {
                ch->iscw = (int)want;
                rows = 1;
            } else {
                e55c_off(ch, "device memory for the indexer's scores refused");
                return 0;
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
    for (int c0 = 0; ok && c0 < n && !stopped; c0 += rows) {
        if (coli_prompt_break()) {
            stopped = 1;
            break;
        }
        const int nr = n - c0 < rows ? n - c0 : rows, last = c0 + nr == n;
        f.pb = start + c0;
        f.nr = nr;
        ok = vkc_begin() && vkc_write(ch->xs, 0, h + (size_t)c0 * HD, (size_t)nr * HD * 4) && e55c_tables(ch, m, &f) &&
             (c0 > 0 || e55c_sync(ch, m, start));
        int pending = 0;
        for (int i = 0; ok && i < L; i++) {
            const Layer *l = &m->L[i];
            E55cLayer *d = &ch->L[i];
            if (i > 0 && prompt && coli_prompt_break()) {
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
            /* A1 through: the routers' logits and the latent down */
            ok = ok && vkc_matmul(d->router0, ch->nrm, 0, ch->l0d, 0, nr) &&
                 vkc_matmul(d->router1, ch->nrm, 0, ch->l1d, 0, nr) && vkc_matmul(d->fc1, ch->nrm, 0, ch->zd, 0, nr) &&
                 vkc_submit(1);
            m->t_attn += now_s() - ta;
            /* A2: the shared expert while the host computes the routed experts */
            ok = ok && vkc_begin() && e55c_glu(ch, c, d->sh_w1, d->sh_w3, d->sh_w2, c->moe_inter, nr, ch->ds) &&
                 vkc_submit(0);
            if (!ok) break;
            const double t1 = now_s(), e0 = m->t_expert, k0 = m->es.t_disk, w0 = m->t_tier;
            if (nr == 1) m->dec_routes += (uint64_t)c->n_activated;
            moe_route_rows(c, l, vkc_ptr(ch->l0d), vkc_ptr(ch->l1d), nr, chosen, weights);
            moe_latent(m, i, vkc_ptr(ch->zd), nr, chosen, weights, NULL, NULL, zsum);
            memcpy(vkc_ptr(ch->zs), zsum, (size_t)nr * c->moe_latent * sizeof(float));
            const double spent = now_s() - t1;
            m->t_dense += spent - (m->t_expert - e0) - (m->es.t_disk - k0) - (m->t_tier - w0);
            if (!prompt) ch->host_ms += spent * 1e3;
            ok = vkc_begin();
            pending = 1;
        }
        if (stopped) break;
        if (ok && pending)
            ok = vkc_matmul(ch->L[L - 1].fc2, ch->zs, 0, ch->fo, 0, nr) && e55c_post(ch, c, ch->hpf, nr, 1);
        ok = ok && vkc_copy(ch->xd, 0, ch->xs, 0, (size_t)nr * HD) && (!last || e55c_pull(ch, m, start, E, pl)) &&
             vkc_submit(1);
        if (!ok) break;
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
    vkc_prof_print();
}
/* After the tier's start: at exit the report, then the chain goes, then the device (atexit runs the last
 * registered first). */
static void e55c_atexit(void) {
    if (!g_e55c_inited) return;
    atexit(vkc_shutdown);
    atexit(e55c_report);
}

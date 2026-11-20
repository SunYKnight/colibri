/* hy4f_vk.h -- Hy4-flash's routed experts on the Vulkan expert tier (vk_tier.h), for hy4f.c.
 *
 * The experts run in the latent width (n_lat in, n_lat out, n_ff_exp inside), so to the tier a
 * layer's experts are an ordinary SwiGLU MoE of hidden n_lat: it gets the latent rows, the
 * clamped SwiGLU (one clamp for every layer, or the tier stays off) and the GGUF's blocks as
 * the file has them (IQ2_XXS gate/up and IQ2_S down on the published files, the forms by layer
 * when they differ). moe() routes every row first; then per block of rows the resident experts
 * go to the device as one batch while the CPU computes the other pairs, and every pair lands
 * in contrib[row][rank], which moe() sums in rank order: the sum's order never depends on what
 * was resident. Each expert the CPU computed passes its slot to the tier (vkt_note), which may
 * promote it. Streaming (a big prompt chunk's cold experts uploaded and computed there) takes
 * the experts from the slot cache, read into it when the cache holds a whole layer, else into
 * buffers of their own, so a streamed expert never evicts one the CPU half of the step holds.
 *
 * History: the routing counts (route_trace.h) go to COLI_USAGE, else <SNAP>/.coli_usage, after
 * every serve turn and run; the next start warms the device from them, the hottest first. */
#ifndef HY4F_VK_H
#define HY4F_VK_H
#ifdef COLI_VULKAN

#define HY_VK_ROWS 64   /* rows per tier step when it does not stream */

static char g_vk_usage[2100];   /* the history's path; empty = none */
static uint64_t g_vk_dec_routes, g_vk_dec_dev;
static double g_vk_t[2][3];   /* [prompt, decode] expert steps: issue, CPU, join (s) */

static VktExpertSrc hy_vk_src(const Layer *l, const uint8_t *b) {
    return (VktExpertSrc){ b + l->ex_off[0], b + l->ex_off[1], b + l->ex_off[2], NULL, NULL, NULL };
}

static int hy_vk_in_ram(void *ctx, int layer, int e) {
    const Layer *l = &((Model *)ctx)->L[layer];
    return l->where && l->where[e] >= 0;
}

/* The tier's host pool took `bytes` of the RAM the slot cache was sized from: fewer slots a
 * layer, top-k at least. Called during vkt_init, before any slot holds an expert. */
static void hy_vk_ram_given(void *ctx, size_t bytes) {
    Model *m = (Model *)ctx;
    const Cfg *c = &m->c;
    int moe_layers = 0;
    int64_t ex = 0;
    for (int il = 0; il < c->n_layer; il++)
        if (m->L[il].moe) { moe_layers++; ex = m->L[il].ex_total > ex ? m->L[il].ex_total : ex; }
    if (!moe_layers || !ex) return;
    const size_t per = (size_t)ex * (size_t)moe_layers;
    const int was = m->ecap;
    int cap = was - (int)((bytes + per - 1) / per);
    if (cap < c->n_used) cap = c->n_used;
    for (int il = 0; il < c->n_layer; il++) {
        Layer *l = &m->L[il];
        for (int s = cap; l->moe && s < was; s++) {
            if (l->slot[s].eid >= 0) l->where[l->slot[s].eid] = -1;
            free(l->slot[s].buf);
            l->slot[s].buf = NULL; l->slot[s].eid = -1;
        }
    }
    m->ecap = cap;
    fprintf(stderr, "[VK] hy4f: the tier's host pool took %.1f GiB of the RAM the expert cache was sized from: "
            "%d slots a layer, not %d\n", bytes / 1073741824.0, cap, was);
}

/* Experts eids[0..n) of a layer for the tier to stream: the slot cache's buffers where it holds
 * them. A miss is read into the cache when it holds every expert of a layer (a whole layer then
 * crosses the disk once a run), else into a buffer of its own (*h, freed by release), so a
 * streamed expert never evicts one the CPU half of the step holds. The cache's buffers stay
 * valid until the layer's next experts_fetch: the tier copies them out before it loads more. */
static int hy_vk_load_batch(void *ctx, int layer, const int *eids, int n, VktExpertSrc *srcs, void **h) {
    Model *m = (Model *)ctx;
    Layer *l = &m->L[layer];
    if (n > 64) n = 64;
    uint8_t *buf[64];
    if (m->ecap >= m->c.n_expert) {
        experts_fetch(m, layer, eids, n, buf);
        for (int i = 0; i < n; i++) { srcs[i] = hy_vk_src(l, buf[i]); h[i] = NULL; }
        return n;
    }
    int miss[64], nmiss = 0;
    for (int i = 0; i < n; i++) {
        const int s = l->where[eids[i]];
        h[i] = NULL;
        if (s >= 0) { buf[i] = l->slot[s].buf; continue; }
        buf[i] = (uint8_t *)aligned_alloc(64, (size_t)l->ex_total);
        if (!buf[i]) die("out of memory for a streamed expert");
        h[i] = buf[i];
        miss[nmiss++] = i;
    }
    int bad = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(|:bad)
    for (int t = 0; t < 3 * nmiss; t++) {
        const int i = miss[t / 3], part = t % 3;
        bad |= gguf_read(&m->g, l->ex[part], buf[i] + l->ex_off[part], (int64_t)eids[i] * l->ex_bytes[part], l->ex_bytes[part]) != 0;
    }
    if (bad) die("expert read failed (layer %d)", layer);
    for (int i = 0; i < n; i++) srcs[i] = hy_vk_src(l, buf[i]);
    return n;
}

static int hy_vk_load(void *ctx, int layer, int e, VktExpertSrc *src, void **h) {
    return hy_vk_load_batch(ctx, layer, &e, 1, src, h) == 1;
}

static void hy_vk_release(void *ctx, void *h) { (void)ctx; free(h); }

/* A matrix type as the tier takes it: the GGUF's blocks (shaders/blockdec.glsl), f32 or bf16
 * rows; VKT_SRC_NONE when it has no device form for rows of `cols`. */
static VktFmt hy_vk_fmt(int t, int cols) {
    if (t == GQ_F32) return (VktFmt){ VKT_SRC_F32, 0 };
    if (t == GQ_BF16) return (VktFmt){ VKT_SRC_BF16, 0 };
    const int be = t >= 0 && t < 43 ? coli_vk_block_elems(100 + t) : 0;
    return (VktFmt){ be && cols % be == 0 ? (VktSrc)(VKT_SRC_GGML + t) : VKT_SRC_NONE, 0 };
}

/* The forms of every layer (the dense ones take the main form: they never reach the tier);
 * the most common (gate/up, down) pair is the main form, *lgu / *ldn the layers' when they
 * differ, else NULL. 0 with a line when the tier cannot hold these experts. */
static int hy_vk_forms(const Model *m, VktFmt *gu, VktFmt *dn, VktFmt **lgu_out, VktFmt **ldn_out) {
    const Cfg *c = &m->c;
    const int L = c->n_layer;
    const char *no = NULL;
    VktFmt *lgu = (VktFmt *)calloc((size_t)L, sizeof *lgu), *ldn = (VktFmt *)calloc((size_t)L, sizeof *ldn);
    if (!lgu || !ldn) no = "out of memory";
    float clamp = -1;
    for (int il = 0; !no && il < L; il++) {
        const Layer *l = &m->L[il];
        if (!l->moe) continue;
        if (clamp < 0) clamp = c->clamp[il];
        if (c->clamp[il] != clamp) no = "the layers clamp their SwiGLU differently";
        else if (l->ex_t[0] != l->ex_t[1]) no = "gate and up differ in type";
        lgu[il] = hy_vk_fmt(l->ex_t[0], l->ex_cols[0]);
        ldn[il] = hy_vk_fmt(l->ex_t[2], l->ex_cols[2]);
        if (!no && (lgu[il].kind == VKT_SRC_NONE || ldn[il].kind == VKT_SRC_NONE)) no = "a type without a device form";
    }
    int best = -1, bestn = 0, forms = 0;
    for (int il = 0; !no && il < L; il++) {
        if (!m->L[il].moe) continue;
        int n = 0, first = 1;
        for (int j = 0; j < L; j++) {
            const int same = m->L[j].moe && lgu[j].kind == lgu[il].kind && ldn[j].kind == ldn[il].kind;
            n += same;
            if (same && j < il) first = 0;
        }
        forms += first;
        if (n > bestn) { bestn = n; best = il; }
    }
    if (!no && best < 0) no = "no MoE layer";
    if (!no && forms > VKT_FORMS - 1) no = "more distinct types than the tier holds";
    if (no) {
        fprintf(stderr, "[VK] tier hy4f: the GGUF's experts: %s; the tier stays off\n", no);
        free(lgu); free(ldn);
        return 0;
    }
    for (int il = 0; il < L; il++) if (!m->L[il].moe) { lgu[il] = lgu[best]; ldn[il] = ldn[best]; }
    *gu = lgu[best]; *dn = ldn[best];
    fprintf(stderr, "[VK] tier hy4f: the experts' rows go to the device as the file has them (%s gate/up, %s down",
            gq_type_name(m->L[best].ex_t[0]), gq_type_name(m->L[best].ex_t[2]));
    if (forms > 1) fprintf(stderr, " on %d of the MoE layers, the others their own types", bestn);
    fprintf(stderr, ")\n");
    if (forms > 1) { *lgu_out = lgu; *ldn_out = ldn; }
    else { free(lgu); free(ldn); }
    return 1;
}

/* What a full context's state takes, allocated as the sequence grows (state_grow): the RAM
 * the tier's host pool must leave. */
static size_t hy_vk_state_later(const Model *m) {
    const Cfg *c = &m->c;
    double per_pos = 0;
    for (int il = 0; il < c->n_layer; il++)
        per_pos += 4.0 * (c->kv_rank + c->n_rot) + (m->L[il].has_idx ? 4.0 * c->idx_hd * (2.0 + 1.0 / c->kpool) : 0);
    return (size_t)(per_pos * m->max_ctx);
}

static void hy_vk_save(void) { if (g_vk_usage[0]) rt_save(g_vk_usage, 1); }

/* COLI_VULKAN=1: open the device, place the dense chain (hy4f_chain.h: its matrices count
 * as used before the tier sizes itself), describe the experts, read the history and warm
 * the device from it (the hottest first, the rest of its room filled: COLI_VK_TIER_FILL). */
static void hy_vk_tier_start(Model *m, const char *snap) {
    const Cfg *c = &m->c;
    int moe_layers = 0;
    int64_t ex = 0;
    for (int il = 0; il < c->n_layer; il++)
        if (m->L[il].moe) { moe_layers++; ex = m->L[il].ex_total > ex ? m->L[il].ex_total : ex; }
    const int tier = vkt_wanted() && moe_layers > 0;
    if (!coli_vk_init_env_tier("hy4f", tier)) return;
    /* the device goes at exit after the chain's and the tier's teardown (atexit: last
     * registered first), and whether or not the tier starts: vkt_init makes its pipelines
     * before it can refuse */
    atexit(coli_vk_shutdown);
    hyc_start(m);
    if (!tier) return;
    VktFmt gu, dn, *lgu = NULL, *ldn = NULL;
    if (!hy_vk_forms(m, &gu, &dn, &lgu, &ldn)) return;
    float clamp = 0;
    for (int il = 0; il < c->n_layer; il++) if (m->L[il].moe) { clamp = c->clamp[il]; break; }
    VktConfig vc = { .engine = "hy4f", .layers = c->n_layer, .experts = c->n_expert,
                     .hidden = c->n_lat, .inter = c->n_ff_exp, .topk = c->n_used,
                     .gate_up = gu, .down = dn, .layer_gate_up = lgu, .layer_down = ldn,
                     .act = VKT_ACT_SWIGLU, .act_limit = clamp,
                     .max_rows = HY_VK_ROWS * c->n_used,
                     .ram_reserve = (size_t)ex * (size_t)m->ecap * (size_t)moe_layers,
                     .ram_floor = (size_t)ex * (size_t)c->n_used * (size_t)moe_layers, .ram_given = hy_vk_ram_given,
                     .ram_later = hy_vk_state_later(m),
                     .in_ram = hy_vk_in_ram, .ram_ctx = m,
                     .load = hy_vk_load, .release = hy_vk_release, .load_ctx = m, .load_batch = hy_vk_load_batch };
    rt_init("hy4f", c->n_layer, c->n_expert);
    for (int il = 0; il <= c->n_layer; il++) if (il == c->n_layer || !m->L[il].moe) rt_drop_row(il);
    const char *up = getenv("COLI_USAGE");
    if (up && *up) snprintf(g_vk_usage, sizeof g_vk_usage, "%s", up);
    else snprintf(g_vk_usage, sizeof g_vk_usage, "%s/.coli_usage", snap);
    const int64_t hist = rt_load(g_vk_usage);
    if (hist > 0) fprintf(stderr, "[USAGE] expert history: %lld selections (%s)\n", (long long)hist, g_vk_usage);
    const int on = vkt_init(&vc, rt_counts_all());
    free(lgu); free(ldn);   /* read during vkt_init only */
    if (!on) { rt_destroy(); g_vk_usage[0] = 0; return; }
    atexit(vkt_shutdown);
    const int all = c->n_layer * c->n_expert;
    int *pl = (int *)malloc(sizeof(int) * (size_t)all), *pe = (int *)malloc(sizeof(int) * (size_t)all);
    const char *warm = getenv("COLI_VK_TIER_WARM");   /* 0: the tier fills as experts pass by */
    const int n = pl && pe && !(warm && *warm == '0') ? vkt_plan(pl, pe, all) : 0;
    if (n > 0) {
        const double t0 = now_s();
        int bad = 0;
        #pragma omp parallel for schedule(dynamic, 1) reduction(|:bad)
        for (int i = 0; i < n; i++) {   /* from the slot cache when it holds the expert (the preload) */
            const Layer *l = &m->L[pl[i]];
            const int s = l->where ? l->where[pe[i]] : -1;
            uint8_t *own = s >= 0 ? NULL : (uint8_t *)aligned_alloc(64, (size_t)l->ex_total), *b = s >= 0 ? l->slot[s].buf : own;
            int ok = b != NULL;
            for (int part = 0; part < 3 && own; part++)
                ok = ok && gguf_read(&m->g, l->ex[part], b + l->ex_off[part], (int64_t)pe[i] * l->ex_bytes[part], l->ex_bytes[part]) == 0;
            if (ok) {
                const VktExpertSrc src = hy_vk_src(l, b);
                vkt_put(pl[i], pe[i], &src);
            } else bad = 1;
            free(own);
        }
        if (bad) die("the tier's warm start could not read its experts");
        vkt_put_done();
        vkt_warm_report("hy4f", n, now_s() - t0);
    }
    free(pl); free(pe);
}

/* The routed pairs of S rows (sel[S][K], weights wt[S][K]) summed into mix[S][n_lat]: per block
 * of rows the device's resident (and streamed) experts as one batch, the CPU's pairs meanwhile
 * into a buffer of their own; then each row's pairs in rank order, the device's read where the
 * join left them (a prompt step's are hundreds of MB: a copy took longer than the device). */
static void hy_vk_moe(Model *m, int il, const float *rin, int S, const int *sel, const float *wt, float *mix) {
    const int K = m->c.n_used, nl = m->c.n_lat;
    const int B = vkt_step_rows(S, HY_VK_ROWS);
    uint8_t *taken = (uint8_t *)malloc((size_t)B * K), *want = (uint8_t *)malloc((size_t)B * K);
    const float **dev = (const float **)malloc(sizeof(float *) * (size_t)B * K);
    float *cb = falloc((int64_t)B * K * nl);
    if (!taken || !want || !dev) die("out of memory");
    for (int s0 = 0; s0 < S; s0 += B) {
        const int rows = S - s0 < B ? S - s0 : B, n = rows * K;
        const float *xb = rin + (int64_t)s0 * nl;
        const int *ib = sel + (int64_t)s0 * K;
        const double t0 = now_s();
        const int ndev = vkt_issue(il, xb, rows, K, ib, taken);
        const double t1 = now_s();
        for (int i = 0; i < n; i++) want[i] = !taken[i];
        experts_cpu(m, il, xb, rows, ib, want, cb);
        const double t2 = now_s();
        if (ndev && !vkt_join(dev)) {   /* the batch failed (the tier stops): those pairs here */
            experts_cpu(m, il, xb, rows, ib, taken, cb);
            memset(taken, 0, (size_t)n);
        }
        for (int i = 0; i < n; i++) if (!taken[i]) dev[i] = cb + (int64_t)i * nl;
        mix_rows((const float *const *)dev, wt + (int64_t)s0 * K, rows, K, nl, mix + (int64_t)s0 * nl);
        double *t = g_vk_t[rows == 1];
        t[0] += t1 - t0; t[1] += t2 - t1; t[2] += now_s() - t2;
        if (rows == 1) {
            g_vk_dec_routes += (uint64_t)n;
            for (int i = 0; i < n; i++) g_vk_dec_dev += taken[i];
        }
    }
    free(taken); free(want); free(dev); free(cb);
}

/* The tier's line for a run or a turn, with the decode steps' share on the device, and where
 * the host's expert steps spent their time: the issue (a prompt step's streaming loads and
 * uploads), the CPU's pairs, the join and the sum (the device's rest, the rows added). */
static void hy_vk_report(Model *m, const char *scope) {
    if (!vkt_ready()) return;
    vkt_report(scope, (unsigned long long)m->ex_hits, (unsigned long long)m->ex_miss);
    if (g_vk_dec_routes)
        fprintf(stderr, "[VK] hy4f: decode: %.1f%% of the routed experts on the device (%llu of %llu)\n",
                100.0 * (double)g_vk_dec_dev / (double)g_vk_dec_routes, (unsigned long long)g_vk_dec_dev,
                (unsigned long long)g_vk_dec_routes);
    for (int d = 0; d < 2; d++)
        if (g_vk_t[d][0] + g_vk_t[d][1] + g_vk_t[d][2] > 0)
            fprintf(stderr, "[VK] hy4f: %s expert steps: issue %.2fs, CPU %.2fs, join and sum %.2fs\n", d ? "decode" : "prompt",
                    g_vk_t[d][0], g_vk_t[d][1], g_vk_t[d][2]);
    g_vk_dec_dev = g_vk_dec_routes = 0;
    memset(g_vk_t, 0, sizeof g_vk_t);
}

#else
static inline void hy_vk_tier_start(Model *m, const char *snap) { (void)m; (void)snap; }
static inline void hy_vk_moe(Model *m, int il, const float *rin, int S, const int *sel, const float *wt, float *mix) {
    (void)m; (void)il; (void)rin; (void)S; (void)sel; (void)wt; (void)mix;
}
static inline void hy_vk_report(Model *m, const char *scope) { (void)m; (void)scope; }
static inline void hy_vk_save(void) {}
#endif /* COLI_VULKAN */
#endif /* HY4F_VK_H */

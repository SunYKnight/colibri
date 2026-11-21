/* Raw streaming slots (vk_tier.c "raw slots", COLI_VK_VRAMIO) against the ordinary slots.
 *
 * A model of MXFP4 experts sits in a file as a checkpoint lays them out: per layer a run of ue8m0 scales and a
 * run of FP4 rows, an expert's three matrices adjacent in each, every offset 8 past a multiple of 16, the file
 * ending with its last tensor. The same routed steps then stream its cold experts through
 *   off     the ordinary slots (rows and f32 scales converted on the CPU),
 *   copy    raw slots, each read a pread and a copy through the arena's mapping (COLI_VK_VRAMIO=copy),
 *   vramio  raw slots filled by /dev/vramio (COLI_VK_VRAMIO=1), where the module is loaded,
 *   failed  copy, one expert's file closed under its plan: that read fails and the rest go through RAM.
 * Every device row of every step is the off run's bit for bit, and the off run's within 2e-3 of a float
 * reference. Experts of three more kinds are in every raw run: one without a plan and one whose rows sit two
 * bytes off a word (both through RAM into the raw slot), and one whose six tensors are six reads.
 *
 * The file needs direct I/O:   ./tests/test_vk_raw shaders/qmatmul.spv <a directory on ext4, xfs, btrfs>
 * Exit 0 with a line saying so where no Vulkan device answers or the directory has no direct I/O (tmpfs).
 * -DRAW_BIG (make tests/test_vk_raw VK=1 EXTRA_CFLAGS=-DRAW_BIG): twelve experts of DeepSeek V4.1 Flash's size
 * (5120 x 2304, 18.8 MB each, a file of 226 MB), the runs against each other without the float reference:
 * the slots, reads and kernels at the size a released checkpoint gives them. */
#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "../backend_vulkan.h"
#include "../vk_tier.h"

static int fails;
#define CHECK(c, ...) do { \
    if (!(c)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } \
} while (0)

#ifdef RAW_BIG
enum { L = 1, E = 12, K = 4, H = 5120, F = 2304, GS = 32, STEPS = 3, REF = 0 };
#else
enum { L = 2, E = 24, K = 4, H = 256, F = 128, GS = 32, STEPS = 5, REF = 1 };
#endif
/* the six tensors of an expert in the tier's order: gate, up and down, each its rows then its scales */
enum { T_GW, T_GS, T_UW, T_US, T_DW, T_DS, NT };
static const float LIMIT = 10.0f;

static uint8_t *g_img;                 /* the file's bytes */
static size_t g_size;
static size_t g_off[L][E][NT];
static int g_fd = -1, g_bad_fd = -1;   /* the file with O_DIRECT; a descriptor that is closed */
static int g_fail_eid = -1;            /* the expert whose plan names g_bad_fd */
static size_t g_slot;                  /* the bytes the largest plan takes */
static unsigned rng = 11;
static unsigned rnd(void) { rng = rng * 1103515245u + 12345u; return rng >> 8; }

static size_t tensor_bytes(int t) {
    static const size_t n[NT] = {(size_t)F * (H / 2), (size_t)F * (H / GS), (size_t)F * (H / 2), (size_t)F * (H / GS),
                                 (size_t)H * (F / 2), (size_t)H * (F / GS)};
    return n[t];
}
/* The file's image. On disk the matrices go w1, w2, w3 (gate, down, up), as a checkpoint's names sort. */
static void image_make(void) {
    static const int scales[3] = {T_GS, T_DS, T_US}, rows[3] = {T_GW, T_DW, T_UW};
    size_t pos = 3 * 4096 + 3896;      /* past a header: 8 past a multiple of 16 */
    for (int l = 0; l < L; l++) {
        for (int e = 0; e < E; e++)
            for (int m = 0; m < 3; m++) { g_off[l][e][scales[m]] = pos; pos += tensor_bytes(scales[m]); }
        for (int e = 0; e < E; e++) {
            const size_t shim = e == 3 ? 2 : 0;   /* expert 3's rows start between two words */
            pos += shim;
            for (int m = 0; m < 3; m++) { g_off[l][e][rows[m]] = pos; pos += tensor_bytes(rows[m]); }
            pos += shim;
        }
    }
    g_size = pos;
    g_img = malloc(g_size);
    for (size_t i = 0; i < g_size; i++) g_img[i] = (uint8_t)rnd();
    for (int l = 0; l < L; l++)
        for (int e = 0; e < E; e++)
            for (int t = T_GS; t < NT; t += 2)
                for (size_t i = 0; i < tensor_bytes(t); i++) g_img[g_off[l][e][t] + i] = (uint8_t)(120 + rnd() % 4);
}

/* ---- the engine's hooks ---- */
static VktExpertSrc src_of(int l, int e) {
    const size_t *o = g_off[l][e];
    return (VktExpertSrc){g_img + o[T_GW], g_img + o[T_UW], g_img + o[T_DW],
                          g_img + o[T_GS], g_img + o[T_US], g_img + o[T_DS]};
}
static int load_cb(void *ctx, int layer, int eid, VktExpertSrc *src, void **h) {
    (void)ctx; *src = src_of(layer, eid); *h = NULL;
    return 1;
}
static void release_cb(void *ctx, void *h) { (void)ctx; (void)h; }
/* An expert's reads: its tensors in file order, a tensor whose block-aligned range touches the read before
 * joining it (two reads here: the scales, the rows); experts 6, 14, 22 a read a tensor. None for 5, 13, 21. */
static int plan_cb(void *ctx, int layer, int eid, VktRawPlan *p) {
    int order[NT], made = eid % 8 != 5;
    (void)ctx;
    for (int t = 0; t < NT; t++) {
        int at = t;
        while (at > 0 && g_off[layer][eid][order[at - 1]] > g_off[layer][eid][t]) { order[at] = order[at - 1]; at--; }
        order[at] = t;
    }
    memset(p, 0, sizeof *p);
    for (int i = 0; made && i < NT; i++) {
        const int t = order[i];
        const uint64_t off = g_off[layer][eid][t], lo = off & ~(uint64_t)4095;
        const uint64_t hi = (off + tensor_bytes(t) + 4095) & ~(uint64_t)4095;
        VktRawRead *r = p->nread ? &p->read[p->nread - 1] : NULL;
        if (r && eid % 8 != 6 && lo <= r->file_off + r->len) r->len = hi - r->file_off;
        else {
            const uint64_t at = r ? r->at + r->len : 0;
            r = &p->read[p->nread++];
            *r = (VktRawRead){.fd = eid == g_fail_eid ? g_bad_fd : g_fd, .drive = eid % 2, .file_off = lo,
                              .len = hi - lo, .at = at};
        }
        r->need = r->file_off + r->len > g_size ? g_size - r->file_off : r->len;
        const uint64_t in_slot = r->at + (off - r->file_off);
        if (t % 2) p->scales[t / 2] = in_slot;
        else p->rows[t / 2] = in_slot;
    }
    return made;
}

/* ---- a float reference of one expert ---- */
static float weight(const uint8_t *rows, const uint8_t *sc, int I, int o, int i) {
    static const float lut[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    const int v = (rows[(size_t)o * (I / 2) + (i >> 1)] >> ((i & 1) * 4)) & 15;
    return ((v & 8) ? -lut[v & 7] : lut[v & 7]) * ldexpf(1.0f, sc[(size_t)o * (I / GS) + i / GS] - 127);
}
static void expert_ref(int l, int e, const float *x, float *y) {
    const VktExpertSrc s = src_of(l, e);
    float h[F];
    for (int o = 0; o < F; o++) {
        double a = 0, b = 0;
        for (int i = 0; i < H; i++) {
            a += (double)weight(s.g, s.gs, H, o, i) * x[i];
            b += (double)weight(s.u, s.us, H, o, i) * x[i];
        }
        float g = (float)a, u = (float)b;
        if (g > LIMIT) g = LIMIT;
        if (u > LIMIT) u = LIMIT;
        if (u < -LIMIT) u = -LIMIT;
        h[o] = g / (1.f + expf(-g)) * u;
    }
    for (int o = 0; o < H; o++) {
        double a = 0;
        for (int i = 0; i < F; i++) a += (double)weight(s.d, s.ds, F, o, i) * h[i];
        y[o] = (float)a;
    }
}
static double rel(const float *a, const float *b, int n) {
    double num = 0, den = 0;
    for (int i = 0; i < n; i++) { double d = (double)a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
    return den > 0 ? sqrt(num / den) : sqrt(num);
}

/* ---- one run: the same steps, every device row kept ---- */
typedef struct {
    float *rows;                   /* every assignment's device row, in step order */
    uint8_t *taken;
    size_t n;
    double worst;
    VktRawStats rs;
    unsigned long long streamed;
} Run;
static const int g_rows[5] = {96, 64, 80, 48, 96};
/* K distinct experts a row, skewed: a few experts get a GEMM's rows, most a GEMV's, some stay with the CPU */
static void route(int S, int *idx) {
    for (int s = 0; s < S; s++)
        for (int k = 0; k < K; k++) {
            int e, dup;
            do {
                e = (int)((rnd() % E) * (rnd() % E) / E);
                dup = 0;
                for (int j = 0; j < k; j++) dup |= idx[s * K + j] == e;
            } while (dup);
            idx[s * K + k] = e;
        }
}
static void run(const char *name, const char *mode, int fail_eid, Run *r) {
    size_t total = 0, at = 0;
    for (int t = 0; t < STEPS; t++) total += (size_t)g_rows[t] * K * L;
    memset(r, 0, sizeof *r);
    r->rows = calloc(total * H, sizeof(float)); r->taken = calloc(total, 1); r->n = total;
    if (mode) setenv("COLI_VK_VRAMIO", mode, 1);
    else unsetenv("COLI_VK_VRAMIO");
    g_fail_eid = fail_eid;
    rng = 4242;                        /* the same routing and rows every run */
    VktFmt f = {VKT_SRC_MXFP4_E8M0, GS};
    char gb[64];
    snprintf(gb, sizeof gb, "%.12f", 12.5 * (double)vkt_expert_bytes(H, F, f, f) / 1073741824.0);
    setenv("COLI_VK_TIER_GB", gb, 1);
    VktConfig vc = {.engine = "raw", .layers = L, .experts = E, .hidden = H, .inter = F, .topk = K, .gate_up = f,
                    .down = f, .act = VKT_ACT_SWIGLU, .act_limit = LIMIT, .max_rows = 1 << 20, .load = load_cb,
                    .release = release_cb, .raw_slot = g_slot, .raw_plan = plan_cb};
    uint32_t hist[L][E], *heat[L];
    for (int l = 0; l < L; l++) {
        heat[l] = hist[l];
        for (int e = 0; e < E; e++) hist[l][e] = e < 2 ? 100 - (uint32_t)e : 0;
    }
    const int on = vkt_init(&vc, heat);
    CHECK(on, "%s: the tier did not start", name);
    if (on) {
        int pl[L * E], pe[L * E];
        const int np = vkt_plan(pl, pe, L * E);
        for (int i = 0; i < np; i++) { VktExpertSrc s = src_of(pl[i], pe[i]); vkt_put(pl[i], pe[i], &s); }
        vkt_put_done();
        for (int t = 0; t < STEPS; t++)
            for (int l = 0; l < L; l++) {
                const int S = g_rows[t];
                int *idx = malloc(sizeof(int) * (size_t)S * K);
                float *x = malloc(sizeof(float) * (size_t)S * H), *y = malloc(sizeof(float) * H);
                uint8_t *taken = malloc((size_t)S * K), *res = malloc((size_t)S * K);
                const float **dev = malloc(sizeof(*dev) * (size_t)S * K);
                route(S, idx);
                for (int i = 0; i < S * H; i++) x[i] = (float)((int)(rnd() % 2001) - 1000) / 1000.0f;
                for (int i = 0; i < S * K; i++) res[i] = (uint8_t)vkt_resident(l, idx[i]);
                vkt_begin_forward();
                if (t >= 2) vkt_stream_prefetch(l, S);   /* slots filled ahead, from the routing before */
                const int n = vkt_issue(l, x, S, K, idx, taken);
                const int joined = n ? vkt_join(dev) : 1;
                CHECK(joined, "%s: join failed", name);
                for (int i = 0; joined && i < S * K; i++) {
                    if (taken[i]) {
                        memcpy(r->rows + (at + (size_t)i) * H, dev[i], sizeof(float) * H);
                        r->taken[at + (size_t)i] = 1;
                        r->streamed += !res[i];
                        if (REF) {
                            expert_ref(l, idx[i], x + (size_t)(i / K) * H, y);
                            const double d = rel(dev[i], y, H);
                            if (!(d <= r->worst)) r->worst = d;
                        }
                    }
                }
                at += (size_t)S * K;
                free(idx); free(x); free(y); free(taken); free(res); free(dev);
            }
        vkt_raw_stats(&r->rs);
        vkt_report("test", 0, 0);
        vkt_shutdown();
    }
    printf("  %-7s %llu streamed rows, %llu experts read into the device's memory (%.1f MB, %.2f GB/s), %llu through "
           "RAM, worst %.2e\n", name, r->streamed, r->rs.experts, (double)r->rs.bytes / 1e6,
           r->rs.ms > 0 ? (double)r->rs.bytes / r->rs.ms / 1e6 : 0.0, r->rs.fallbacks, r->worst);
}
static void same(const char *name, const Run *a, const Run *b) {
    size_t rows = 0, off = 0;
    int taken = !memcmp(a->taken, b->taken, a->n);
    for (size_t i = 0; taken && i < a->n; i++)
        if (a->taken[i]) { rows++; off += memcmp(a->rows + i * H, b->rows + i * H, sizeof(float) * H) != 0; }
    CHECK(taken, "%s: the device took other pairs than with the ordinary slots", name);
    CHECK(!off, "%s: %zu of %zu device rows differ from the ordinary slots'", name, off, rows);
    if (taken && !off) printf("  %-7s %zu device rows = the ordinary slots', bit for bit\n", name, rows);
}

int main(int argc, char **argv) {
    char buf[1024], path[1200];
    const char *spv = argc > 1 ? argv[1] : coli_vk_shader_path(buf, sizeof buf), *dir = argc > 2 ? argv[2] : ".";
    int code = 0;
    image_make();
    snprintf(path, sizeof path, "%s/test_vk_raw.%d.bin", dir, (int)getpid());
    int wfd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (wfd < 0 || write(wfd, g_img, g_size) != (ssize_t)g_size || fsync(wfd) != 0) {
        printf("FAIL: cannot write %s\n", path);
        code = 1;
    }
    if (wfd >= 0) close(wfd);
    if (!code && (g_fd = open(path, O_RDONLY | O_DIRECT)) < 0) {
        printf("raw slots: no direct I/O in %s: skipped\n", dir);
    } else if (!code) {
        /* the device exports its memory only when asked before it is made (backend_vulkan.c) */
        setenv("COLI_VK_VRAMIO", "copy", 1);
        if (!coli_vk_init(spv) || !coli_vk_available()) {
            printf("raw slots: no Vulkan device (shaders %s): skipped\n", spv);
        } else {
            Run off, copy, dev, failed;
            VktRawPlan p;
            g_bad_fd = dup(g_fd); close(g_bad_fd);
            for (int l = 0; l < L; l++)
                for (int e = 0; e < E; e++)
                    if (plan_cb(NULL, l, e, &p)) {
                        const VktRawRead *last = &p.read[p.nread - 1];
                        if (last->at + last->len > g_slot) g_slot = (size_t)(last->at + last->len);
                    }
            setenv("COLI_VK_TIER_RESERVE_GB", "0", 1);
            setenv("COLI_VK_TIER_HOST", "0", 1);
            setenv("COLI_VK_TIER_SYNC", "1", 1);
            setenv("COLI_VK_TIER_RATE", "0", 1);            /* no promotions: the resident set stays the warm one */
            setenv("COLI_VK_TIER_FILL", "0", 1);            /* the history's experts warm, the rest cold */
            setenv("COLI_VK_TIER_STREAM_SLOTS", "8", 1);
            setenv("COLI_VK_TIER_STREAM_ROWS", "3", 1);
            setenv("COLI_VK_TIER_STREAM_HALF", "40", 1);    /* several sub-batches a step, experts in parts */
            printf("raw slots (%d layers of %d experts, %d x %d, %.1f MiB in %s):\n", L, E, H, F,
                   (double)g_size / 1048576.0, path);
            run("off", NULL, -1, &off);
            run("copy", "copy", -1, &copy);
            CHECK(off.streamed > 0, "off: nothing streamed");
            CHECK(off.worst < 2e-3, "off: device rows off the reference (%.3g)", off.worst);
            CHECK(!off.rs.experts && !off.rs.fallbacks, "off: raw slots without the switch");
            /* a device that exports none of its memory keeps the ordinary slots: nothing raw to check there */
            const int raw = copy.rs.experts || copy.rs.fallbacks;
            if (!raw) printf("  copy    this device exports none of its memory: the ordinary slots ran\n");
            CHECK(!raw || copy.rs.experts > 0, "copy: no expert took its plan's reads");
            CHECK(!raw || copy.rs.fallbacks > 0, "copy: no expert went through RAM (no plan, rows off a word)");
            same("copy", &off, &copy);
            if (access("/dev/vramio", R_OK | W_OK) == 0) {
                run("vramio", "1", -1, &dev);
                /* the module takes memory a drive reaches peer to peer (an AMD card's VRAM), no other */
                if (!dev.rs.experts && !dev.rs.fallbacks)
                    printf("  vramio  the module did not take this device's memory: the ordinary slots ran\n");
                else CHECK(dev.rs.experts > 0, "vramio: no expert was read into the device's memory");
                same("vramio", &off, &dev);
                free(dev.rows); free(dev.taken);
            } else printf("  vramio  no /dev/vramio: not run\n");
            run("failed", "copy", 7, &failed);
            CHECK(!raw || failed.rs.fallbacks > copy.rs.fallbacks, "failed: the failed read sent no expert through RAM");
            same("failed", &off, &failed);
            free(off.rows); free(off.taken); free(copy.rows); free(copy.taken);
            free(failed.rows); free(failed.taken);
            coli_vk_shutdown();
            printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
            code = fails != 0;
        }
    }
    if (g_fd >= 0) close(g_fd);
    unlink(path);
    free(g_img);
    return code;
}

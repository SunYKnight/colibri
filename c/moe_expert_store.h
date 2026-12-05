/* moe_expert_store.h — a MoE engine's routed experts, streamed from the checkpoint into RAM.
 *
 * A model whose experts do not fit in RAM spends most of a token reading them, and that machinery does not depend
 * on what an expert computes: an expert cache per layer (slots, victims by decayed routing count or by age), the
 * reads that fill it (aligned O_DIRECT preads several at a time, a pool of reader threads whose queue a routed
 * expert's read goes to the front of, lazy reads that wait behind the device tier's), the guesses read ahead of
 * their route, the replicas the reads are split over (COLI_MODEL_MIRROR), the host RAM the slots may take (the RAM
 * guard and decode's extra slots), the device tier's reads straight from a drive (COLI_VK_VRAMIO) and the turn's I/O
 * counts. DeepSeek V4.1 (deepseek_v41.c) and ERNIE 5.5 (ernie55.c) share it.
 *
 * What the engine supplies (MesStore's first fields, then mes_init):
 *   - its layers: n_layers caches, of which the first n_main are the main stack's (their routes count for the
 *     heat, the hit map, the RAM guard and decode's slots; the others are a draft head's, which routes over an
 *     expert set of its own); n_experts and topk of a main layer; part_bytes, the bytes each of a main layer's
 *     slot parts takes, and for every cache its own (mes_cache_init)
 *   - locate: the tensors of one expert, each with the part of the slot it lands in, the bytes that part holds,
 *     and whether it is read through a buffer and converted (convert) or published another way (publish)
 *   - optional hooks: stamp (what a slot holds besides its bytes), the device tier's view of a layer's experts
 *     (ram_first, ram_gave, elsewhere, device_reads) and the engine's profile of a wait (wait_begin, wait_end)
 * The engine then asks for slots (mes_slot, mes_slots: hits, then the misses read as one batch or queued, with
 * mes_wait, mes_prefetch_wait and mes_landed for the queued ones), guesses (mes_prefetch), a read-ahead plan
 * (mes_plan_*), and the RAM guard before a forward (mes_cap_give, mes_decode_step).
 *
 * Environment: the store reads <env>_NAME, env being the engine's prefix ("V41" for DeepSeek V4.1, "E55" for
 * ERNIE 5.5): READ_DEPTH (8 tensors in flight), DIRECT (1: O_DIRECT), ASYNC (1: the reader pool), LAZY_READERS
 * (10), LAZY_PIECE (1024 KiB), LAZY_BACKLOG (128 experts), LOOKAHEAD_DEPTH (0, at most MES_LOOK_DEEP), CACHE_LFU
 * (1), HEAT_HALFLIFE (65536 routes), HUGEPAGES (0), CAP_DECODE (0), RAM_FREE_GB (0); and the shared COLI_MODEL_MIRROR
 * (SNAP_MIRROR), COLI_DISK_WEIGHTS, RAM_GB and COLI_VK_VRAMIO.
 *
 * Header-only, as the engines' other shared parts: an engine is one translation unit, and its hooks are calls a
 * compiler sees through. */
#ifndef MOE_EXPERT_STORE_H
#define MOE_EXPERT_STORE_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <errno.h>
#include <time.h>
#include <pthread.h>
#if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
#include <unistd.h>
#include <sys/mman.h>
#include <sys/select.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include "compat.h"
#include "st.h"

#define MES_PARTS 6                    /* an expert's tensors: three matrices and their scales */
#define MES_MATS 3                     /* its matrices */
#define MES_MIR_REPS (1 + ST_MAX_MIR)  /* the primary and its replicas */
#define MES_LOOK_DEEP 4                /* the most layers a guess is made ahead of its route */
#define MES_STEP_MAX 64                /* experts one call of mes_slots or mes_prefetch takes */

/* One routed expert resident in a cache slot. A part's tensor sits at an arbitrary file offset, and the O_DIRECT
 * read starts at the enclosing block boundary (st_read_range_rep takes the slack behind the destination for this),
 * so a part's bytes begin some way into its window (base) and part[] is republished once the read lands. */
typedef struct {
    int eid;                    /* the expert held, -1: none, or its read still landing */
    uint8_t *part[MES_PARTS];   /* each part's payload, as the engine's math reads it */
    uint8_t *base[MES_PARTS];   /* the window each part was carved from */
    uint64_t used;              /* the store's clock when last routed or reserved */
    int form[MES_MATS];         /* the engine's: each matrix's form as held (stamp), -1 when empty */
    uint8_t *aux;               /* the engine's: the expert in another form (the device's), freed with the slot */
    /* A guess in flight: pf_eid is the expert, pf_pend its outstanding tensors. While pf_pend > 0 the slot has
     * eid -1 and is neither victim nor hit; the demand path finds it by pf_eid and waits. */
    int pf_eid, pf_pend;
    int pf_fresh;               /* holds a guessed expert nobody has routed to yet */
    int pf_depth;               /* layers ahead of its route the guess was read (LOOKAHEAD_DEPTH) */
    int sa;                     /* a read-ahead plan holds it (1 reserved, 2 with its user) */
    int pf_lazy;                /* its read waits behind the device tier's reads into the device's memory */
} MesSlot;

/* One layer's slots. cap: in use now. base and top: a prompt's and decode's (CAP_DECODE; both cap without it).
 * routed: the clock when the layer last routed, which the slots read for its next route are newer than. bytes:
 * what each part's window holds. */
typedef struct {
    MesSlot *slot;
    int n, cap, base, top;
    uint64_t routed;
    int64_t bytes[MES_PARTS];
} MesCache;

/* One tensor still to read: which tensor, the slot and part it lands in, and the replica that answers for it. */
typedef struct {
    const st_tensor *t;
    MesSlot *slot;
    int part;
    int rep;
    int64_t cap;     /* the bytes the part's window was sized for: a tensor declaring more is refused */
    int exact;       /* the tensor must declare cap exactly */
    int conv;        /* read into a buffer of the reader's and handed to convert, which fills the slot */
    int whole;       /* a lazy read takes it in one piece */
    int tag;         /* the engine's, for its hooks */
} MesRead;

typedef struct {
    MesRead rd;
    int *pend;       /* tensors outstanding for this expert; 0 = resident */
    MesSlot *slot;
    int eid;
} MesJob;

/* A read-ahead plan's states, by expert. */
enum { MES_SA_NONE = 0, MES_SA_WANT, MES_SA_HELD, MES_SA_USER, MES_SA_DONE, MES_SA_SEEN = 16 };
#define MES_SA_SPARE 8   /* a layer's slots a plan leaves alone: an expert read outside it finds a victim */

typedef struct {
    int layer;       /* the layer a plan is live for, -1 none */
    int n, next;     /* want[0..n): its experts in the order they are read; no MES_SA_WANT entry before next */
    int held;        /* slots the plan holds now */
    int *want;       /* [n_experts] */
    uint8_t *st;     /* [n_experts], by expert: MES_SA_* */
} MesPlan;

/* What a guess became, by the depth that issued it: issued, used, still in flight when routed, and guesses left
 * unread because the layer's cache had no slot for them. */
enum { MES_PF_ISSUED, MES_PF_USED, MES_PF_WAITED, MES_PF_NOSLOT, MES_PF_N };

typedef struct MesStore {
    /* ---- the engine's description, set before mes_init ---- */
    const char *env;            /* the prefix of the store's environment variables */
    const char *tag;            /* the prefix of its log lines */
    shards *S;
    int n_layers, n_main, n_experts, topk;
    int64_t part_bytes[MES_PARTS];
    void *ctx;                  /* every hook's first argument */
    /* out[] gets the expert's tensors, part, cap, exact, conv, whole and tag set; returns how many. must = 0: 0
     * for an expert with a tensor missing, else the engine stops (st_die_missing) */
    int (*locate)(void *ctx, int layer, int eid, MesRead *out, int must);
    void (*convert)(void *ctx, const MesRead *r, const uint8_t *raw);
    void (*publish)(void *ctx, const MesRead *r);   /* NULL: a part's payload is its window at the tensor's pad */
    void (*stamp)(void *ctx, int layer, MesSlot *s);
    int (*ram_first)(void *ctx, int layer, int eid);    /* the device holds it: its RAM copy goes first */
    void (*ram_gave)(void *ctx);
    int (*elsewhere)(void *ctx, int layer, int eid);    /* the device computes it: no guess reads it */
    int (*device_reads)(void *ctx);                     /* reads into the device's memory are out */
    int (*wait_begin)(void *ctx);
    void (*wait_end)(void *ctx, int was);
    /* ---- settings (mes_init) ---- */
    int depth, direct, async, lazy_readers, lazy_backlog, look_depth, lfu, halflife, hugepages, cap_decode;
    int64_t lazy_piece;
    double ram_free;
    /* ---- the caches and their counts ---- */
    MesCache *cache;            /* [n_layers] */
    uint64_t clock, hits, miss, expert_bytes;
    double t_disk;              /* seconds the engine waited for a read */
    uint8_t **ehit;             /* [n_main][n_experts]: routed since the hit map was last read */
    pthread_mutex_t ehit_mx;
    uint32_t **heat;            /* [n_main][n_experts], decayed routing counts */
    uint64_t heat_routes;
    int cap_due;                /* no decode step since the last prompt forward: decode's slots may grow */
    /* ---- the replicas ---- */
    int mirror, nrep, cut[MES_MIR_REPS], epl;
    uint64_t mir_bytes[MES_MIR_REPS], mir_nread[MES_MIR_REPS];
    /* ---- the reader pool ---- */
    MesJob *rq, *lq;
    int rq_cap, rq_live, rq_run, lq_run, lq_poll, lq_urgent;
    uint64_t rq_head, rq_tail, lq_head, lq_tail;
    pthread_mutex_t mx;
    pthread_cond_t work, done;
    /* ---- what the turn's stats lines count ---- */
    uint64_t pf_issued, pf_used, pf_waited, pf_depth[MES_LOOK_DEEP + 1][MES_PF_N];
    uint64_t lz_issued, lz_skipped, lz_urged, keep_asked, keep_kept;
    MesPlan plan;
#ifdef MES_VRAMIO
    struct {
        uint8_t ok[MES_MIR_REPS][512];   /* replica, shard: a direct read of it goes to the drive */
        int drive[MES_MIR_REPS];         /* replica: its drive, for the tier's reader threads */
        size_t slot;                     /* the bytes the largest expert's reads take in a slot */
    } raw;
#endif
} MesStore;

/* ------------------------------------------------------------------ basics -- */

static double mes_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void *mes_alloc(size_t bytes, const char *what) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) { fprintf(stderr, "OOM allocating %s (%zu bytes)\n", what, bytes); exit(1); }
    return p;
}

static void *mes_zalloc(size_t count, size_t size, const char *what) {
    void *p = calloc(count ? count : 1, size ? size : 1);
    if (!p) { fprintf(stderr, "OOM allocating %s (%zu x %zu bytes)\n", what, count, size); exit(1); }
    return p;
}

static const char *mes_getenv(const MesStore *st, const char *name) {
    char key[64];
    snprintf(key, sizeof key, "%s_%s", st->env, name);
    return getenv(key);
}

static int mes_wait_begin(MesStore *st) { return st->wait_begin ? st->wait_begin(st->ctx) : 0; }
static void mes_wait_end(MesStore *st, int was) { if (st->wait_end) st->wait_end(st->ctx, was); }

/* The bytes one of a main layer's slots takes. */
static size_t mes_slot_bytes(const MesStore *st) {
    size_t bytes = 0;
    for (int part = 0; part < MES_PARTS; part++) bytes += (size_t)st->part_bytes[part];
    return bytes;
}

static size_t mes_cache_slot_bytes(const MesCache *cache) {
    size_t bytes = 0;
    for (int part = 0; part < MES_PARTS; part++) bytes += (size_t)cache->bytes[part];
    return bytes;
}

/* The settings, the locks and the empty state; the caches array, zeroed (mes_cache_init fills a layer's). */
static void mes_init(MesStore *st) {
    const char *e;
    e = mes_getenv(st, "READ_DEPTH");
    /* One tensor at a time leaves most of the device on the floor: on DeepSeek V4.1 Flash 88.5 GB of expert reads
     * landed at 2.40 GB/s one by one, and the same blocks went at 12.6 GB/s with four readers (c/iobench.c). */
    st->depth = e ? atoi(e) : 8;
    if (st->depth < 1) st->depth = 1;
    /* O_DIRECT: an expert is read once and dropped from the page cache after (drop=1, POSIX_FADV_DONTNEED), so a
     * buffered read pays for its bytes twice to leave the cache as cold as it was. 0 is the A/B's other arm. */
    e = mes_getenv(st, "DIRECT");
    st->direct = (e ? atoi(e) : 1) != 0;
    e = mes_getenv(st, "ASYNC");
    st->async = (e ? atoi(e) : 1) != 0;
    e = mes_getenv(st, "LAZY_READERS");
    st->lazy_readers = e && atoi(e) > 0 ? atoi(e) : 10;
    e = mes_getenv(st, "LAZY_PIECE");
    const int64_t kib = e && atoi(e) > 0 ? atoi(e) : 1024;
    st->lazy_piece = ((kib << 10) + ST_DIRECT_ALIGN - 1) / ST_DIRECT_ALIGN * ST_DIRECT_ALIGN;
    e = mes_getenv(st, "LAZY_BACKLOG");
    st->lazy_backlog = e && atoi(e) > 0 ? atoi(e) : 128;
    e = mes_getenv(st, "LOOKAHEAD_DEPTH");
    st->look_depth = e ? atoi(e) : 0;
    if (st->look_depth < 0) st->look_depth = 0;
    if (st->look_depth > MES_LOOK_DEEP) st->look_depth = MES_LOOK_DEEP;
    e = mes_getenv(st, "CACHE_LFU");
    st->lfu = e ? (atoi(e) != 0) : 1;
    e = mes_getenv(st, "HEAT_HALFLIFE");
    st->halflife = e ? atoi(e) : 65536;
    if (st->halflife < 1024) st->halflife = 1024;
    e = mes_getenv(st, "HUGEPAGES");
    st->hugepages = e ? atoi(e) : 0;
    e = mes_getenv(st, "CAP_DECODE");
    st->cap_decode = e ? atoi(e) : 0;
    e = mes_getenv(st, "RAM_FREE_GB");
    st->ram_free = e && atof(e) > 0 ? atof(e) * 1073741824.0 : 0;
    pthread_mutex_init(&st->mx, NULL);
    pthread_mutex_init(&st->ehit_mx, NULL);
    pthread_cond_init(&st->work, NULL);
    pthread_cond_init(&st->done, NULL);
    st->cache = mes_zalloc((size_t)(st->n_layers > 0 ? st->n_layers : 1), sizeof(MesCache), "expert caches");
    st->plan.layer = -1;
    st->cap_due = 1;
    st->nrep = 1;
    st->cut[0] = 256;
    st->epl = 384;
}

/* ------------------------------------------------- which drive answers ------
 * COLI_MODEL_MIRROR=<dir>[;<dir>...] registers read-only copies of the checkpoint on other drives. st_mirror_add
 * accepts a copy only when its size and safetensors header are byte-identical to the primary's, so every data
 * offset matches by construction and each expert can be served by any replica; a shard a partial mirror does not
 * carry stays on the primary. The split between replicas follows COLI_DISK_WEIGHTS, or is measured at startup with
 * the store's own access pattern. Two independent drives answer in parallel; one drive split two ways answers no
 * faster than itself, which is why the split is a measurement and not an assumption. */

/* Replica of one expert. Deterministic: the hash depends on nothing but the expert's identity, so the same expert
 * always lands on the same drive and a drive never caches a copy the next read will not ask it for. Over the FLAT
 * index (deepseek_v4.c records why: an XOR of layer and eid clustered the dozen experts a decode step touches onto
 * one replica; the golden-ratio multiply inherits the uniformity of the flat index). A draft head's layer hashes
 * by its own index, as its engine numbers it. */
static inline int mes_route(const MesStore *st, int layer, int eid) {
    if (!st->mirror) return 0;
    const int at = layer < st->n_main ? layer : layer - st->n_main;
    uint32_t h = (uint32_t)(at * st->epl + eid) * 2654435761u;
    int hv = (int)((h >> 16) & 255), r = 0;
    while (hv >= st->cut[r]) r++;   /* cut[nrep-1]==256 terminates the scan */
    return r;
}

/* One replica's read bandwidth, with the reader's pattern (the depth, the O_DIRECT twin when there is one) over
 * MES_MIR_PROBE_BLOCKS blocks spread across the largest shard it carries. It only weights a split: read through
 * the page cache it would weigh the cache instead of the drive. */
#define MES_MIR_PROBE_BYTES (19 << 20)
#define MES_MIR_PROBE_BLOCKS 8

static double mes_mirror_probe(shards *S, int rep) {
    int big = -1;
    int64_t bsz = 0;
    for (int i = 0; i < S->nfd; i++) {
        int fd = st_fd_rep(S, S->fds[i], rep);
        if (fd < 0) continue;
        int64_t sz = lseek(fd, 0, SEEK_END);
        if (sz > bsz) { bsz = sz; big = i; }
    }
    const int64_t blk = MES_MIR_PROBE_BYTES;
    if (big < 0 || bsz < blk * (MES_MIR_PROBE_BLOCKS + 1)) return 0;
    int dfd = st_direct_fd_rep(S, S->fds[big], rep);
    int fd = dfd >= 0 ? dfd : st_fd_rep(S, S->fds[big], rep);
    if (fd < 0) return 0;
    double t0 = mes_now();
    int64_t total = 0;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:total)
#endif
    for (int i = 0; i < MES_MIR_PROBE_BLOCKS; i++) {
        void *buf = NULL;
        if (posix_memalign(&buf, ST_DIRECT_ALIGN, (size_t)blk) != 0) continue;
        int64_t off = (((bsz - blk) / MES_MIR_PROBE_BLOCKS) * i) & ~(int64_t)(4096 - 1);
        ssize_t r = pread(fd, buf, (size_t)blk, off);
        if (r > 0) total += r;
        compat_aligned_free(buf);
    }
    double dt = mes_now() - t0;
    return (dt > 0 && total > 0) ? (double)total / 1e9 / dt : 0;
}

/* Register the replicas and derive the split. After the shard index is open and before the first expert read, so
 * nothing is cached from the primary by the time the split exists. */
static void mes_mirror_setup(MesStore *st, const char *model_dir) {
    shards *S = st->S;
    if (st->n_experts > 0) st->epl = st->n_experts;
    const char *dirs = getenv("COLI_MODEL_MIRROR");
    if (!dirs || !*dirs) dirs = getenv("SNAP_MIRROR");
    if (!dirs || !*dirs) return;
    st_mirror_reset(S);
    int nrep = 1;
    char buf[4096];
    snprintf(buf, sizeof(buf), "%s", dirs);
    for (char *p = buf; p && *p; ) {
        char *sep = p;
        while (*sep && *sep != ';' && *sep != ',') sep++;
        int last = (*sep == 0);
        *sep = 0;
        while (*p == ' ') p++;
        size_t len = strlen(p);
        while (len > 0 && p[len - 1] == ' ') p[--len] = 0;
        if (*p) {
            if (model_dir && !strcmp(model_dir, p))
                fprintf(stderr, "[MIRROR] %s equals the model dir — ignored\n", p);
            else if (nrep >= MES_MIR_REPS)
                fprintf(stderr, "[MIRROR] %s: too many mirrors (max %d) — ignored\n", p, ST_MAX_MIR);
            else {
                int nf = st_mirror_add(S, p);
                if (nf <= 0)
                    fprintf(stderr, "[MIRROR] %s: no usable shard (missing or divergent "
                                    "copy) — skipped\n", p);
                else {
                    fprintf(stderr, "[MIRROR] %s: %d/%d shards (replica %d)\n",
                            p, nf, S->nfd, nrep);
                    nrep++;
                }
            }
        }
        p = last ? NULL : sep + 1;
    }
    if (nrep < 2) {
        fprintf(stderr, "[MIRROR] no usable mirror — reading the primary drive only\n");
        return;
    }
    st->mirror = 1; st->nrep = nrep;
    double weight[MES_MIR_REPS];
    int have = 0;
    const char *spec = getenv("COLI_DISK_WEIGHTS");
    const char *how = "COLI_DISK_WEIGHTS";
    if (spec && *spec) {
        char wb[256];
        snprintf(wb, sizeof(wb), "%s", spec);
        int n = 0, bad = 0;
        for (char *tok = strtok(wb, ", "); tok; tok = strtok(NULL, ", ")) {
            double v = atof(tok);
            if (v <= 0 || n >= MES_MIR_REPS) { bad = 1; break; }
            weight[n++] = v;
        }
        if (!bad && n == nrep) have = 1;
        else
            fprintf(stderr, "[MIRROR] invalid COLI_DISK_WEIGHTS '%s' (want %d positive "
                            "comma-separated weights, e.g. 9,3) — probing instead\n", spec, nrep);
    }
    if (!have) {
        how = "measured";
        have = 1;
        for (int r = 0; r < nrep; r++) {
            weight[r] = mes_mirror_probe(S, r);
            if (weight[r] <= 0) have = 0;
        }
        if (have) {
            fprintf(stderr, "[MIRROR] probe:");
            for (int r = 0; r < nrep; r++)
                fprintf(stderr, "%s %s %.2f GB/s", r ? " |" : "",
                        r ? "mirror" : "primary", weight[r]);
            fprintf(stderr, "\n");
        } else {
            for (int r = 0; r < nrep; r++) weight[r] = 1;
            how = "fallback 1:1 (probe failed)";
        }
    }
    double sum = 0;
    for (int r = 0; r < nrep; r++) sum += weight[r];
    int acc = 0;
    double cum = 0;
    for (int r = 0; r < nrep; r++) {
        cum += weight[r];
        int cut = (int)(256.0 * cum / sum + 0.5);
        if (cut <= acc) cut = acc + 1;
        if (cut > 256) cut = 256;
        st->cut[r] = cut;
        acc = cut;
    }
    fprintf(stderr, "[MIRROR] %d replicas, split %s:", nrep, how);
    for (int r = 0; r < nrep; r++) {
        int share = (r ? st->cut[r] : st->cut[0]) - (r ? st->cut[r - 1] : 0);
        fprintf(stderr, " %s %d%%", r ? "mirror" : "primary", (share * 100 + 128) / 256);
    }
    fprintf(stderr, "\n");
}

/* The per-drive line ENVIRONMENT.md documents ("Per-drive byte counts are reported in a MIRROR: stats line"), in
 * the shape colibri.c prints. Counters are cumulative; the values from before a turn report that turn. On stderr,
 * because stdout carries the serve protocol. */
static void mes_mirror_report(const MesStore *st, const uint64_t *bytes0, const uint64_t *reads0) {
    if (!st->mirror) return;
    double per[MES_MIR_REPS], total = 0;
    for (int r = 0; r < st->nrep; r++) {
        uint64_t bytes = st->mir_bytes[r] - (bytes0 ? bytes0[r] : 0);
        per[r] = (double)bytes / 1e9;
        total += per[r];
    }
    fprintf(stderr, "MIRROR: primary %.2f GB (%llu reads)", per[0],
            (unsigned long long)(st->mir_nread[0] - (reads0 ? reads0[0] : 0)));
    for (int r = 1; r < st->nrep; r++)
        fprintf(stderr, " | mirror%d %.2f GB (%llu reads)", r, per[r],
                (unsigned long long)(st->mir_nread[r] - (reads0 ? reads0[r] : 0)));
    fprintf(stderr, " — %.0f%% of expert bytes from the mirrors\n",
            total > 0 ? 100.0 * (total - per[0]) / total : 0.0);
}

/* The per-drive counters now, for a turn's mes_mirror_report. */
static void mes_mirror_mark(const MesStore *st, uint64_t *bytes0, uint64_t *reads0) {
    for (int r = 0; r < MES_MIR_REPS; r++) {
        bytes0[r] = st->mir_bytes[r];
        reads0[r] = st->mir_nread[r];
    }
}

/* -------------------------------------------------------------- the reads -- */

/* The reads that make up one expert. Naming them into a list instead of reading them on the spot is what lets a
 * layer's misses go to the device together rather than one behind another; the tensors are resolved here, once a
 * miss, so the read itself is a pread through the chosen replica's fd. */
static int mes_read_list(MesStore *st, int layer, int eid, MesSlot *s, MesRead *out) {
    const int n = st->locate(st->ctx, layer, eid, out, 1), rep = mes_route(st, layer, eid);
    for (int i = 0; i < n; i++) { out[i].slot = s; out[i].rep = rep; }
    return n;
}

/* A window is sized from the engine's description, so a container whose tensor declares more than that must not
 * be read into it: the refusal st_read_raw_cap makes when a read goes by name. */
static void mes_reads_check(const MesRead *list, int total) {
    for (int i = 0; i < total; i++) {
        const int64_t cap = list[i].cap, bytes = list[i].t->nbytes;
        if (bytes < 0 || bytes > cap || (list[i].exact && bytes != cap)) {
            fprintf(stderr, "%s: expert tensor declares %lld bytes, the slot holds %lld — "
                            "refusing (untrusted container)\n", list[i].t->name, (long long)bytes, (long long)cap);
            exit(1);
        }
    }
}

static void mes_count_read(MesStore *st, const MesRead *r) {
    /* Which drive actually answered: a partial mirror leaves shards on the primary. */
    const int rep = st_fd_rep(st->S, r->t->fd, r->rep) < 0 ? 0 : r->rep;
    __atomic_fetch_add(&st->mir_bytes[rep], (uint64_t)r->t->nbytes, __ATOMIC_RELAXED);
    __atomic_fetch_add(&st->mir_nread[rep], 1, __ATOMIC_RELAXED);
}

/* One tensor into its slot's window; returns the bytes read. The reader threads call it too. */
static uint64_t mes_read_one(MesStore *st, const MesRead *r) {
    int64_t pad = r->t->off % ST_DIRECT_ALIGN;
    if (r->conv) {
        /* a part the slot holds in another form: read into a buffer of this thread's, then converted */
        static __thread uint8_t *raw;
        static __thread int64_t raw_n;
        const int64_t need = r->t->nbytes + 2 * ST_DIRECT_ALIGN;
        if (raw_n < need) {
            compat_aligned_free(raw); raw = NULL; raw_n = 0;
            if (posix_memalign((void **)&raw, ST_DIRECT_ALIGN, (size_t)need)) {
                fprintf(stderr, "OOM reading an expert to convert\n"); exit(1); }
            raw_n = need;
        }
        st_read_range_rep(st->S, r->t->fd, r->rep, r->t->off, r->t->nbytes, raw + pad,
                          r->t->nbytes, 1, st->direct, "pread expert");
        st->convert(st->ctx, r, raw + pad);
    } else {
        /* the payload pointer carries the slack st_read_range_rep needs to read from the enclosing block
         * boundary, so an O_DIRECT transfer lands the data where the slot wants it and nothing is copied */
        st_read_range_rep(st->S, r->t->fd, r->rep, r->t->off, r->t->nbytes,
                          r->slot->base[r->part] + pad, r->t->nbytes, 1, st->direct, "pread expert");
    }
    mes_count_read(st, r);
    return (uint64_t)r->t->nbytes;
}

/* A landed tensor's payload pointer. A slot that advertises an expert has to address that expert, and until the
 * read landed the window base was the only pointer that meant anything. */
static void mes_publish(MesStore *st, const MesRead *r) {
    if (st->publish) st->publish(st->ctx, r);
    else r->slot->part[r->part] = r->slot->base[r->part] + (r->t->off % ST_DIRECT_ALIGN);
}

/* Read n reserved experts at once. The slot ids are stamped only after every read has landed, so a slot never
 * advertises an expert it does not yet hold. */
static void mes_fetch(MesStore *st, int layer, MesSlot *const *slot, const int *eid, int n) {
    if (n <= 0) return;
    int total = 0;
    MesRead *list = mes_alloc((size_t)n * MES_PARTS * sizeof(MesRead), "expert read list");
    for (int i = 0; i < n; i++) total += mes_read_list(st, layer, eid[i], slot[i], list + total);
    mes_reads_check(list, total);
    double started = mes_now();
    const int pw = mes_wait_begin(st);
    int threads = st->depth;
    if (threads > total) threads = total;
    uint64_t bytes = 0;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(+:bytes)
#endif
    for (int i = 0; i < total; i++) bytes += mes_read_one(st, &list[i]);
    for (int i = 0; i < total; i++) mes_publish(st, &list[i]);
    __atomic_fetch_add(&st->expert_bytes, bytes, __ATOMIC_RELAXED);   /* reader threads add to it too */
    st->t_disk += mes_now() - started;
    mes_wait_end(st, pw);
    for (int i = 0; i < n; i++) {
        slot[i]->eid = eid[i];
        if (st->stamp) st->stamp(st->ctx, layer, slot[i]);
    }
    free(list);
}

/* ------------------------------------------------------- the reader pool ----
 * ASYNC: reader threads overlap expert reads with the matmuls (default 1); an O_DIRECT read takes no bandwidth
 * from them. The engine still consumes and sums experts in rank order: only the wait moves, never the arithmetic.
 *
 * Lazy reads (COLI_VK_VRAMIO_DECODE's copies into the RAM cache of experts the tier reads into the device's memory
 * for their step): a queue of its own that the readers take from only while no read into the device's memory and
 * none of the other queue is out (mes_lazy_hold), at most LAZY_READERS of them at once, so the read a step waits
 * for has the drives. One reader looks every 250 us while such reads are out. A waiter for a lazy read
 * (mes_prefetch_wait, mes_drain) lifts both bounds until it has it.
 * Measured on DeepSeek V4.1 Flash, three NVMe drives, 100 tokens after a 2.4k prompt: 3 readers and whole tensors
 * left 90 of a token's 126 copies unread (103 misses a token, 254.7 ms); 10 readers and 1 MiB pieces 9 of 77 (72
 * misses, 239.4 ms); 4 MiB pieces 259.5 ms (a read into VRAM 4.2 ms instead of 3.2). */

/* The drives have a read something waits for or will: one into the device's memory, or one of the readers'. */
static int mes_lazy_hold(MesStore *st) {
    return ((st->device_reads && st->device_reads(st->ctx)) || __atomic_load_n(&st->rq_run, __ATOMIC_RELAXED) > 0) &&
           !__atomic_load_n(&st->lq_urgent, __ATOMIC_RELAXED);
}

/* A lazy read's tensor, LAZY_PIECE at a time: a piece starts only while no read into the device's memory is out,
 * so such a read finds a drive busy with a lazy one for the time of a piece at most. The pieces end on the direct
 * reads' block grid, as the whole tensor's read does. */
static uint64_t mes_read_lazy(MesStore *st, const MesRead *r) {
    uint64_t bytes = 0;
    if (r->whole) {
        bytes = mes_read_one(st, r);
    } else {
        const int64_t pad = r->t->off % ST_DIRECT_ALIGN, piece = st->lazy_piece;
        const struct timespec nap = {0, 100000};
        for (int64_t at = 0; at < r->t->nbytes; ) {
            const int64_t room = at ? piece : piece - pad;
            const int64_t len = r->t->nbytes - at < room ? r->t->nbytes - at : room;
            while (mes_lazy_hold(st)) nanosleep(&nap, NULL);
            st_read_range_rep(st->S, r->t->fd, r->rep, r->t->off + at, len, r->slot->base[r->part] + pad + at, len, 1,
                              st->direct, "pread expert");
            at += len;
        }
        mes_count_read(st, r);
        bytes = (uint64_t)r->t->nbytes;
    }
    return bytes;
}

/* The queue's lock held: 1 = a job is in *job (*lazy: from the lazy queue, counted in lq_run). */
static int mes_reader_take(MesStore *st, MesJob *job, int *lazy) {
    int have = 0;
    *lazy = 0;
    if (st->rq_head != st->rq_tail) {
        *job = st->rq[st->rq_head++ % (uint64_t)st->rq_cap];
        __atomic_add_fetch(&st->rq_run, 1, __ATOMIC_RELAXED);
        have = 1;
    } else if (st->lq_head != st->lq_tail &&
               (st->lq_urgent || (st->lq_run < st->lazy_readers && !mes_lazy_hold(st)))) {
        *job = st->lq[st->lq_head++ % (uint64_t)st->rq_cap];
        st->lq_run++;
        *lazy = have = 1;
        if (st->lq_head != st->lq_tail) pthread_cond_signal(&st->work);   /* the next reader looks for itself */
    }
    return have;
}

static void *mes_reader_main(void *arg) {
    MesStore *st = arg;
    for (;;) {
        MesJob job;
        int lazy;
        pthread_mutex_lock(&st->mx);
        while (!mes_reader_take(st, &job, &lazy)) {
            if (st->lq_head != st->lq_tail && !st->lq_poll) {
                struct timespec ts;
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_nsec += 250000;
                if (ts.tv_nsec >= 1000000000) { ts.tv_sec++; ts.tv_nsec -= 1000000000; }
                st->lq_poll = 1;
                pthread_cond_timedwait(&st->work, &st->mx, &ts);
                st->lq_poll = 0;
            } else {
                pthread_cond_wait(&st->work, &st->mx);
            }
        }
        pthread_mutex_unlock(&st->mx);

        uint64_t bytes = lazy ? mes_read_lazy(st, &job.rd) : mes_read_one(st, &job.rd);
        __atomic_fetch_add(&st->expert_bytes, bytes, __ATOMIC_RELAXED);
        /* Safe to publish per tensor: the consumer reads a slot only once pend reaches zero; until then it has no
         * eid. */
        mes_publish(st, &job.rd);

        pthread_mutex_lock(&st->mx);
        if (lazy) st->lq_run--;
        else __atomic_sub_fetch(&st->rq_run, 1, __ATOMIC_RELAXED);
        if (--*job.pend == 0) job.slot->eid = job.eid;   /* only now is it resident */
        pthread_cond_broadcast(&st->done);
        pthread_mutex_unlock(&st->mx);
    }
    return NULL;
}

/* The readers route by the replica hash: after mes_mirror_setup. */
static void mes_readers_start(MesStore *st) {
    if (!st->async || st->rq_live) return;
    st->rq_cap = 4096;
    st->rq = mes_alloc(sizeof(MesJob) * (size_t)st->rq_cap, "expert read queue");
    st->lq = mes_alloc(sizeof(MesJob) * (size_t)st->rq_cap, "lazy expert read queue");
    for (int i = 0; i < st->depth; i++) {
        pthread_t th;
        if (pthread_create(&th, NULL, mes_reader_main, st) == 0) { pthread_detach(th); st->rq_live++; }
    }
}

/* The reader pool runs: mes_slots may queue the misses. */
static int mes_async(const MesStore *st) { return st->async && st->rq_live; }

/* Queue n experts' reads; a reader stamps slot[i]->eid when *pendp[i] reaches 0 (pointers: a guess's count lives
 * in its slot, a route's by rank). front 1: ahead of the reads queued already and in this order (a routed
 * expert's, before the guesses'); front 2: lazy reads, behind the reads into the device's memory. */
static void mes_fetch_async(MesStore *st, int layer, MesSlot *const *slot, const int *eid, int n,
                            int *const *pendp, int front) {
    if (n <= 0) return;
    int total = 0;
    MesRead *list = mes_alloc((size_t)n * MES_PARTS * sizeof(MesRead), "expert read list");
    int *at = mes_alloc((size_t)(n + 1) * sizeof(int), "expert read starts");
    for (int i = 0; i < n; i++) {
        at[i] = total;
        total += mes_read_list(st, layer, eid[i], slot[i], list + total);
        if (st->stamp) st->stamp(st->ctx, layer, slot[i]);   /* read only once the reader stamps the eid */
    }
    at[n] = total;
    mes_reads_check(list, total);
    pthread_mutex_lock(&st->mx);
    for (int i = 0; i < n; i++) *pendp[i] = at[i + 1] - at[i];
    for (int q = 0; q < total; q++) {
        int k = front ? total - 1 - q : q, i = 0;
        while (k >= at[i + 1]) i++;
        /* The ring never fills in practice, but overwriting an unread job is a wrong answer, not a stall. */
        while ((front == 2 ? st->lq_tail - st->lq_head : st->rq_tail - st->rq_head) >= (uint64_t)st->rq_cap)
            pthread_cond_wait(&st->done, &st->mx);
        /* the ring's size divides 2^64, so a head that steps back below zero keeps its place */
        MesJob *j = front == 2 ? &st->lq[st->lq_tail % (uint64_t)st->rq_cap]
                               : &st->rq[(front ? st->rq_head - 1 : st->rq_tail) % (uint64_t)st->rq_cap];
        j->rd = list[k];
        j->pend = pendp[i];
        j->slot = slot[i];
        j->eid = eid[i];
        if (front == 2) st->lq_tail++; else if (front) st->rq_head--; else st->rq_tail++;
    }
    pthread_cond_broadcast(&st->work);
    pthread_mutex_unlock(&st->mx);
    free(at); free(list);
}

/* A route's misses, their counts by rank. */
static void mes_fetch_ranked(MesStore *st, int layer, MesSlot *const *slot, const int *eid, const int *rank,
                             int n, int *pend) {
    int **pendp = mes_alloc((size_t)(n > 0 ? n : 1) * sizeof(int *), "expert read counts");
    for (int i = 0; i < n; i++) pendp[i] = &pend[rank[i]];
    mes_fetch_async(st, layer, slot, eid, n, pendp, st->look_depth > 0);
    free(pendp);
}

/* Block until rank u is resident; the only disk wait left, so t_disk measures stall, not throughput. */
static void mes_wait(MesStore *st, int *pend, int u) {
    double t0 = mes_now();
    const int pw = mes_wait_begin(st);
    pthread_mutex_lock(&st->mx);
    while (pend[u] > 0) pthread_cond_wait(&st->done, &st->mx);
    pthread_mutex_unlock(&st->mx);
    st->t_disk += mes_now() - t0;
    mes_wait_end(st, pw);
}

/* Wait for a guess in flight; charged to t_disk, a disk wait that merely started earlier. */
static void mes_prefetch_wait(MesStore *st, MesSlot *s) {
    double t0 = mes_now();
    const int pw = mes_wait_begin(st);
    pthread_mutex_lock(&st->mx);
    if (s->pf_pend > 0) {   /* it may be a lazy read: the readers take those at once while this waits */
        st->lq_urgent++; st->lz_urged++;
        pthread_cond_broadcast(&st->work);
        while (s->pf_pend > 0) pthread_cond_wait(&st->done, &st->mx);
        st->lq_urgent--;
    }
    pthread_mutex_unlock(&st->mx);
    st->t_disk += mes_now() - t0;
    mes_wait_end(st, pw);
}

/* Whether an expert's weights are there to read, without waiting: `state` as mes_slots gives it. */
static int mes_landed(MesStore *st, MesSlot *s, const int *pend, int state) {
    int there = 1;
    if (state) {
        pthread_mutex_lock(&st->mx);
        there = (state == 1 ? s->pf_pend : *pend) <= 0;
        pthread_mutex_unlock(&st->mx);
    }
    return there;
}

/* Every guess in flight landed: no reader thread holds a slot after it. */
static void mes_drain(MesStore *st) {
    if (!st->rq_live) return;
    pthread_mutex_lock(&st->mx);
    st->lq_urgent++;   /* the lazy reads too, at once */
    pthread_cond_broadcast(&st->work);
    for (int busy = 1; busy; ) {
        busy = 0;
        for (int i = 0; i < st->n_main && !busy; i++)
            for (int k = 0; k < st->cache[i].n && !busy; k++) busy = st->cache[i].slot[k].pf_pend > 0;
        if (busy) pthread_cond_wait(&st->done, &st->mx);
    }
    st->lq_urgent--;
    pthread_mutex_unlock(&st->mx);
}

/* ---------------------------------------------------- heat and the hit map --
 * CACHE_LFU: evict by decayed routing count (default 1); routing is Zipfian, so frequency beats LRU. Counts halve
 * every HEAT_HALFLIFE routes so a topic shift is not outvoted by history. */

/* Sized once so routing never allocates; on failure the heat reads 0 and eviction degrades to LRU. */
static void mes_heat_alloc(MesStore *st) {
    if (st->lfu && !st->heat) {
        st->heat = calloc((size_t)st->n_main, sizeof(uint32_t *));
        for (int i = 0; st->heat && i < st->n_main; i++)
            if (!(st->heat[i] = calloc((size_t)st->n_experts, sizeof(uint32_t)))) st->heat = NULL;
    }
}

static void mes_heat_note(MesStore *st, int layer, int eid) {
    if (!st->heat || layer < 0 || layer >= st->n_main || eid < 0 || eid >= st->n_experts) return;
    st->heat[layer][eid]++;
    if (++st->heat_routes % (uint64_t)st->halflife) return;
    for (int i = 0; i < st->n_main; i++)
        for (int e = 0; e < st->n_experts; e++) st->heat[i][e] >>= 1;
}

static uint32_t mes_heat_of(const MesStore *st, int layer, int eid) {
    if (!st->heat || layer < 0 || eid < 0 || eid >= st->n_experts) return 0;
    return st->heat[layer][eid];
}

static int mes_heat_desc(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (y > x) - (x > y);
}

/* Share of routes carried by the N hottest experts; N covers plausible tier sizes and the --cap 37 cache. */
static void mes_concentration(const MesStore *st) {
    int L = st->n_main, E = st->n_experts, total = L * E;
    uint32_t *all = malloc((size_t)total * sizeof(uint32_t));
    if (!all) return;
    uint64_t sum = 0;
    for (int l = 0; l < L; l++)
        for (int e = 0; e < E; e++) { all[l * E + e] = st->heat[l][e]; sum += st->heat[l][e]; }
    if (sum) {
        qsort(all, (size_t)total, sizeof(uint32_t), mes_heat_desc);
        static const int marks[] = {256, 425, 745, 1024, 1480, 3000};
        fprintf(stderr, "%s expert concentration (%llu routes over %d experts):", st->tag,
                (unsigned long long)sum, total);
        uint64_t acc = 0;
        int at = 0;
        for (int i = 0; i < total && at < (int)(sizeof(marks) / sizeof(marks[0])); i++) {
            acc += all[i];
            if (i + 1 == marks[at]) {
                fprintf(stderr, " top %d %.1f%%", marks[at], 100.0 * (double)acc / (double)sum);
                at++;
            }
        }
        fprintf(stderr, "\n");
    }
    free(all);
}

/* One byte per main-stack expert: routed since the map was last read, for a dashboard. Built privately and
 * published once under a lock (#1423): a first touch from inside a parallel region otherwise publishes the outer
 * array while the rows are still being filled, and a sibling thread dereferences a NULL row. */
static void mes_mark(MesStore *st, int layer, int eid) {
    uint8_t **ehit = __atomic_load_n(&st->ehit, __ATOMIC_ACQUIRE);
    if (!ehit) {
        pthread_mutex_lock(&st->ehit_mx);
        ehit = st->ehit;
        if (!ehit) {
            ehit = mes_alloc((size_t)st->n_main * sizeof(uint8_t *), "expert hit map");
            for (int i = 0; i < st->n_main; i++) {
                ehit[i] = mes_alloc((size_t)st->n_experts, "expert hit row");
                memset(ehit[i], 0, (size_t)st->n_experts);
            }
            __atomic_store_n(&st->ehit, ehit, __ATOMIC_RELEASE);
        }
        pthread_mutex_unlock(&st->ehit_mx);
    }
    if (layer >= 0 && layer < st->n_main && eid >= 0 && eid < st->n_experts) ehit[layer][eid] = 1;
}

/* A main-stack route: the hit map and the heat. */
static void mes_routed(MesStore *st, int layer, int eid) {
    if (layer < st->n_main) { mes_mark(st, layer, eid); mes_heat_note(st, layer, eid); }
}

/* ---------------------------------------------------------------- slots ----- */

/* HUGEPAGES: huge pages for windows of 2 MB and more (default 0), to cut page walks in a streaming matmul. */
#define MES_HUGE (2u << 20)

static void *mes_window(const MesStore *st, size_t bytes) {
    void *window = NULL;
    size_t align = ST_DIRECT_ALIGN;
    if (st->hugepages && bytes >= MES_HUGE) {
        align = MES_HUGE;
        bytes = (bytes + MES_HUGE - 1) & ~(size_t)(MES_HUGE - 1);
    }
    if (posix_memalign(&window, align, bytes) != 0) {
        fprintf(stderr, "OOM allocating expert window (%zu bytes)\n", bytes);
        exit(1);
    }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (align == MES_HUGE) (void)madvise(window, bytes, MADV_HUGEPAGE);
#endif
    return window;
}

/* CAP_DECODE=n: a layer's expert slots while tokens are decoded (default 0: the prompt's, always). The prompt's
 * cap leaves the host RAM a prompt's forward takes free for good, and decode holds none of it (44.5 of 62.7 GiB
 * were resident at 56 slots on DeepSeek V4.1 Flash). With n above it the slots past it are made at load (untouched
 * windows are no memory), fill during decode as far as the free RAM goes (mes_cap_grow) and give their pages back
 * before a prompt forward that needs them (mes_cap_give). Which experts RAM holds moves reads, never a value. The
 * pages go back by madvise, so Linux only. Measured slower on DeepSeek V4.1 Flash (68 slots: decode +26% ms a
 * token), see CHANGELOG: stays off. */
static int mes_cap_top(MesStore *st, int ecap) {
#ifndef __linux__
    if (st->cap_decode > ecap)
        fprintf(stderr, "%s %s_CAP_DECODE: the slots' pages go back by madvise, on Linux only; the cache keeps %d "
                        "slots a layer\n", st->tag, st->env, ecap);
    st->cap_decode = 0;
#endif
    return st->cap_decode > ecap ? st->cap_decode : ecap;
}

/* A slot of the cache, empty: each part's window bytes[part] and ST_DIRECT_ALIGN of slack past it, the slack being
 * what lets st_read_range_rep turn an unaligned safetensors range into one aligned O_DIRECT pread instead of
 * bouncing every expert through a scratch buffer. */
static void mes_slot_make(MesStore *st, const MesCache *cache, MesSlot *s) {
    memset(s, 0, sizeof *s);
    s->eid = -1; s->used = 0;
    for (int i = 0; i < MES_MATS; i++) s->form[i] = -1;
    s->aux = NULL;
    for (int part = 0; part < MES_PARTS; part++) {
        void *window = mes_window(st, (size_t)cache->bytes[part] + ST_DIRECT_ALIGN);
        s->base[part] = window;
        s->part[part] = window;   /* until the first read republishes it */
    }
}

/* A layer's cache of ecap slots (mes_slot_make). */
static void mes_cache_init(MesStore *st, int layer, int ecap, const int64_t *bytes) {
    MesCache *cache = &st->cache[layer];
    cache->cap = cache->base = cache->top = ecap; cache->n = 0; cache->routed = 0;
    memcpy(cache->bytes, bytes, sizeof cache->bytes);
    cache->slot = mes_zalloc((size_t)ecap, sizeof(MesSlot), "expert slots");
    for (int k = 0; k < ecap; k++) mes_slot_make(st, cache, &cache->slot[k]);
}

/* Host RAM the engine gave back after the caches were made (a trunk whose matrices left the RAM for the device):
 * `bytes` more of slots, the same number in every main layer, each layer at most n_experts. Before the first read
 * and the first prefetch (the slots' array moves). Returns a main layer's slots after it, 0 when none has any. */
static int mes_cap_add(MesStore *st, double bytes) {
    int L = 0, cap = 0;
    for (int i = 0; i < st->n_main; i++) L += st->cache[i].slot != NULL;
    const double per = (double)mes_slot_bytes(st) * (L ? L : 1);
    const int add = bytes > 0 ? (int)(bytes / per) : 0;
    for (int i = 0; i < st->n_main; i++) {
        MesCache *lc = &st->cache[i];
        if (!lc->slot) continue;
        const int want = lc->top + add < st->n_experts ? lc->top + add : st->n_experts;
        MesSlot *s = want > lc->top ? realloc(lc->slot, (size_t)want * sizeof(MesSlot)) : NULL;
        if (s) {
            lc->slot = s;
            for (int k = lc->top; k < want; k++) mes_slot_make(st, lc, &lc->slot[k]);
            lc->cap += want - lc->top;
            lc->base += want - lc->top;
            lc->top = want;
        }
        cap = lc->cap;
    }
    return cap;
}

/* Caches for n layers: a draft head's stages may be counted only once the store is open. Before any slot of the
 * new layers exists, so nothing points into the array that moves. */
static void mes_layers(MesStore *st, int n) {
    if (n > st->n_layers) {
        MesCache *cache = realloc(st->cache, (size_t)n * sizeof(MesCache));
        if (!cache) { fprintf(stderr, "OOM allocating expert caches (%d layers)\n", n); exit(1); }
        memset(cache + st->n_layers, 0, (size_t)(n - st->n_layers) * sizeof(MesCache));
        st->cache = cache;
        st->n_layers = n;
    }
}

/* The slot a full cache gives up. Never one this step touched (used > step0), one with a read in flight (eid < 0 or
 * pf_pend > 0) or one a plan holds: either puts a second expert into memory about to be read. First the least
 * recently used of those whose expert the device wants out of RAM (ram_first); else LFU picks the coldest, LRU the
 * oldest, the clock breaking ties. The caller guarantees an eligible slot; the unguarded fallback is only for a
 * cache too small to pin a step. */
static int mes_victim(MesStore *st, int layer, uint64_t step0) {
    const MesCache *cache = &st->cache[layer];
    int lfu = st->lfu && layer < st->n_main;
    int worst = -1, dev = -1;
    uint32_t worst_heat = 0;
    for (int i = 0; i < cache->n; i++) {
        const MesSlot *s = &cache->slot[i];
        if (s->used > step0 || s->eid < 0 || s->pf_pend > 0 || s->sa) continue;
        if (st->ram_first && st->ram_first(st->ctx, layer, s->eid) && (dev < 0 || s->used < cache->slot[dev].used))
            dev = i;
        uint32_t h = lfu ? mes_heat_of(st, layer, s->eid) : 0;
        if (worst < 0 || h < worst_heat ||
            (h == worst_heat && s->used < cache->slot[worst].used)) {
            worst = i; worst_heat = h;
        }
    }
    if (dev >= 0) { if (st->ram_gave) st->ram_gave(st->ctx); worst = dev; }
    if (worst < 0) {
        worst = 0;
        for (int i = 1; i < cache->n; i++)
            if (cache->slot[i].used < cache->slot[worst].used) worst = i;
    }
    return worst;
}

/* Take a slot: a free one while the cache is filling, a victim after. */
static MesSlot *mes_take(MesStore *st, int layer, uint64_t step0) {
    MesCache *cache = &st->cache[layer];
    MesSlot *s = cache->n < cache->cap ? &cache->slot[cache->n++] : &cache->slot[mes_victim(st, layer, step0)];
    s->used = ++st->clock;
    s->eid = -1;                        /* not this expert yet: the read is still pending */
    s->pf_pend = 0;
    s->pf_fresh = 0;
    return s;
}

/* One expert's slot, read now on a miss. */
static MesSlot *mes_slot(MesStore *st, int layer, int eid) {
    MesCache *cache = &st->cache[layer];
    mes_routed(st, layer, eid);
    for (int i = 0; i < cache->n; i++)
        if (cache->slot[i].eid == eid) {
            cache->slot[i].used = ++st->clock;
            st->hits++;
            return &cache->slot[i];
        }
    st->miss++;
    MesSlot *victim = mes_take(st, layer, st->clock);
    mes_fetch(st, layer, &victim, &eid, 1);
    return victim;
}

/* Resolve a whole step's routed experts to slots WITHOUT reading any of them, then fetch the misses in one batch.
 * Reserving first is what makes the batch possible: a reserved victim is stamped with the newest clock and its id
 * cleared, so a later reservation in the same step neither evicts it again nor mistakes it for a hit.
 *
 * The argument holds only while the cache has room for the whole step (cap >= topk): at reservation k at most k
 * slots have been touched, so with cap > k there is always an untouched one left to evict, and the untouched ones
 * are exactly the ones with an older clock. A cache smaller than the step has no such slot: the caller takes one
 * expert at a time (mes_slot) there.
 *
 * With pend (the reader pool), nothing here blocks: state[k] says what rank k still needs before its weights are
 * read -- 0 resident, 1 mes_prefetch_wait on its slot (a guess still landing), 2 mes_wait on its rank (a miss). */
static void mes_slots(MesStore *st, int layer, const int *chosen, int topk, MesSlot **out, int *pend, int *state) {
    MesCache *cache = &st->cache[layer];
    int miss_eid[MES_STEP_MAX], miss_rank[MES_STEP_MAX];
    MesSlot *miss_slot[MES_STEP_MAX];
    int misses = 0;
    /* Slots this step touches get a clock above step0, which keeps mes_victim off them. */
    uint64_t step0 = st->clock;
    /* Pass 1, hits first: reserving a miss earlier could evict an expert a later draw of this step would find. */
    for (int k = 0; k < topk; k++) {
        int eid = chosen[k];
        out[k] = NULL;
        if (pend) { pend[k] = 0; state[k] = 0; }   /* a hit is resident before it is asked for */
        mes_routed(st, layer, eid);
        MesSlot *found = NULL;
        for (int i = 0; i < cache->n && !found; i++) {
            MesSlot *s = &cache->slot[i];
            if (s->eid == eid || (s->pf_pend > 0 && s->pf_eid == eid)) found = s;
        }
        if (!found) continue;
        /* The queue lock makes a reader thread's published pointers visible; seeing eid set without it is not. */
        if (found->pf_pend > 0 || found->pf_fresh) {
            if (found->pf_pend > 0) { st->pf_waited++; st->pf_depth[found->pf_depth][MES_PF_WAITED]++; }
            if (pend) state[k] = 1; else mes_prefetch_wait(st, found);
        }
        if (found->pf_fresh) { found->pf_fresh = 0; st->pf_used++; st->pf_depth[found->pf_depth][MES_PF_USED]++; }
        found->used = ++st->clock;
        st->hits++;
        out[k] = found;
    }
    /* Pass 2, misses. */
    for (int k = 0; k < topk; k++) {
        if (out[k]) continue;
        st->miss++;
        MesSlot *victim = mes_take(st, layer, step0);
        out[k] = victim;
        if (pend) state[k] = 2;
        miss_slot[misses] = victim;
        miss_eid[misses] = chosen[k];
        miss_rank[misses] = k;
        misses++;
    }
    /* With a queue the caller waits per expert, so the first is multiplied while the rest are in flight. */
    if (pend) mes_fetch_ranked(st, layer, miss_slot, miss_eid, miss_rank, misses, pend);
    else mes_fetch(st, layer, miss_slot, miss_eid, misses);
    cache->routed = st->clock;
}

/* The layer holds the expert, or (reading: a guess's read that is not lazy) is reading it. */
static int mes_holds(const MesStore *st, int layer, int eid, int reading) {
    const MesCache *cache = &st->cache[layer];
    int in = 0;
    for (int i = 0; !in && i < cache->n; i++) {
        const MesSlot *s = &cache->slot[i];
        in = s->eid == eid || (reading && s->pf_pend > 0 && s->pf_eid == eid && !s->pf_lazy);
    }
    return in;
}

/* -------------------------------------------------------------- guesses ----- */

/* The slots a guess may take: the free ones and those mes_victim gives at step0. */
static int mes_prefetch_room(const MesCache *cache, uint64_t step0) {
    int room = cache->cap - cache->n;
    for (int i = 0; i < cache->n; i++) {
        const MesSlot *s = &cache->slot[i];
        room += s->used <= step0 && s->eid >= 0 && s->pf_pend == 0;
    }
    return room;
}

/* Read a main layer's guessed experts while the engine computes what comes before their route. It only fills
 * slots and the router still decides, so a wrong guess costs a slot and bandwidth, not output.
 * depth: the layers between the guess and its route (0: the layer's own).
 * lazy: the device tier reads these experts into its memory for their step; the RAM cache's copies are read behind
 * those reads (mes_reader_main), while the layer keeps slots free for a step and a guess and fewer than
 * LAZY_BACKLOG experts wait so.
 * LOOKAHEAD_DEPTH: a layer is guessed several times before it routes. Its victims are then the slots older than
 * its last route, so no guess evicts an earlier one's expert; a deeper guess stops while the nearest one still has
 * its k slots beside the step's topk, and any guess stops rather than take the last of those (the count a route may
 * need for its misses while every guess is still in flight); a routed expert's read goes ahead of every guess
 * still queued. */
static void mes_prefetch(MesStore *st, int layer, const int *guess, int k, int depth, int lazy) {
    MesCache *cache = &st->cache[layer];
    /* The cache must hold k guesses in flight plus a step's topk pins, or mes_victim hits its fallback. */
    int need = k + st->topk;
    if (!st->rq_live || cache->cap < need || k > MES_STEP_MAX) {
        /* Say so once: a prefetch that silently never runs measures as "no gain". */
        static int told;
        if (!told++) {
            char why[96];
            if (!st->rq_live) snprintf(why, sizeof why, "no async reader pool (%s_ASYNC=0?)", st->env);
            else snprintf(why, sizeof why, "expert cache too small to hold a guess beside a step");
            fprintf(stderr, "%s lookahead prefetch OFF: %s (reader threads %d, "
                            "cache %d slots/layer, needs %d -- pass --cap)\n", st->tag, why, st->rq_live, cache->cap,
                    need);
        }
        return;
    }
    int deep = st->look_depth > 0;
    uint64_t step0 = deep ? cache->routed : st->clock;
    int left = deep ? mes_prefetch_room(cache, step0) - st->topk - (depth ? k : 0) : k;
    if (lazy) {
        pthread_mutex_lock(&st->mx);
        const int waiting = (int)((st->lq_tail - st->lq_head) / MES_PARTS);
        pthread_mutex_unlock(&st->mx);
        const int room = mes_prefetch_room(cache, step0) - 2 * st->topk;
        if (left > room) left = room;
        if (left > st->lazy_backlog - waiting) left = st->lazy_backlog - waiting;
    }
    MesSlot *slot[MES_STEP_MAX];
    int eid[MES_STEP_MAX], n = 0;
    for (int j = 0; j < k; j++) {
        int e = guess[j], have = 0;
        for (int i = 0; i < cache->n && !have; i++) {
            const MesSlot *s = &cache->slot[i];
            have = s->eid == e || (s->pf_pend > 0 && s->pf_eid == e);
        }
        if (have || (st->elsewhere && st->elsewhere(st->ctx, layer, e))) continue;
        if (left < 1) { st->pf_depth[depth][MES_PF_NOSLOT]++; st->lz_skipped += (uint64_t)(lazy != 0); continue; }
        left--;
        MesSlot *s = mes_take(st, layer, step0);
        s->pf_eid = e;
        s->pf_fresh = 1;
        s->pf_depth = depth;
        s->pf_lazy = lazy;
        slot[n] = s; eid[n] = e; n++;
    }
    if (!n) return;
    /* A guess's pend lives in its slot: the demand path finds it by pf_eid, not by rank. */
    int *pend[MES_STEP_MAX];
    for (int i = 0; i < n; i++) pend[i] = &slot[i]->pf_pend;
    mes_fetch_async(st, layer, slot, eid, n, pend, lazy ? 2 : 0);
    if (lazy) st->lz_issued += (uint64_t)n;
    st->pf_issued += (uint64_t)n;
    st->pf_depth[depth][MES_PF_ISSUED] += (uint64_t)n;
}

/* Would the layer's RAM cache keep this expert past its next eviction? It has a slot free, one the device wants out
 * of RAM, or one whose expert is colder than this one is once routed (mes_victim's order: the coldest goes, of two
 * as cold the older). routed: the heat has its route already. Routing is Zipfian: most of a step's misses are
 * colder than every expert the cache holds, and a copy of one is the cache's next victim before it is routed
 * again, so its second read buys nothing. Without the LFU every expert is kept (the oldest goes). */
static int mes_ram_keeps(MesStore *st, int layer, int eid, int routed) {
    const MesCache *cache = &st->cache[layer];
    const uint32_t h = mes_heat_of(st, layer, eid) + (routed ? 0u : 1u);
    int keeps = !st->lfu || !st->heat || cache->n < cache->cap;
    for (int i = 0; !keeps && i < cache->n; i++) {
        const MesSlot *s = &cache->slot[i];
        keeps = s->eid >= 0 && s->pf_pend == 0 &&
                (mes_heat_of(st, layer, s->eid) < h || (st->ram_first && st->ram_first(st->ctx, layer, s->eid)));
    }
    st->keep_asked++;
    st->keep_kept += (uint64_t)keeps;
    return keeps;
}

/* ------------------------------------------------------- read-ahead plan ----
 * The device tier names the experts a prompt step of a main layer will ask for, in order (VktConfig.plan); the
 * reader pool reads them in that order into the layer's cache, as many at a time as the cache has slots beside
 * MES_SA_SPARE, while the engine converts the ones before and waits for the device. A slot the plan holds
 * (MesSlot.sa) is no victim until its expert was used: 1 reserved (its read queued, or landed), 2 with its user. */

/* The slot of the layer that holds expert e or reads it; under the readers' lock, where a landed read stamps it. */
static MesSlot *mes_plan_find(MesStore *st, MesCache *cache, int e) {
    MesSlot *s = NULL;
    pthread_mutex_lock(&st->mx);
    for (int i = 0; i < cache->n && !s; i++) {
        MesSlot *c = &cache->slot[i];
        if (c->eid == e || (c->pf_pend > 0 && c->pf_eid == e)) s = c;
    }
    pthread_mutex_unlock(&st->mx);
    return s;
}

/* 1 when mes_take finds a slot the plan does not hold and no read fills (mes_victim's rule at any clock). */
static int mes_plan_victim(MesStore *st, const MesCache *cache) {
    int any = cache->n < cache->cap;
    pthread_mutex_lock(&st->mx);
    for (int i = 0; i < cache->n && !any; i++) {
        const MesSlot *s = &cache->slot[i];
        any = s->eid >= 0 && s->pf_pend == 0 && !s->sa;
    }
    pthread_mutex_unlock(&st->mx);
    return any;
}

/* The plan's next experts into slots, their reads queued: as far as the cache has room beside the spare. */
static void mes_plan_pump(MesStore *st) {
    MesPlan *a = &st->plan;
    if (a->layer >= 0) {
        MesCache *cache = &st->cache[a->layer];
        const int spare = cache->cap / 2 < MES_SA_SPARE ? cache->cap / 2 : MES_SA_SPARE, room = cache->cap - spare;
        MesSlot *slot[MES_STEP_MAX];
        int eid[MES_STEP_MAX], *pend[MES_STEP_MAX], n = 0, full = 0;
        while (a->next < a->n && a->st[a->want[a->next]] != MES_SA_WANT) a->next++;
        for (int k = a->next; k < a->n && a->held < room && n < MES_STEP_MAX && !full; k++) {
            const int e = a->want[k];
            if (a->st[e] == MES_SA_WANT) {
                MesSlot *s = mes_plan_find(st, cache, e);
                if (s) st->hits++;
                else if (mes_plan_victim(st, cache)) {
                    s = mes_take(st, a->layer, UINT64_MAX);
                    s->pf_eid = e; s->pf_depth = 0;
                    slot[n] = s; eid[n] = e; pend[n] = &s->pf_pend; n++;
                    st->miss++;
                } else full = 1;
                if (s) { s->sa = 1; a->st[e] = MES_SA_HELD; a->held++; }
            }
        }
        if (n) mes_fetch_async(st, a->layer, slot, eid, n, pend, 0);
    }
}

/* The plan ends: its slots are the cache's again (a read still in flight lands as a guess's does). */
static void mes_plan_end(MesStore *st) {
    MesPlan *a = &st->plan;
    if (a->layer >= 0) {
        MesCache *cache = &st->cache[a->layer];
        for (int i = 0; i < cache->n; i++) cache->slot[i].sa = 0;
        memset(a->st, 0, (size_t)st->n_experts);
        a->layer = -1; a->n = a->next = a->held = 0;
    }
}

/* A layer's plan, or its next version: ids[0..n) in the order they will be asked for. What the plan before
 * reserved stays reserved when ids still names it, and goes back to the cache when not. */
static void mes_plan(MesStore *st, int layer, const int *ids, int n) {
    MesPlan *a = &st->plan;
    const int E = st->n_experts;
    if (!a->want) {
        a->want = mes_alloc((size_t)E * sizeof(int), "read-ahead plan");
        a->st = mes_zalloc((size_t)E, 1, "read-ahead states");
    }
    if (a->layer != layer) mes_plan_end(st);
    a->layer = layer; a->n = 0; a->next = 0;
    MesCache *cache = &st->cache[layer];
    for (int e = 0; e < E; e++) a->st[e] = a->st[e] == MES_SA_HELD ? MES_SA_HELD : MES_SA_NONE;
    for (int k = 0; k < n; k++) {
        const int e = ids[k];
        if (e >= 0 && e < E && !(a->st[e] & MES_SA_SEEN)) {
            a->want[a->n++] = e;
            a->st[e] = (uint8_t)((a->st[e] == MES_SA_HELD ? MES_SA_HELD : MES_SA_WANT) | MES_SA_SEEN);
        }
    }
    for (int e = 0; e < E; e++) {
        if (a->st[e] == MES_SA_HELD) {   /* held and no longer asked for */
            MesSlot *s = mes_plan_find(st, cache, e);
            if (s && s->sa == 1) { s->sa = 0; a->held--; }
            a->st[e] = MES_SA_NONE;
        } else a->st[e] &= (uint8_t)~MES_SA_SEEN;
    }
    mes_plan_pump(st);
}

/* The plan's slot of expert e, now its user's until mes_plan_release; NULL when the plan does not hold it (not
 * named, used already, or no room for it yet), or, without wait, when its read has not landed. */
static MesSlot *mes_plan_take(MesStore *st, int layer, int e, int wait) {
    MesPlan *a = &st->plan;
    MesSlot *s = NULL;
    if (a->layer == layer && e >= 0 && e < st->n_experts) {
        if (a->st[e] == MES_SA_WANT) mes_plan_pump(st);
        if (a->st[e] == MES_SA_HELD) s = mes_plan_find(st, &st->cache[layer], e);
        if (s && s->sa != 1) s = NULL;
        if (s && !wait && !mes_landed(st, s, NULL, 1)) s = NULL;
        if (s) {
            mes_prefetch_wait(st, s);
            s->sa = 2; s->used = ++st->clock;
            a->st[e] = MES_SA_USER;
            mes_mark(st, layer, e); mes_heat_note(st, layer, e);
        }
    }
    return s;
}

/* A slot taken from the plan goes back to it for a later group, unused. */
static void mes_plan_keep(MesStore *st, MesSlot *s, int e) {
    s->sa = 1;
    st->plan.st[e] = MES_SA_HELD;
}

static void mes_plan_release(MesStore *st, MesSlot *s) {
    MesPlan *a = &st->plan;
    if (s->sa == 2) {
        s->sa = 0;
        if (a->layer >= 0 && s >= st->cache[a->layer].slot && s < st->cache[a->layer].slot + st->cache[a->layer].cap) {
            a->held--;
            if (s->eid >= 0 && s->eid < st->n_experts) a->st[s->eid] = MES_SA_DONE;
            mes_plan_pump(st);
        }
    }
}

/* A slot for an expert read outside the plan: when the plan holds every slot no read fills, its last reserved
 * expert that has landed goes back to the cache (and is asked for again when its turn comes). */
static void mes_plan_make_room(MesStore *st, int layer) {
    MesPlan *a = &st->plan;
    MesCache *cache = &st->cache[layer];
    if (a->layer >= 0 && layer == a->layer && !mes_plan_victim(st, cache)) {
        MesSlot *last = NULL;
        int at = -1;
        for (int k = a->n - 1; k >= 0 && at < 0; k--)
            if (a->st[a->want[k]] == MES_SA_HELD) {
                MesSlot *s = mes_plan_find(st, cache, a->want[k]);
                if (s && s->sa == 1) {
                    if (!last) last = s;
                    if (mes_landed(st, s, NULL, 1)) { last = s; at = k; }
                }
            }
        if (last) {
            mes_prefetch_wait(st, last);
            last->sa = 0; a->held--;
            if (last->eid >= 0 && last->eid < st->n_experts) {
                a->st[last->eid] = MES_SA_WANT;
                a->next = 0;
            }
        }
    }
}

/* The plan holds expert e of the layer (VktConfig.ready). */
static int mes_plan_ready(const MesStore *st, int layer, int e) {
    return st->plan.layer == layer && st->plan.st && st->plan.st[e] == MES_SA_HELD;
}

/* --------------------------------------------------------- the RAM guard ----
 * RAM_FREE_GB: the free host RAM (MemAvailable) other programs keep beside the engine; 0 (default) = off. Without
 * swap the kernel ends the largest process when another one grows past the RAM, and that is the engine. Before
 * every decode step and once a second while a server waits (mes_ram_wait): below that free RAM the cache gives
 * slots back now; once it is there again with a slot a layer to spare, the next decode step takes them back up to
 * the prompt's cap (mes_cap_grow). Which experts RAM holds moves reads, never a value. */

/* Host RAM the slots never take: what a decode turn itself still allocates (its positions' state, its rows). */
#define MES_CAP_KEEP 1073741824.0

/* What the slots leave free: MES_CAP_KEEP, or RAM_FREE_GB when it is more. */
static double mes_cap_keep(const MesStore *st) {
    return st->ram_free > MES_CAP_KEEP ? st->ram_free : MES_CAP_KEEP;
}

/* The fewest slots a layer gives back down to: the prompt's cap; with RAM_FREE_GB topk, the fewest a layer's
 * routed experts are computed from (the cache stays correct below the cap, it reads more). */
static int mes_cap_floor(const MesStore *st, const MesCache *lc) {
    return st->ram_free > 0 ? st->topk : lc->base;
}

/* What the process holds now, in bytes; 0 where the system does not say. */
static double mes_rss_now(void) {
    double bytes = 0;
#ifdef __linux__
    unsigned long long total = 0, resident = 0;
    FILE *f = fopen("/proc/self/statm", "r");
    if (f) {
        if (fscanf(f, "%llu %llu", &total, &resident) == 2) bytes = (double)resident * (double)sysconf(_SC_PAGESIZE);
        fclose(f);
    }
#endif
    return bytes;
}

/* The bytes the main layers' slots still to fill will take. */
static double mes_unfilled(const MesStore *st) {
    const double slot = (double)mes_slot_bytes(st);
    double fill = 0;
    for (int i = 0; st->cache && i < st->n_main; i++)
        if (st->cache[i].slot) fill += (double)(st->cache[i].cap - st->cache[i].n) * slot;
    return fill;
}

/* The host RAM the engine may still take now: MemAvailable, with RAM_GB at most RAM_GB less what the process holds,
 * less the slots the caches have still to fill. */
static double mes_cap_room(const MesStore *st) {
    const char *rg = getenv("RAM_GB");
    double room = compat_mem_available_gb() * 1e9, held = mes_rss_now();
    if (rg && atof(rg) > 0 && held > 0 && atof(rg) * 1e9 - held < room) room = atof(rg) * 1e9 - held;
    const double slot = (double)mes_slot_bytes(st);
    for (int i = 0; i < st->n_main; i++)
        if (st->cache[i].slot) room -= (double)(st->cache[i].cap - st->cache[i].n) * slot;
    for (int i = st->n_main; i < st->n_layers; i++)
        if (st->cache[i].slot)
            room -= (double)(st->cache[i].cap - st->cache[i].n) * (double)mes_cache_slot_bytes(&st->cache[i]);
    return room;
}

/* A slot's whole pages back to the kernel; the windows stay, and read as zeros until an expert lands again. */
static void mes_slot_release(MesStore *st, const MesCache *cache, MesSlot *s) {
#ifdef __linux__
    const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    for (int part = 0; part < MES_PARTS; part++) {
        uintptr_t lo = ((uintptr_t)s->base[part] + page - 1) & ~(page - 1);
        uintptr_t hi = ((uintptr_t)s->base[part] + (uintptr_t)cache->bytes[part] + ST_DIRECT_ALIGN) & ~(page - 1);
        if (hi > lo && madvise((void *)lo, (size_t)(hi - lo), MADV_DONTNEED)) {
            static int told;
            if (!told++)
                fprintf(stderr, "%s %s_CAP_DECODE: madvise could not give a slot's pages back (%s): its RAM stays "
                                "held\n", st->tag, st->env, strerror(errno));
        }
        s->part[part] = s->base[part];
    }
#else
    (void)st; (void)cache;
#endif
    free(s->aux);
    s->aux = NULL;
    s->eid = -1; s->used = 0; s->pf_pend = s->pf_fresh = 0;
    for (int i = 0; i < MES_MATS; i++) s->form[i] = -1;
}

/* The first decode step after a prompt or a cut: the slots up to top the free host RAM holds now beside
 * mes_cap_keep. They fill as experts are read; what a later prompt needs of them, mes_cap_give takes back. */
static void mes_cap_grow(MesStore *st) {
    st->cap_due = 0;
    int L = 0, was = 0, now = 0;
    for (int i = 0; i < st->n_main; i++) L += st->cache[i].slot && st->cache[i].top > st->cache[i].cap;
    if (L) {
        const size_t slot = mes_slot_bytes(st);
        double room = mes_cap_room(st), per = (double)slot * L, keep = mes_cap_keep(st);
        int add = room > keep ? (int)((room - keep) / per) : 0;
        const MesCache *grown = NULL;
        for (int i = 0; i < st->n_main; i++) {
            MesCache *lc = &st->cache[i];
            if (!lc->slot || lc->top <= lc->cap) continue;
            was = lc->cap;
            lc->cap = lc->cap + add < lc->top ? lc->cap + add : lc->top;
            now = lc->cap;
            grown = lc;
        }
        if (now > was)
            fprintf(stderr, "%s expert cache: %d slots a layer for decode, not %d (up to %d, a prompt's %d); "
                            "%.2f GiB of host RAM were free for them\n", st->tag, now, was, grown->top,
                    grown->base, (room - keep) / 1073741824.0);
    }
}

/* Gives back slots until `room` reaches `need`: a layer's coldest experts first (mes_victim's order), the pages to
 * the kernel, down to mes_cap_floor. `per`: the bytes one slot less in every layer that can give frees. */
static void mes_cap_cut(MesStore *st, double need, double room, double per, int *was, int *now) {
    int cut = (int)((need - room) / per) + 1;
    mes_drain(st);
    for (int i = 0; i < st->n_main; i++) {
        MesCache *lc = &st->cache[i];
        int least = mes_cap_floor(st, lc);
        if (lc->slot && lc->cap > least) {
            int cap = lc->cap - cut > least ? lc->cap - cut : least;
            while (lc->n > cap) {   /* the coldest to the end of the filled slots, then out */
                int v = mes_victim(st, i, UINT64_MAX);
                MesSlot gone = lc->slot[v];
                lc->slot[v] = lc->slot[lc->n - 1];
                lc->slot[--lc->n] = gone;
            }
            for (int k = cap; k < lc->cap; k++) mes_slot_release(st, lc, &lc->slot[k]);
            *was = lc->cap; *now = lc->cap = cap;
        }
    }
}

/* A prompt forward of n rows is about to take `bytes` of host RAM: the slots past the floor give back what the free
 * RAM lacks for it beside mes_cap_keep. A prompt the free RAM holds leaves the cache as decode had it. */
static void mes_cap_give(MesStore *st, double bytes, int n) {
    st->cap_due = 1;
    int L = 0, was = 0, now = 0;
    for (int i = 0; i < st->n_main; i++) L += st->cache[i].slot && st->cache[i].cap > mes_cap_floor(st, &st->cache[i]);
    const size_t slot = mes_slot_bytes(st);
    double keep = mes_cap_keep(st);
    double need = bytes + keep;
    double room = L ? mes_cap_room(st) : need, per = (double)slot * (L ? L : 1);
    if (need > room) {
        mes_cap_cut(st, need, room, per, &was, &now);
        fprintf(stderr, "%s expert cache: %d slots a layer, not %d: a prompt forward of %d rows takes %.2f GiB of "
                        "host RAM and %.2f GiB were free (%s_CAP_DECODE, %s_RAM_FREE_GB)\n", st->tag, now, was, n,
                (need - keep) / 1073741824.0, (room - keep) / 1073741824.0, st->env, st->env);
    }
}

/* RAM_FREE_GB, before every decode step and while a server waits. */
static void mes_ram_guard(MesStore *st) {
    if (st->ram_free > 0 && st->cache) {
        int L = 0, below = 0, was = 0, now = 0;
        for (int i = 0; i < st->n_main; i++) {
            L += st->cache[i].slot && st->cache[i].cap > mes_cap_floor(st, &st->cache[i]);
            below += st->cache[i].slot && st->cache[i].cap < st->cache[i].top;
        }
        const size_t slot = mes_slot_bytes(st);
        double keep = mes_cap_keep(st), room = mes_cap_room(st);
        if (room < keep && L) {
            mes_cap_cut(st, keep, room, (double)slot * L, &was, &now);
            fprintf(stderr, "%s RAM guard: %.2f GiB free beside the cache, %.2f kept for other programs "
                            "(%s_RAM_FREE_GB): %d expert slots a layer, not %d\n", st->tag, room / 1073741824.0,
                    keep / 1073741824.0, st->env, now, was);
            st->cap_due = 1;
        } else if (below && room > keep + (double)slot * st->n_main) st->cap_due = 1;
    }
}

/* Before a decode step: the guard, then decode's slots when they may grow. */
static void mes_decode_step(MesStore *st) {
    mes_ram_guard(st);
    if (st->cap_due) mes_cap_grow(st);
}

/* RAM_FREE_GB while a server has nothing to do: the guard once a second until a command comes on stdin (read
 * unbuffered), its end, or an error, which the read that follows tells apart. */
static void mes_ram_wait(MesStore *st) {
#if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
    int waiting = st->ram_free > 0;
    while (waiting) {
        fd_set readable;
        struct timeval second = {1, 0};
        FD_ZERO(&readable);
        FD_SET(STDIN_FILENO, &readable);
        waiting = select(STDIN_FILENO + 1, &readable, NULL, NULL, &second) == 0;
        if (waiting) mes_ram_guard(st);
    }
#else
    (void)st;
#endif
}

/* The device tier's host pool took `bytes` of the RAM the cache was sized from: fewer slots a main layer, topk at
 * least, `slot` bytes each; the windows of the slots past the new cap go (posix_memalign'd: compat_aligned_free,
 * _aligned_free on Windows), decode's too. 0 when no layer has slots. */
static int mes_ram_given(MesStore *st, size_t bytes, size_t slot, int *was, int *now) {
    int L = 0;
    for (int i = 0; st->cache && i < st->n_main; i++) L += st->cache[i].slot != NULL;
    const int given = L > 0 && slot > 0;
    const size_t per = slot * (size_t)(L > 0 ? L : 1);
    const int cut = given ? (int)((bytes + per - 1) / per) : 0;
    for (int i = 0; given && i < st->n_main; i++) {
        MesCache *lc = &st->cache[i];
        int cap = lc->cap - cut;
        if (cap < st->topk) cap = st->topk;
        if (cap < lc->n) cap = lc->n;   /* slots filled already stay */
        if (cap > lc->cap) cap = lc->cap;
        for (int k = cap; lc->slot && k < lc->top; k++)
            for (int part = 0; part < MES_PARTS; part++) {
                compat_aligned_free(lc->slot[k].base[part]);
                lc->slot[k].base[part] = NULL; lc->slot[k].part[part] = NULL;
            }
        if (lc->slot) { *was = lc->cap; *now = cap; lc->cap = lc->base = lc->top = cap; }
    }
    return given;
}

/* ------------------------------------------------------------- the stats ---- */

/* A turn's expert reads: misses, bytes and the seconds the engine waited, with the prompt's share; the per-drive
 * line after it. */
static void mes_report_io(const MesStore *st, uint64_t miss, uint64_t bytes, double seconds, uint64_t prefill_bytes,
                          double prefill_disk, double prefill_matmul, double prefill_wall,
                          const uint64_t *mir_bytes0, const uint64_t *mir_reads0) {
    if (bytes) {
        /* with the reader pool the rate is bytes per blocked second, not throughput: async reads mostly overlap
         * the matmul */
        fprintf(stderr, "%s expert I/O: %llu misses, %.1f MB, %.2fs blocked "
                        "(%.2f GB per stalled second); prefill %.1f MB, "
                        "disk %.2fs, matmul %.2fs, wall %.2fs\n", st->tag,
                (unsigned long long)miss, bytes / 1e6, seconds,
                seconds > 0 ? bytes / 1e9 / seconds : 0.0,
                prefill_bytes / 1e6, prefill_disk, prefill_matmul, prefill_wall);
        /* Which drive answered: a replica that was registered but never read from would look like a win in every
         * number except the one that matters. */
        mes_mirror_report(st, mir_bytes0, mir_reads0);
    }
}

/* The turn's guesses, lazy reads and RAM copies by heat (keep: the device tier's COLI_VK_VRAMIO_KEEP), then the
 * counts start again. */
static void mes_report_prefetch(MesStore *st, int keep) {
    if (st->pf_issued)
        fprintf(stderr, "%s prefetch: %llu experts issued, %llu used (%.0f%%), "
                        "%llu still in flight when routed\n", st->tag,
                (unsigned long long)st->pf_issued, (unsigned long long)st->pf_used,
                100.0 * (double)st->pf_used / (double)st->pf_issued,
                (unsigned long long)st->pf_waited);
    if (st->lz_issued || st->lz_skipped)
        fprintf(stderr, "%s lazy reads into RAM (COLI_VK_VRAMIO_KEEP): %llu experts behind the reads into "
                        "VRAM, %llu not read (no slot free, or too many waiting), %llu tensors waiting now, "
                        "%llu waits lifted the bound\n", st->tag,
                (unsigned long long)st->lz_issued, (unsigned long long)st->lz_skipped,
                (unsigned long long)(st->lq_tail - st->lq_head), (unsigned long long)st->lz_urged);
    if (st->keep_asked)
        fprintf(stderr, "%s RAM copies by heat (COLI_VK_VRAMIO_KEEP=%d): the cache would keep %llu of %llu "
                        "experts it did not hold; the others' bytes went to the device only\n", st->tag, keep,
                (unsigned long long)st->keep_kept, (unsigned long long)st->keep_asked);
    st->pf_issued = st->pf_used = st->pf_waited = 0;
    st->lz_issued = st->lz_skipped = st->lz_urged = 0;
    st->keep_asked = st->keep_kept = 0;
}

/* --------------------------------------------- reads into the device's memory --
 * COLI_VK_VRAMIO=1 (vk_tier.c, "raw slots"): the device tier's streaming slots can take an expert as its files
 * hold it, read by a kernel module with direct I/O, peer to peer, so a streamed expert never enters RAM. The
 * store's part is to say where an expert's six tensors are (mes_raw_layout) and which copy of the checkpoint to read
 * them from (mes_raw_plan). A copy qualifies shard by shard, by its file system: ext4, and btrfs for a file without
 * copy-on-write (chattr +C, which also means without checksums). btrfs reads a file with checksums through the page
 * cache to verify them, direct I/O or not: 0.07 GB/s into the device's memory, against 6.3 to 7.3 from each of the
 * other two (three NVMe drives, a Radeon RX 6900 XT). Other file systems were not measured and stay out. The
 * replica the routing picks is read when it qualifies (mes_route: the drives keep their shares); else another
 * replica that holds the shard and qualifies, by the same hash over those replicas' shares; else the expert has no
 * plan and the tier fetches it through RAM. The engine defines MES_VRAMIO and includes vk_tier.h first. */
#ifdef MES_VRAMIO
#include <linux/fs.h>
#include <linux/magic.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/vfs.h>

/* Where an expert's six tensors are, as reads: the tensors in file order, one whose block-aligned range touches
 * the read before it joining that read, so an expert in one piece is one read and one in six is six. The reads
 * name the primary's files (mes_raw_plan picks the replica). t[]: the tensors by part, for the audit. 0 = a tensor
 * is missing, not its window's size, or its rows not at a word: no reads for this expert. */
static int mes_raw_layout(MesStore *st, int layer, int eid, VktRawPlan *p, const st_tensor **t) {
    MesRead rd[MES_PARTS];
    int64_t cap[MES_PARTS];
    int order[MES_PARTS], ok = st->locate(st->ctx, layer, eid, rd, 0) == MES_PARTS;
    for (int i = 0; ok && i < MES_PARTS; i++) { t[rd[i].part] = rd[i].t; cap[rd[i].part] = rd[i].cap; }
    for (int k = 0; ok && k < MES_PARTS; k++) {
        int at = k;
        ok = t[k]->nbytes == cap[k] && (k % 2 || t[k]->off % 4 == 0);
        while (ok && at > 0 && (t[order[at - 1]]->fd > t[k]->fd ||
                                (t[order[at - 1]]->fd == t[k]->fd && t[order[at - 1]]->off > t[k]->off))) {
            order[at] = order[at - 1];
            at--;
        }
        order[at] = k;
    }
    memset(p, 0, sizeof *p);
    for (int i = 0; ok && i < MES_PARTS; i++) {
        const st_tensor *x = t[order[i]];
        const uint64_t lo = (uint64_t)x->off & ~(uint64_t)4095;
        const uint64_t hi = ((uint64_t)x->off + (uint64_t)x->nbytes + 4095) & ~(uint64_t)4095;
        const uint64_t size = (uint64_t)st->S->sizes[st_fidx(st->S, x->fd)];
        VktRawRead *r = p->nread ? &p->read[p->nread - 1] : NULL;
        if (r && r->fd == x->fd && lo <= r->file_off + r->len) {
            if (hi > r->file_off + r->len) r->len = hi - r->file_off;
        } else {
            const uint64_t at = r ? r->at + r->len : 0;
            r = &p->read[p->nread++];
            *r = (VktRawRead){.fd = x->fd, .file_off = lo, .len = hi - lo, .at = at};
        }
        r->need = r->file_off + r->len > size ? size - r->file_off : r->len;   /* the last tensor ends the file */
        if (order[i] % 2) p->scales[order[i] / 2] = r->at + ((uint64_t)x->off - r->file_off);
        else p->rows[order[i] / 2] = r->at + ((uint64_t)x->off - r->file_off);
    }
    return ok;
}

static int mes_raw_cmp(const void *a, const void *b) {
    const int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return x < y ? -1 : x > y;
}

/* The start-up audit of the experts' layout, from the index alone (no read): how many experts are one span of one
 * shard, how far apart their tensors are otherwise, and the reads mes_raw_layout makes of them. Sets the slot's
 * size; returns how many experts have reads. */
static int mes_raw_audit(MesStore *st) {
    const int all = st->n_main * st->n_experts;
    int64_t *span = mes_alloc((size_t)all * 3 * sizeof(int64_t), "layout audit"), *gap = span + all, *rd = gap + all;
    int one_shard = 0, one_span = 0, laid = 0, n = 0, reads[MES_PARTS + 1] = {0};
    int64_t payload = 0;
    for (int k = 0; k < MES_PARTS; k++) payload += st->part_bytes[k];
    st->raw.slot = 0;
    for (int l = 0; l < st->n_main; l++) {
        for (int e = 0; e < st->n_experts; e++) {
            const st_tensor *t[MES_PARTS];
            VktRawPlan p;
            if (mes_raw_layout(st, l, e, &p, t)) {
                int64_t lo = t[0]->off, hi = t[0]->off + t[0]->nbytes, bytes = 0;
                int same = 1;
                for (int k = 1; k < MES_PARTS; k++) {
                    same = same && t[k]->fd == t[0]->fd;
                    if (t[k]->off < lo) lo = t[k]->off;
                    if (t[k]->off + t[k]->nbytes > hi) hi = t[k]->off + t[k]->nbytes;
                }
                for (int i = 0; i < p.nread; i++) bytes += (int64_t)p.read[i].len;
                if ((size_t)bytes > st->raw.slot) st->raw.slot = (size_t)bytes;
                laid++; reads[p.nread]++;
                one_shard += same; one_span += same && hi - lo == payload;
                if (same) { span[n] = hi - lo; gap[n] = hi - lo - payload; rd[n] = bytes; n++; }
            }
        }
    }
    qsort(span, (size_t)n, sizeof(int64_t), mes_raw_cmp);
    qsort(gap, (size_t)n, sizeof(int64_t), mes_raw_cmp);
    qsort(rd, (size_t)n, sizeof(int64_t), mes_raw_cmp);
    fprintf(stderr, "%s vramio: layout of %d routed experts of %.2f MB: %d have their six tensors at the config's "
                    "sizes with rows at a word, %d in one shard, %d as one contiguous span", st->tag, all,
            payload / 1e6, laid, one_shard, one_span);
    if (n) fprintf(stderr, "; in one shard the span is %.2f MB at the median (%.2f to %.2f) with %.2f MB of other "
                           "tensors inside (%.2f to %.2f)", span[n / 2] / 1e6, span[0] / 1e6, span[n - 1] / 1e6,
                   gap[n / 2] / 1e6, gap[0] / 1e6, gap[n - 1] / 1e6);
    fprintf(stderr, "; block-aligned reads an expert:");
    for (int k = 1; k <= MES_PARTS; k++) if (reads[k]) fprintf(stderr, " %d experts with %d", reads[k], k);
    if (n) fprintf(stderr, ", %.2f MB read at the median", rd[n / 2] / 1e6);
    fprintf(stderr, "; a slot takes %.2f MB\n", st->raw.slot / 1e6);
    free(span);
    return laid;
}

/* Which replicas' shards qualify, and the drive each replica is on; returns how many shards do. */
static int mes_raw_replicas(MesStore *st) {
    shards *S = st->S;
    dev_t seen[MES_MIR_REPS];
    int nseen = 0, total = 0;
    for (int rep = 0; rep < st->nrep; rep++) {
        const char *fs = "no shard";
        int have = 0, good = 0;
        st->raw.drive[rep] = 0;
        for (int i = 0; i < S->nfd; i++) {
            const int fd = st_fd_rep(S, S->fds[i], rep);
            struct statfs sf;
            struct stat sb;
            st->raw.ok[rep][i] = 0;
            if (fd >= 0 && fstatfs(fd, &sf) == 0 && fstat(fd, &sb) == 0) {
                int flags = 0, d = 0;
                const int ext4 = sf.f_type == EXT4_SUPER_MAGIC, btrfs = sf.f_type == BTRFS_SUPER_MAGIC;
                const int nocow = btrfs && ioctl(fd, FS_IOC_GETFLAGS, &flags) == 0 && (flags & FS_NOCOW_FL);
                if (!have++) {   /* the replica's drive: the device of its first shard */
                    while (d < nseen && seen[d] != sb.st_dev) d++;
                    if (d == nseen) seen[nseen++] = sb.st_dev;
                    st->raw.drive[rep] = d % VKT_RAW_DRIVES;
                }
                fs = ext4 ? "ext4" : nocow ? "btrfs, no copy-on-write" : btrfs ? "btrfs with checksums"
                                                                               : "a file system not measured";
                st->raw.ok[rep][i] = (uint8_t)((ext4 || nocow) && st_direct_fd_rep(S, S->fds[i], rep) >= 0);
                good += st->raw.ok[rep][i];
            }
        }
        fprintf(stderr, "%s vramio: %s%.0d (%s): %d of its %d shards qualify for reads into the device's memory%s\n",
                st->tag, rep ? "mirror " : "the primary", rep, fs, good, have,
                good ? "" : ": its experts are read from a replica that does, or go through RAM");
        total += good;
    }
    return total;
}

/* The switch at start-up: the audit, the replicas, and whether the tier gets the plans. */
static int mes_raw_start(MesStore *st) {
    const char *e = getenv("COLI_VK_VRAMIO");
    int on = e && *e && *e != '0' && st->S->nfd <= 512;
    if (on) {
        const int laid = mes_raw_audit(st), good = mes_raw_replicas(st);
        on = laid > 0 && good > 0;
        if (!on) fprintf(stderr, "%s vramio: %s: every streamed expert goes through RAM as before\n", st->tag,
                         laid ? "no replica qualifies" : "no expert's tensors are laid out for it");
    }
    return on;
}

static int mes_raw_share(const MesStore *st, int r) { return st->cut[r] - (r ? st->cut[r - 1] : 0); }

/* A qualifying replica that holds `shard`, by the routing's hash over those replicas' shares; -1 = none. */
static int mes_raw_other(const MesStore *st, int layer, int eid, int shard) {
    const uint32_t h = (uint32_t)(layer * st->epl + eid) * 2654435761u;
    int total = 0, pick = -1;
    for (int r = 0; r < st->nrep; r++) if (st->raw.ok[r][shard]) total += mes_raw_share(st, r);
    int hv = total > 0 ? (int)((h >> 8) % (uint32_t)total) : 0;
    for (int r = 0; pick < 0 && r < st->nrep; r++) {
        const int share = st->raw.ok[r][shard] ? mes_raw_share(st, r) : 0;
        if (hv < share) pick = r;
        hv -= share;
    }
    return pick;
}

/* The expert's reads as the primary's files name them, and for each its shard and the replica that qualifies for
 * it: the one the routing picks, else another by the same hash. 0 = no reads, or a shard no replica has. */
static int mes_raw_pick(MesStore *st, int layer, int eid, VktRawPlan *p, int *rep, int *shard) {
    const st_tensor *t[MES_PARTS];
    const int want = mes_route(st, layer, eid);
    int ok = layer >= 0 && layer < st->n_main && mes_raw_layout(st, layer, eid, p, t);
    for (int i = 0; ok && i < p->nread; i++) {
        shard[i] = st_fidx(st->S, p->read[i].fd);
        rep[i] = st->raw.ok[want][shard[i]] ? want : mes_raw_other(st, layer, eid, shard[i]);
        ok = rep[i] >= 0;
    }
    return ok;
}

/* The reads' files and drives are their replicas' from here. The per-drive counts take them here: a plan the tier
 * accepts is read. */
static void mes_raw_name(MesStore *st, VktRawPlan *p, const int *rep, const int *shard) {
    for (int i = 0; i < p->nread; i++) {
        VktRawRead *r = &p->read[i];
        r->fd = st_direct_fd_rep(st->S, st->S->fds[shard[i]], rep[i]);
        r->drive = st->raw.drive[rep[i]];
        __atomic_fetch_add(&st->mir_bytes[rep[i]], r->need, __ATOMIC_RELAXED);
        __atomic_fetch_add(&st->mir_nread[rep[i]], 1, __ATOMIC_RELAXED);
    }
}

/* VktConfig.raw_plan: the expert's reads, each from a replica that qualifies. */
static int mes_raw_plan(MesStore *st, int layer, int eid, VktRawPlan *p) {
    int rep[VKT_RAW_READS], shard[VKT_RAW_READS];
    const int ok = mes_raw_pick(st, layer, eid, p, rep, shard);
    if (ok) mes_raw_name(st, p, rep, shard);
    return ok;
}

/* VktConfig.raw_stripe: the same reads, the largest cut into a piece for each replica that qualifies for its
 * shard, so the drives deliver one expert together (the replicas hold the same bytes at the same offsets). The
 * pieces are whole blocks in the order of the replicas, sized so each replica's bytes of the expert follow its
 * share of the routing (the weights of COLI_DISK_WEIGHTS), the expert's other reads counted to the replica that has
 * them. One replica that qualifies, or a read too short to cut: mes_raw_plan's reads. */
static int mes_raw_stripe(MesStore *st, int layer, int eid, VktRawPlan *p) {
    int rep[VKT_RAW_READS], shard[VKT_RAW_READS], q[MES_MIR_REPS], big = 0, nq = 0, wsum = 0;
    const int ok = mes_raw_pick(st, layer, eid, p, rep, shard);
    uint64_t total = 0, other[MES_MIR_REPS] = {0};
    for (int i = 0; ok && i < p->nread; i++) if (p->read[i].len > p->read[big].len) big = i;
    for (int r = 0; ok && r < st->nrep && nq < VKT_RAW_READS - p->nread + 1; r++) {
        if (st->raw.ok[r][shard[big]] && mes_raw_share(st, r) > 0) { q[nq++] = r; wsum += mes_raw_share(st, r); }
    }
    for (int i = 0; ok && i < p->nread; i++) {
        total += p->read[i].len;
        if (i != big) other[rep[i]] += p->read[i].len;
    }
    if (ok && nq > 1 && p->read[big].len / 4096 >= (uint64_t)nq) {
        const VktRawRead b = p->read[big];
        const int sh = shard[big];
        uint64_t left = b.len / 4096, off = 0;
        int at = big;
        for (int j = 0; j < nq; j++) {
            const double tgt = (double)total * mes_raw_share(st, q[j]) / wsum - (double)other[q[j]];
            uint64_t nb = j == nq - 1 ? left : tgt > 0 ? (uint64_t)(tgt / 4096.0 + 0.5) : 0;
            if (nb > left) nb = left;
            if (nb) {
                const uint64_t len = nb * 4096, need = b.need > off ? b.need - off : 0;
                if (at != big) {   /* a piece more: the reads behind it move up */
                    for (int i = p->nread; i > at; i--) {
                        p->read[i] = p->read[i - 1]; rep[i] = rep[i - 1]; shard[i] = shard[i - 1];
                    }
                    p->nread++;
                }
                p->read[at] = (VktRawRead){.fd = b.fd, .file_off = b.file_off + off, .len = len,
                                           .need = need < len ? need : len, .at = b.at + off};
                rep[at] = q[j]; shard[at] = sh;
                at++;
                off += len; left -= nb;
            }
        }
    }
    if (ok) mes_raw_name(st, p, rep, shard);
    return ok;
}
#endif

#endif

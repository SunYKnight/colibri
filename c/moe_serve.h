/* moe_serve.h — the serve protocol of a MoE engine whose state is caches indexed by position.
 *
 * Serving a conversation does not depend on what a layer computes: the protocol loop (serve_codec.h's frames), a
 * request's prompt (the tokenizer, the context budget, the reuse of the state the engine holds, the checkpoints
 * a prompt restores, ACCEPT, a prefill a STOP or CANCEL ends between two layers, the logprobs echo, the pins), the
 * decode loop (sampling, the end-of-sequence ids, CANCEL and STOP between two tokens), the checkpoints kept across
 * a restart (<env>_STATE_FILE), the reply prefilled in idle time (<env>_IDLE_REPLY), several conversations decoded
 * at once (KV_SLOTS) and the dashboard's lines (EMAP, HITS, PROF). DeepSeek V4.1 (deepseek_v41.c) and ERNIE 5.5
 * (ernie55.c) share it.
 *
 * What the engine supplies (MsEngine): its expert store (whose env prefix names the settings below, and whose
 * cache and counters the dashboard and the turn's I/O lines read), the record of what its state holds (kv_prefix),
 * the sizes, and the calls on its state:
 *   - forward (a decode step), prefill (a prompt, which polls g_coli_prompt_break between its layers and leaves
 *     its position and record unmoved when stopped), prefill_rows (a prompt with every row's logits), reset
 *   - a checkpoint of its caches: ckpt_new (storage for one, NULL when unaffordable), ckpt_store (the state
 *     after `len` positions into it), ckpt_restore (the state back from it), ckpt_io (its part of a state file
 *     slot, both directions, refusing what it cannot hold) and fingerprint (its cache geometry)
 *   - optional hooks, NULL where the engine has nothing to add: live_reuse (whether the held state answers a prompt
 *     that extends it), an image prefill, a decode step that drafts (advance), a conversation parked beside a short
 *     request, the turn's own statistics and profile, and the KV_SLOTS pair (bind a slot, a step over several)
 *
 * Environment, <env> being the store's prefix (V41, E55): PREFIX_CACHE (1: the checkpoints), CKPT_MIN (512, the
 * smallest system prefix kept, and a turn-end state no shorter prompt replaces), CKPT_ROLL (1: the state at the
 * last prompt's end), IDLE_REPLY (0), IDLE_REPLY_MAX
 * (4096 rows), PREFIX_LOG (logs the checkpoints), STATE_FILE (the checkpoints across a restart); the shared
 * COLI_PREFIX_LOG, COLI_PIN_SLOTS, SEED and KV_SLOTS (read by the engine, which passes MsEngine.slots).
 *
 * Header-only, as the engines' other shared parts: an engine is one translation unit. */
#ifndef MOE_SERVE_H
#define MOE_SERVE_H

#include <stdarg.h>
#include <math.h>
#include <errno.h>
/* Windows has no <sys/resource.h>; compat.h supplies getrusage over GetProcessMemoryInfo. */
#if defined(__APPLE__) || defined(__linux__) || defined(__FreeBSD__)
#include <sys/resource.h>
#endif
#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif
#include "moe_expert_store.h"
#include "json.h"
#include "tok.h"
#include "serve_codec.h"
#include "serve_poll.h"
#include "kv_prefix.h"
#include "pin_pool.h"
#include "prompt_break.h"
#include "route_trace.h"   /* coli_rt_term_arm: SIGTERM ends the serve loop through its save */

/* A request's prompt in parts, for an engine that profiles where its wall time goes (MsEngine.prof_in). */
enum { MS_PROF_TOK, MS_PROF_PREFIX, MS_PROF_CKPT };

/* One routine for both directions of a state file, so the reader cannot drift from the writer. */
typedef struct { FILE *f; int writing, ok; } MsIo;

static void ms_io(MsIo *io, void *p, size_t bytes) {
    if (io->ok && bytes)
        io->ok = (io->writing ? fwrite(p, 1, bytes, io->f) : fread(p, 1, bytes, io->f)) == bytes;
}

static uint64_t ms_fnv(uint64_t h, const void *data, size_t n) {
    const unsigned char *b = (const unsigned char *)data;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

/* When a request was accepted, and the counters then: DONE, PROF and the turn's stderr report its share. */
typedef struct {
    double turn_started, disk0, expert0, attn0, engram0;
    uint64_t forwards0, hits0, miss0, ebytes0;
    uint64_t mir_bytes0[MES_MIR_REPS], mir_reads0[MES_MIR_REPS];
    int n_prompt, budget;
} MsReq;

/* A lone turn's counters once its prompt was read: its decode's share is the rest. */
typedef struct {
    MsReq rq;
    uint64_t prefill_bytes, prefill_miss, prefill_fwd;
    double prefill_disk, prefill_expert, prefill_wall, prefill_attn, prefill_engram;
} MsTurn;

typedef struct MsEngine {
    void *ctx;
    MesStore *es;
    kv_prefix *kvp;              /* what the state holds; under KV_SLOTS the bound conversation's */
    const char *tag;             /* the engine's log prefix, "[v41]" */
    const char *state_magic;     /* 8 bytes opening its state file */
    const char *eos_extra;       /* a file beside config.json whose eos_token_id also ends a reply, or NULL */
    int vocab, max_positions;
    int emap_rows, emap_cols;    /* the dashboard's grid: the layers and their routed experts */
    int slots;                   /* KV_SLOTS: the conversations decoded at once */
    int image_floats;            /* the floats of one image patch, 0 without a vision tower */
    const double *t_expert, *t_attn, *t_engram;   /* PROF's seconds; NULL counts none */
    const uint64_t *forwards;

    void (*forward)(void *ctx, const int *ids, int n, float *logits);
    void (*prefill)(void *ctx, const int *ids, int n, float *logits);
    void (*prefill_rows)(void *ctx, const int *ids, int n, float *rows);
    void (*reset)(void *ctx, int rows);   /* rows >= 0: only what positions [0, rows) reach (a parked state) */
    void *(*ckpt_new)(void *ctx);
    void (*ckpt_store)(void *ctx, void *k, int len);
    void (*ckpt_restore)(void *ctx, const void *k, int len);
    void (*ckpt_io)(void *ctx, void *k, int len, MsIo *io);
    uint64_t (*fingerprint)(void *ctx, uint64_t h);

    int (*live_reuse)(void);
    /* the image's rows ready for this prompt (1), or answered without it (0); image_end frees them */
    int (*image_begin)(void *ctx, const int *ids, int n, const float *patches, int grid_h, int grid_w);
    void (*image_prefill)(void *ctx, const int *ids, int n, float *logits);
    void (*image_end)(void *ctx);
    /* a lone turn: turn_begin once its prompt is read; advance instead of a decode step (the extra tokens it
     * committed, *extra pointing at them); turn_end after its last token; turn_done after its DONE and PROF */
    void (*turn_begin)(void *ctx);
    int (*advance)(void *ctx, int token, int room, float temperature, float top_p, float *logits,
                   const int **extra);
    void (*turn_end)(void *ctx, const MsTurn *t);
    void (*turn_done)(void *ctx, uint64_t hits, uint64_t miss);
    void (*prompt_begin)(void *ctx);
    int (*prof_in)(void *ctx, int part);
    void (*prof_out)(void *ctx, int was);
    void (*prof_report)(void *ctx, int n_prompt, int rows);
    /* an idle prefill's counters: kept (begin 1) and put back (0), so the next turn's lines are its own */
    void (*quiet)(void *ctx, int begin);
    int (*park)(void *ctx, int n_prompt, int max_tokens);   /* the rows kept apart, 0: not parked */
    void (*unpark)(void *ctx);
    int (*parked)(void *ctx);
    int (*on_device)(void *ctx, int layer, int expert);     /* EMAP's device tier */
    void (*bind)(void *ctx, int slot);
    void (*forward_rows)(void *ctx, const int *slots, const int *ids, int n, float *logits);
} MsEngine;

/* A checkpoint: the ids it was built from and the engine's copy of its caches. */
typedef struct { int valid, len; int *ids; void *eng; } MsCkpt;

typedef struct { float *data; int h, w; } MsImage;   /* an IMAGE waiting for its SUBMIT */

static struct {
    const MsEngine *e;
    /* System-prefix checkpoint: clients re-render their replies, so strict-prefix reuse misses the unchanged
     * prefix. One conversation's state per process: with KV_SLOTS > 1 the checkpoints stay off. */
    MsCkpt ckpt;
    /* The state at the end of the last prompt: a client appends to its conversation, so the next prompt usually
     * starts with the whole previous one and only the reply and the new message need a prefill. */
    MsCkpt roll;
    /* The state after the last reply as the gateway rendered it (<env>_IDLE_REPLY). Kept beside roll, not in its
     * place: a client that sends the reply back in another form still starts from the prompt's end. */
    MsCkpt idle;
    int *cold, cold_len;     /* the previous cold prompt: its LCP is the boundary */
    int dirty;               /* a checkpoint changed since the state file was written */
    ColiPinPool pins;        /* piu scatti annidati, vedi pin_pool.h */
    const float *pin_logit;
    int pin_use_logit;
    Tok *log_tok;            /* the request's tokenizer, for COLI_PREFIX_LOG */
} g_ms;

static const ColiServeWireProfile ms_wire = {
    .max_header_bytes = 511,
    .max_payload_bytes = 1u << 24,
    .max_tokens = 1 << 20,
    .require_exact_lf = 1,
    .require_finite_sampling = 1,
    /* The codec reads the prefix hint (field 9) only if field 8 is allowed; with no extension payload it must be 0. */
    .allow_extension_bytes = 1,
    .max_extension_bytes = 0,
    .allow_prefix_hint = 1,
    .allow_idle = 1,   /* <env>_IDLE_REPLY: the gateway's reply to prefill between two requests */
};

static double ms_rss_gb(void) {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
#ifdef __APPLE__
    return usage.ru_maxrss / 1e9;
#else
    return usage.ru_maxrss / 1e6;
#endif
}

static double ms_count(const double *v) { return v ? *v : 0.0; }

/* ------------------------------------------------------------- sampling ---- */

static int ms_argmax(const float *values, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (values[i] > values[best]) best = i;
    return best;
}

typedef struct { float p; int id; } MsProb;
/* Descending probability, then ascending id: a total order, so the kept prefix does not depend on the sort. */
static int ms_prob_desc(const void *a, const void *b) {
    const MsProb *x = a, *y = b;
    if (x->p != y->p) return (y->p > x->p) - (x->p > y->p);
    return (x->id > y->id) - (x->id < y->id);
}

#define MS_SAMPLE_HEAD 1024   /* candidates ranked before falling back to the whole vocabulary */

/* rank[0..m) := the m best of the vocabulary under ms_prob_desc, best first; a min-heap keeps the running m. */
static void ms_sample_head(const float *p, int vocab, MsProb *rank, int m) {
    for (int i = 0; i < vocab; i++) {
        MsProb v = {p[i], i};
        int at = -1;
        if (i < m) {
            at = i;
            while (at > 0 && ms_prob_desc(&v, &rank[(at - 1) / 2]) > 0) {
                rank[at] = rank[(at - 1) / 2];
                at = (at - 1) / 2;
            }
        } else if (ms_prob_desc(&v, &rank[0]) < 0) {
            at = 0;
            int kid = 1, settled = 0;
            while (!settled && kid < m) {
                if (kid + 1 < m && ms_prob_desc(&rank[kid + 1], &rank[kid]) > 0) kid++;
                if (ms_prob_desc(&rank[kid], &v) > 0) { rank[at] = rank[kid]; at = kid; kid = 2 * at + 1; }
                else settled = 1;
            }
        }
        if (at >= 0) rank[at] = v;
    }
    qsort(rank, (size_t)m, sizeof(MsProb), ms_prob_desc);
}

static int ms_sample(const float *logits, int vocab, float temperature, float top_p) {
    if (temperature <= 0.0f) return ms_argmax(logits, vocab);
    MsProb *rank = mes_alloc((size_t)vocab * sizeof(MsProb), "sampling");
    float *prob = mes_alloc((size_t)vocab * sizeof(float), "sampling probabilities");
    float top = logits[0];
    for (int i = 1; i < vocab; i++) if (logits[i] > top) top = logits[i];
    double total = 0.0;
    for (int i = 0; i < vocab; i++) {
        prob[i] = expf((logits[i] - top) / temperature);
        total += prob[i];
    }
    double cut = (top_p > 0.0f && top_p < 1.0f) ? top_p * total : total, kept = 0.0;
    /* A nucleus is usually a handful of tokens: sorting all 129k per token cost ~10 ms. Rank the best
     * MS_SAMPLE_HEAD first; only a nucleus wider than that sorts the whole vocabulary, in the same order. */
    int m = cut < total && vocab > MS_SAMPLE_HEAD ? MS_SAMPLE_HEAD : vocab, n = 0;
    if (m < vocab) ms_sample_head(prob, vocab, rank, m);
    while (n < m && kept < cut) kept += rank[n++].p;
    if (m == vocab || kept < cut) {
        for (int i = 0; i < vocab; i++) { rank[i].p = prob[i]; rank[i].id = i; }
        qsort(rank, (size_t)vocab, sizeof(MsProb), ms_prob_desc);
        n = 0; kept = 0.0;
        while (n < vocab && kept < cut) kept += rank[n++].p;
    }
    double draw = ((double)rand() / RAND_MAX) * kept, acc = 0.0;
    int pick = rank[0].id;
    for (int i = 0; i < n; i++) { acc += rank[i].p; if (acc >= draw) { pick = rank[i].id; break; } }
    free(prob); free(rank);
    return pick;
}

/* The probability `ms_sample` would give this token: the same temperature, the same top-p truncation, zero if the
 * token falls outside the kept set. A greedy drafter proposes with probability 1, so accepting with probability
 * p(draft) is exactly the speculative-sampling rule, and on a rejection the residual distribution is this one with
 * the rejected token removed -- which is what banning it in the row does. */
static double ms_accept_prob(const float *logits, int vocab, float temperature, float top_p, int token) {
    MsProb *rank = mes_alloc((size_t)vocab * sizeof(MsProb), "spec sampling");
    float top = logits[0];
    for (int i = 1; i < vocab; i++) if (logits[i] > top) top = logits[i];
    double total = 0.0;
    for (int i = 0; i < vocab; i++) {
        float p = expf((logits[i] - top) / temperature);
        total += p;
        rank[i].p = p; rank[i].id = i;
    }
    qsort(rank, (size_t)vocab, sizeof(MsProb), ms_prob_desc);
    double cut = (top_p > 0.0f && top_p < 1.0f) ? top_p * total : total, kept = 0.0;
    int n = 0;
    while (n < vocab && kept < cut) kept += rank[n++].p;
    double probability = 0.0;
    for (int i = 0; i < n; i++) if (rank[i].id == token) { probability = rank[i].p / kept; break; }
    free(rank);
    return probability;
}

/* ------------------------------------------------------------ the lines ---- */

static void ms_line(const char *format, ...) {
    va_list args;
    va_start(args, format);
    vfprintf(stdout, format, args);
    va_end(args);
    fflush(stdout);
}

/* --- the dashboard's four lines -------------------------------------------
 * Same bytes colibri.c emits, so the gateway parses this engine like any other:
 *   EMAP rows cols hex   the grid, after READY and STAT and after every turn
 *   HITS rows cols hex   the experts a turn routed, after DONE next to PROF
 *   PROF ...             wall, tokens, disk, wait, matmul, attention, head, forwards
 * Rows are the layers, columns the routed experts. */
static void ms_emap(const MsEngine *e) {
    int rows = e->emap_rows, cols = e->emap_cols;
    char *hex = mes_alloc((size_t)rows * cols * 2 + 1, "emap");
    int w = 0;
    for (int i = 0; i < rows; i++) {
        const MesCache *cache = &e->es->cache[i];
        for (int x = 0; x < cols; x++) {
            int resident = 0;
            for (int k = 0; k < cache->n; k++) if (cache->slot[k].eid == x) { resident = 1; break; }
            int byte = resident << 6;    /* tier in bits 6-7; no usage counter here, heat 0 */
            if (e->on_device && e->on_device(e->ctx, i, x)) byte = 2 << 6;   /* on the GPU */
            hex[w++] = "0123456789abcdef"[byte >> 4];
            hex[w++] = "0123456789abcdef"[byte & 15];
        }
    }
    hex[w] = 0;
    ms_line("EMAP %d %d %s\n", rows, cols, hex);
    free(hex);
}

static void ms_hits(const MsEngine *e) {
    int rows = e->emap_rows, cols = e->emap_cols, nb = (rows * cols + 7) / 8;
    uint8_t *bitmap = mes_alloc((size_t)nb, "hits bitmap");
    memset(bitmap, 0, (size_t)nb);
    int bit = 0;
    for (int i = 0; i < rows; i++)
        for (int x = 0; x < cols; x++, bit++)
            if (e->es->ehit && e->es->ehit[i][x]) {
                bitmap[bit >> 3] |= (uint8_t)(1 << (bit & 7));
                e->es->ehit[i][x] = 0;
            }
    char *hex = mes_alloc((size_t)nb * 2 + 1, "hits hex");
    int w = 0;
    for (int b = 0; b < nb; b++) {
        hex[w++] = "0123456789abcdef"[bitmap[b] >> 4];
        hex[w++] = "0123456789abcdef"[bitmap[b] & 15];
    }
    hex[w] = 0;
    ms_line("HITS %d %d %s\n", rows, cols, hex);
    free(hex); free(bitmap);
}

static void ms_prof(const MsEngine *e, const MsReq *rq, double wall, int emitted) {
    ms_line("PROF %.3f %d %d %.3f %.3f %.3f %.3f %.3f %llu\n", wall, rq->n_prompt, emitted, e->es->t_disk - rq->disk0,
            0.0, ms_count(e->t_expert) - rq->expert0, ms_count(e->t_attn) - rq->attn0,
            ms_count(e->t_engram) - rq->engram0, (unsigned long long)(*e->forwards - rq->forwards0));
}

/* A config file's eos_token_id, a number or a list: the ids that end a reply. */
static int ms_eos_file(const char *snap, const char *file, int *ids, int cap) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", snap, file);
    FILE *f = fopen(path, "rb");
    int n = 0;
    if (!f) return 0;
    fseek(f, 0, SEEK_END); long size = ftell(f); fseek(f, 0, SEEK_SET);
    char *text = mes_alloc((size_t)size + 1, "config");
    if (fread(text, 1, (size_t)size, f) == (size_t)size) {
        text[size] = 0;
        char *arena = NULL;
        jval *root = json_parse(text, &arena);
        if (root) {
            jval *eos = json_get(root, "eos_token_id");
            if (eos && eos->t == J_NUM && n < cap) ids[n++] = (int)eos->num;
            else if (eos && eos->t == J_ARR)
                for (int i = 0; i < eos->len && n < cap; i++) ids[n++] = (int)eos->kids[i]->num;
            json_free(root); free(arena);
        }
    }
    fclose(f); free(text);
    return n;
}

static int ms_eos(const MsEngine *e, const char *snap, int *ids, int cap) {
    int n = ms_eos_file(snap, "config.json", ids, cap);
    if (e->eos_extra) n += ms_eos_file(snap, e->eos_extra, ids + n, cap - n);
    return n;
}

/* max_tokens is a ceiling, as on V4 and Qwen (#1641). A score-only request may fill the context; generation needs
 * at least one free position. */
static int ms_budget(int prompt, int requested, int context, int logprobs) {
    if (prompt < 1 || prompt > context) return -1;
    int budget = requested > 0 ? requested : (logprobs > 0 ? 0 : 256);
    int room = context - prompt;
    if (budget > 0 && room == 0) return -1;
    return budget < room ? budget : room;
}

static void ms_echo(const char *id, int pos, int token, const float *lo, int V, int k, Tok *tokenizer) {
    char tail[1024]; coli_logprob_tail(tail, sizeof tail, lo, V, token, k);
    char piece[512]; int n = tok_decode(tokenizer, &token, 1, piece, (int)sizeof(piece));
    if (n < 0) n = 0;
    printf("ECHO %s %d %d%s\n", id, n, pos, tail);
    if (n > 0) fwrite(piece, 1, (size_t)n, stdout);
    fputc('\n', stdout); fflush(stdout);
}

/* ---------------------------------------------------------- checkpoints ---- */

static const char *ms_env(const char *name) { return mes_getenv(g_ms.e->es, name); }

/* <env>_PREFIX_CACHE=0 disables the checkpoints; <env>_PREFIX_LOG=1 logs them. */
static int ms_prefix_cache(void) {
    static int on = -1;
    if (on < 0) { const char *v = ms_env("PREFIX_CACHE"); on = v ? (atoi(v) != 0) : 1; }
    return on && g_ms.e->slots == 1;
}

static int ms_prefix_log(void) {
    static int on = -1;
    if (on < 0) on = ms_env("PREFIX_LOG") ? 1 : 0;
    return on;
}

/* <env>_CKPT_ROLL (default 1): also keep the state at the end of the last prompt (g_ms.roll), whatever its length:
 * a short conversation reads its whole transcript again each turn without it (a 94-token prompt at 18 tok/s is 5 s
 * before the first token). <env>_CKPT_MIN guards only a held roll of that length or more, which a shorter prompt
 * (a title, a side request) does not replace (ms_roll_takes). */
static int ms_ckpt_roll(void) {
    static int on = -1;
    if (on < 0) on = ms_env("CKPT_ROLL") ? atoi(ms_env("CKPT_ROLL")) != 0 : 1;
    return on && ms_prefix_cache();
}

/* <env>_IDLE_REPLY=1 (default 0): the reply a turn generated is prefilled before the next request asks for it. A
 * follow-up prompt is the previous prompt, the reply as the client sends it back, and the new message; restored at
 * the previous prompt's end it reads the reply again before its own text (221 of 746 rows in a measured turn). The
 * gateway knows how its template renders that reply, so it sends the text once the turn is over (SUBMIT idle=1,
 * ms_idle_prefill): a resumed prefill from a checkpoint, the computation the next request would have run, never
 * the state the decode left. The gateway reads the same variable; the checkpoint costs its rows a third time in
 * RAM. <env>_IDLE_REPLY_MAX: the most rows one idle prefill reads (default 4096). */
static int ms_idle_reply(void) {
    static int on = -1;
    if (on < 0) on = ms_env("IDLE_REPLY") ? atoi(ms_env("IDLE_REPLY")) != 0 : 0;
    return on && ms_ckpt_roll();
}

static int ms_idle_reply_max(void) {
    static int n = -1;
    if (n < 0) {
        const char *v = ms_env("IDLE_REPLY_MAX");
        n = v && atoi(v) > 0 ? atoi(v) : 4096;
    }
    return n;
}

static int ms_ckpt_min(void) {
    static int n = -1;
    if (n < 0) {
        const char *v = ms_env("CKPT_MIN");
        n = v ? atoi(v) : 512;
        if (n < 64) n = 64;
    }
    return n;
}

/* Whether the prompt that just ran replaces the turn-end state: not a short request parked beside the
 * conversation, nor a prompt shorter than <env>_CKPT_MIN in place of a roll at least that long. */
static int ms_roll_takes(int n_prompt, int parked) {
    return ms_ckpt_roll() && !parked &&
           (n_prompt >= ms_ckpt_min() || !g_ms.roll.valid || g_ms.roll.len < ms_ckpt_min());
}

/* Allocates once so stores are memcpys; returns 0 when unaffordable, which disables the feature. */
static int ms_ckpt_alloc(MsCkpt *k) {
    const MsEngine *e = g_ms.e;
    if (!k->ids) k->ids = calloc((size_t)e->max_positions, sizeof(int));
    if (k->ids && !k->eng) k->eng = e->ckpt_new(e->ctx);
    return k->ids && k->eng;
}

/* Everything a position depends on is copied, because a partial restore gives wrong answers, not slow ones. */
static void ms_ckpt_store(MsCkpt *k, const int *ids, int len) {
    const MsEngine *e = g_ms.e;
    if (!ms_prefix_cache() || len <= 0 || len > e->max_positions) return;
    if (!ms_ckpt_alloc(k)) return;
    e->ckpt_store(e->ctx, k->eng, len);
    memcpy(k->ids, ids, (size_t)len * sizeof(int));
    k->len = len;
    k->valid = 1;
    g_ms.dirty = 1;
    if (ms_prefix_log())
        fprintf(stderr, "[PREFIX] stored %d tokens%s\n", len,
                k == &g_ms.roll ? " (turn end)" : k == &g_ms.idle ? " (idle reply)" : "");
}

/* Restore the snapshot if the prompt starts with it; returns the positions to skip, 0 to prefill from scratch. */
static int ms_ckpt_restore(MsCkpt *k, const int *ids, int n) {
    const MsEngine *e = g_ms.e;
    if (!ms_prefix_cache() || !k->valid || k->len <= 0) return 0;
    if (k->len >= n) return 0;                 /* nothing left to feed */
    if (memcmp(k->ids, ids, (size_t)k->len * sizeof(int)) != 0) return 0;
    e->ckpt_restore(e->ctx, k->eng, k->len);
    kv_prefix_clear(e->kvp);
    kv_prefix_record(e->kvp, ids, 0, k->len);
    return k->len;
}

/* The longest checkpoint the ids start with and leave a tail after; NULL when none does. */
static MsCkpt *ms_ckpt_longest(const int *ids, int n) {
    MsCkpt *all[3] = { &g_ms.idle, &g_ms.roll, &g_ms.ckpt }, *best = NULL;
    for (int i = 0; i < 3; i++) {
        MsCkpt *k = all[i];
        if (k->valid && k->len > 0 && k->len < n && (!best || k->len > best->len) &&
            !memcmp(k->ids, ids, (size_t)k->len * sizeof(int))) best = k;
    }
    return best;
}

/* Boundary = longest common prefix with the previous cold prompt, where the fixed template ends; 0 if not worth it. */
static int ms_ckpt_plan(const int *ids, int n) {
    if (!ms_prefix_cache()) return 0;
    int at = 0;
    if (g_ms.cold) {
        int limit = g_ms.cold_len < n ? g_ms.cold_len : n;
        while (at < limit && g_ms.cold[at] == ids[at]) at++;
    }
    if (!g_ms.cold) g_ms.cold = calloc((size_t)g_ms.e->max_positions, sizeof(int));
    if (g_ms.cold) {
        memcpy(g_ms.cold, ids, (size_t)n * sizeof(int));
        g_ms.cold_len = n;
    }
    if (at < ms_ckpt_min() || at >= n - 8) return 0;
    if (g_ms.ckpt.valid && g_ms.ckpt.len == at &&
        !memcmp(g_ms.ckpt.ids, ids, (size_t)at * sizeof(int))) return 0;   /* already held */
    return at;
}

/* Gateway hint lets the first cold prompt capture; the byte offset counts only if it tokenizes to an id prefix. */
static int ms_ckpt_hint(Tok *tokenizer, const char *payload, int prefix_bytes, const int *ids, int n) {
    if (!ms_prefix_cache() || prefix_bytes <= 0 || n <= 0) return 0;
    int cap = n + 16;
    int *probe = calloc((size_t)cap, sizeof(int));
    if (!probe) return 0;
    int pn = tok_encode(tokenizer, payload, prefix_bytes, probe, cap);
    int at = 0;
    if (pn >= ms_ckpt_min() && pn < n - 8 && pn <= g_ms.e->max_positions &&
        !memcmp(probe, ids, (size_t)pn * sizeof(int))) at = pn;
    free(probe);
    if (at && g_ms.ckpt.valid && g_ms.ckpt.len == at &&
        !memcmp(g_ms.ckpt.ids, ids, (size_t)at * sizeof(int))) return 0;
    return at;
}

/* <env>_STATE_FILE=<path>: the checkpoints survive a restart, so an engine stopped to free RAM for another model
 * resumes a long conversation by reading its state instead of prefilling it again. Written after every turn that
 * stored a checkpoint (a cancelled one too) and on the way out (stdin's end, SIGTERM), read once at startup. The
 * header fingerprints the build, the model directory, config.json and the engine's cache geometry (--ctx
 * included): a mismatch discards the file, because a restore into a different state gives wrong answers, not slow
 * ones. Version 2 is version 1 with the idle reply as a third slot; it is written only while that slot holds a
 * state, so a file stays version 1 without <env>_IDLE_REPLY. */
#define MS_STATE_VERSION 1u
#define MS_STATE_VERSION_IDLE 2u

static const char *ms_state_path(void) {
    const char *p = ms_env("STATE_FILE");
    return p && *p ? p : NULL;
}

static uint64_t ms_state_fingerprint(const char *snap) {
    const MsEngine *e = g_ms.e;
    /* Any rebuild may change the arithmetic that produced a state, so a file belongs to one binary. */
    static const char build[] = __DATE__ " " __TIME__;
    uint64_t h = ms_fnv(1469598103934665603ULL, build, sizeof(build));
    h = ms_fnv(h, snap, strlen(snap));
    char path[1024];
    snprintf(path, sizeof(path), "%s/config.json", snap);
    FILE *f = fopen(path, "rb");
    if (f) {
        char buf[65536];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) h = ms_fnv(h, buf, n);
        fclose(f);
    }
    return e->fingerprint(e->ctx, h);
}

static void ms_state_slot(MsCkpt *k, MsIo *io) {
    const MsEngine *e = g_ms.e;
    int head[2] = { k->valid, k->len };
    ms_io(io, head, sizeof(head));
    if (!io->writing) {
        k->valid = 0;   /* until every byte of the slot is in */
        if (!io->ok || !head[0]) return;
        if (head[1] <= 0 || head[1] > e->max_positions || !ms_ckpt_alloc(k)) { io->ok = 0; return; }
        k->len = head[1];
    } else if (!k->valid) return;
    ms_io(io, k->ids, (size_t)k->len * sizeof(int));
    e->ckpt_io(e->ctx, k->eng, k->len, io);
    if (!io->writing && io->ok) k->valid = 1;
}

static void ms_state_save(const char *snap) {
    const char *path = ms_state_path();
    if (!path || !g_ms.dirty) return;
    g_ms.dirty = 0;
    double started = mes_now();
    char tmp[1100];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) { fprintf(stderr, "[STATE] cannot write %s: %s\n", tmp, strerror(errno)); return; }
#ifndef _WIN32
    chmod(tmp, 0600);   /* the state encodes the conversation */
#endif
    char magic[8];
    memcpy(magic, g_ms.e->state_magic, sizeof(magic));
    uint32_t version = g_ms.idle.valid ? MS_STATE_VERSION_IDLE : MS_STATE_VERSION;
    uint64_t fingerprint = ms_state_fingerprint(snap);
    MsIo io = { f, 1, 1 };
    ms_io(&io, magic, sizeof(magic));
    ms_io(&io, &version, sizeof(version));
    ms_io(&io, &fingerprint, sizeof(fingerprint));
    ms_state_slot(&g_ms.roll, &io);
    ms_state_slot(&g_ms.ckpt, &io);
    if (g_ms.idle.valid) ms_state_slot(&g_ms.idle, &io);
    long bytes = ftell(f);
    if (fflush(f) != 0) io.ok = 0;
#ifndef _WIN32
    /* rename() without it can leave a renamed but empty file after a power loss */
    if (io.ok && fsync(fileno(f)) != 0) io.ok = 0;
#endif
    if (fclose(f) != 0) io.ok = 0;
    if (!io.ok || rename(tmp, path) != 0) {
        fprintf(stderr, "[STATE] writing %s failed: %s\n", path, strerror(errno));
        remove(tmp);
        return;
    }
    char idle[32] = "";
    if (g_ms.idle.valid) snprintf(idle, sizeof(idle), " + %d idle", g_ms.idle.len);
    fprintf(stderr, "[STATE] saved %d + %d%s tokens (%.1f MB) in %.2fs\n", g_ms.roll.valid ? g_ms.roll.len : 0,
            g_ms.ckpt.valid ? g_ms.ckpt.len : 0, idle, bytes / 1e6, mes_now() - started);
}

static void ms_state_load(const char *snap) {
    const char *path = ms_state_path();
    if (!path || !ms_prefix_cache()) return;
    FILE *f = fopen(path, "rb");
    if (!f) {
        if (errno != ENOENT) fprintf(stderr, "[STATE] cannot read %s: %s\n", path, strerror(errno));
        return;
    }
    double started = mes_now();
    char magic[8] = { 0 };
    uint32_t version = 0;
    uint64_t fingerprint = 0;
    MsIo io = { f, 0, 1 };
    ms_io(&io, magic, sizeof(magic));
    ms_io(&io, &version, sizeof(version));
    ms_io(&io, &fingerprint, sizeof(fingerprint));
    const char *why = NULL;
    if (!io.ok || memcmp(magic, g_ms.e->state_magic, sizeof(magic)) != 0) why = "not a state file";
    else if (version != MS_STATE_VERSION && version != MS_STATE_VERSION_IDLE) why = "another format version";
    else if (fingerprint != ms_state_fingerprint(snap)) why = "another build, model or --ctx";
    else {
        ms_state_slot(&g_ms.roll, &io);
        ms_state_slot(&g_ms.ckpt, &io);
        /* the file's last slot: without the switch it stays unread */
        if (version == MS_STATE_VERSION_IDLE && ms_idle_reply()) ms_state_slot(&g_ms.idle, &io);
        if (!io.ok) { g_ms.roll.valid = g_ms.ckpt.valid = g_ms.idle.valid = 0; why = "truncated or damaged"; }
    }
    fclose(f);
    char idle[32] = "";
    if (g_ms.idle.valid) snprintf(idle, sizeof(idle), " + %d idle", g_ms.idle.len);
    if (why) fprintf(stderr, "[STATE] ignoring %s: %s\n", path, why);
    else fprintf(stderr, "[STATE] loaded %d + %d%s tokens in %.2fs\n", g_ms.roll.valid ? g_ms.roll.len : 0,
                 g_ms.ckpt.valid ? g_ms.ckpt.len : 0, idle, mes_now() - started);
}

/* ------------------------------------------------------------ a request ---- */

static int ms_prof_in(const MsEngine *e, int part) { return e->prof_in ? e->prof_in(e->ctx, part) : -1; }
static void ms_prof_out(const MsEngine *e, int was) { if (e->prof_out) e->prof_out(e->ctx, was); }

/* A lone request's prompt reads its STOP or CANCEL between two layers, the way its decode loop does between two
 * tokens: control 1 CANCEL, 2 STOP. The multiplexed loop owns its command stream and reads it between steps. */
static int ms_prompt_poll(ColiPromptBreak *b) {
    if (coli_rt_term_flag && !b->control) b->control = 2;   /* SIGTERM: the prompt stops, the held state is saved */
    while (!b->control && !b->eof && coli_serve_stdin_ready()) {
        ColiServeCommand control;
        ColiServeReadResult inner = coli_serve_read_command(stdin, &ms_wire, &control);
        if (inner == COLI_SERVE_READ_EOF) { b->eof = 1; break; }
        if (control.kind == COLI_SERVE_COMMAND_CANCEL && !strcmp(control.id, b->id)) b->control = 1;
        else if (control.kind == COLI_SERVE_COMMAND_STOP && !strcmp(control.id, b->id)) b->control = 2;
        else if (control.kind == COLI_SERVE_COMMAND_SUBMIT) coli_serve_write_error(stdout, control.id, "SLOT_BUSY");
        coli_serve_command_dispose(&control);
    }
    return b->control;
}

static void ms_decode_one(int id, unsigned char *out, int *n) {
    *n = g_ms.log_tok ? tok_decode(g_ms.log_tok, &id, 1, (char *)out, 255) : 0;
    if (*n < 0) *n = 0;
}

/* A request's prompt into the state the engine holds: its tokens and image, the budget, the prefix reuse and the
 * pins, ACCEPT, the prefill and its read-out. 1 with the logits after the prompt; 0 when the request ended here,
 * its ERROR written and its command disposed. The lone loop and the multiplexed one start every request here. */
static int ms_start(const MsEngine *e, Tok *tokenizer, ColiServeCommand *cmd, int *ids, float *logits,
                    MsImage *image, MsReq *rq, int lone) {
    double turn_started = mes_now();
    if (e->prompt_begin) e->prompt_begin(e->ctx);
    double disk0 = e->es->t_disk, expert0 = ms_count(e->t_expert), attn0 = ms_count(e->t_attn);
    double engram0 = ms_count(e->t_engram);
    uint64_t forwards0 = *e->forwards, hits0 = e->es->hits, miss0 = e->es->miss;
    uint64_t ebytes0 = e->es->expert_bytes;
    uint64_t mir_bytes0[MES_MIR_REPS], mir_reads0[MES_MIR_REPS];
    mes_mirror_mark(e->es, mir_bytes0, mir_reads0);
    int pw = ms_prof_in(e, MS_PROF_TOK);
    int n_prompt = tok_encode(tokenizer, (const char *)cmd->payload, (int)cmd->payload_bytes, ids,
                              e->max_positions + 1);
    ms_prof_out(e, pw);
    pw = ms_prof_in(e, MS_PROF_PREFIX);
    int budget = ms_budget(n_prompt, cmd->max_tokens, e->max_positions, cmd->logprobs);
    if (budget < 0) {
        char message[128];
        snprintf(message, sizeof(message), "CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d",
                 n_prompt, cmd->max_tokens, e->max_positions);
        coli_serve_write_error(stdout, cmd->id, n_prompt < 1 ? "EMPTY_PROMPT" : message);
        coli_serve_command_dispose(cmd); return 0;
    }
    if (cmd->max_tokens > budget)
        fprintf(stderr, "[serve] max_tokens %d clamped to %d (context %d - prompt %d); "
                        "raise CTX for longer answers\n",
                cmd->max_tokens, budget, e->max_positions, n_prompt);
    /* Decided BEFORE the reset, because the reset is what it decides about. A chat client resends the whole
     * transcript every turn; if this prompt begins with the ids the state was built from, that state already IS
     * the state at those positions, so only the tail is fed. Reuse is all or nothing -- nothing here can rewind
     * a window ring. An image refuses it outright: the placeholder ids describe the span but not the picture, and
     * the span's offsets are computed against the whole prompt. COLI_PREFIX_LOG=1 reports the decision. */
    int live = e->live_reuse && e->live_reuse();
    int reuse = 0;
    if (n_prompt >= 1 && live && !image->data) reuse = kv_prefix_reuse(e->kvp, ids, n_prompt);
    /* La fotografia si prova sempre: copre anche il caso in cui lo stato vivo e gia il prompt, dove senza di
     * essa il primo token fresco resterebbe senza predittore e quindi senza logprob. */
    g_ms.pin_use_logit = 0; g_ms.pin_logit = NULL;
    if (n_prompt >= 1 && !image->data) {
        /* Il piu profondo degli scatti valido: con due livelli annidati (istruzioni, istruzioni+domanda) vince il
         * secondo, e se le sue righe non ci sono piu si ripiega sul primo. */
        int ps = coli_pin_best(&g_ms.pins, ids, n_prompt);
        while (ps >= 0) {
            ColiPin *k = &g_ms.pins.slot[ps];
            /* Exact-length pins only: the window ring has overwritten the keys a rewind would read. */
            if (k->len == e->kvp->len && kv_prefix_holds(e->kvp, k->ids, k->len)) {
                kv_prefix_clear(e->kvp);
                kv_prefix_record(e->kvp, k->ids, 0, k->len);
                reuse = k->len;
                g_ms.pin_logit = k->logit; g_ms.pin_use_logit = k->logit != NULL;
                coli_pin_touch(&g_ms.pins, ps);
                break;
            }
            k->len = 0;
            ps = coli_pin_best(&g_ms.pins, ids, n_prompt);
        }
    }
    if (getenv("COLI_PREFIX_LOG")) {
        if (reuse)
            fprintf(stderr, "[PREFIX] reusing %d of %d prompt tokens (%.0f%%)\n",
                    reuse, n_prompt, 100.0 * reuse / n_prompt);
        else
            fprintf(stderr, "[PREFIX] no reuse: held=%d cap=%d prompt=%d%s%s%s\n",
                    e->kvp->len, e->kvp->cap, n_prompt,
                    e->kvp->tainted ? " tainted" : "",
                    image->data ? " (image)" : "",
                    live ? "" : " (off: set COLI_KV_PREFIX=1)");
        fflush(stderr);
    }
    /* Pins restore nothing; when a client re-renders its reply only the checkpoints can skip a prefix: the
     * previous prompt's end when this prompt extends it, else the system prefix. The reply prefilled in idle time
     * (g_ms.idle) goes first when it is the longest this prompt starts with. */
    if (!reuse && n_prompt >= 1 && !image->data) {
        int idled = ms_idle_reply() && ms_ckpt_longest(ids, n_prompt) == &g_ms.idle
                  ? ms_ckpt_restore(&g_ms.idle, ids, n_prompt) : 0;
        int rolled = !idled && ms_ckpt_roll() ? ms_ckpt_restore(&g_ms.roll, ids, n_prompt) : 0;
        reuse = idled ? idled : rolled ? rolled : ms_ckpt_restore(&g_ms.ckpt, ids, n_prompt);
        if (reuse && ms_prefix_log())
            fprintf(stderr, "[PREFIX] restored %d of %d prompt tokens%s\n", reuse, n_prompt,
                    idled ? " (idle reply)" : rolled ? " (turn end)" : "");
    }
    int ckpt_at = 0;
    if (!reuse && getenv("COLI_PREFIX_LOG")) {
        g_ms.log_tok = tokenizer;
        kv_prefix_miss_log(e->kvp, ids, n_prompt, ms_decode_one);
    }
    int parked = 0;
    if (!reuse) {
        /* a short request keeps the conversation (unpark): only the rows it reaches start over */
        parked = lone && !image->data && e->park ? e->park(e->ctx, n_prompt, cmd->max_tokens) : 0;
        e->reset(e->ctx, parked ? parked : -1);
        if (n_prompt >= 1 && !image->data) {
            /* plan() also records this prompt, so it always runs; the hint covers a first turn. */
            ckpt_at = ms_ckpt_plan(ids, n_prompt);
            if (!ckpt_at)
                ckpt_at = ms_ckpt_hint(tokenizer, (const char *)cmd->payload, cmd->prefix_bytes, ids, n_prompt);
        }
    }
    ms_prof_out(e, pw);
    const int rows_read = n_prompt - reuse;
    coli_serve_write_accept(stdout, cmd->id, n_prompt);
    int imaged = image->data && e->image_begin &&
                 e->image_begin(e->ctx, ids, n_prompt, image->data, image->h, image->w);
    free(image->data); image->data = NULL;
    /* a served prompt's STOP or CANCEL between two layers (prompt_break.h), for a lone conversation */
    ColiPromptBreak brk = { .poll = ms_prompt_poll, .id = cmd->id };
    /* A capture prefills up to the boundary, copies the state there, then feeds the tail. */
    if (ckpt_at > reuse && !imaged) {
        if (lone) g_coli_prompt_break = &brk;
        e->prefill(e->ctx, ids + reuse, ckpt_at - reuse, logits);
        g_coli_prompt_break = NULL;
        if (!brk.control) {
            pw = ms_prof_in(e, MS_PROF_CKPT);
            ms_ckpt_store(&g_ms.ckpt, ids, ckpt_at);
            ms_prof_out(e, pw);
            reuse = ckpt_at;
        }
    }
    /* `reuse` is the ABSOLUTE position of the first fresh token: every cache here is position-indexed, so this
     * has to be the real offset. */
    int nfresh = n_prompt - reuse;
    int echoed = 0;   /* il prefill l'ha gia fatto il ramo della lettura */
    if (!brk.control && cmd->logprobs > 0 && nfresh > 0) {
        float *all = (float *)malloc((size_t)nfresh * (size_t)e->vocab * sizeof(float));
        if (all) {
            e->prefill_rows(e->ctx, ids + reuse, nfresh, all);
            /* La posizione p predice il token p+1; il primo token fresco e predetto dalla fotografia. Cosi ogni
             * token dell'opzione ha il suo logprob, anche se non e fra i primi k di nessuna classifica. */
            if (g_ms.pin_use_logit && g_ms.pin_logit)
                ms_echo(cmd->id, reuse, ids[reuse], g_ms.pin_logit, e->vocab, cmd->logprobs, tokenizer);
            for (int p = 0; p + 1 < nfresh; p++)
                ms_echo(cmd->id, reuse + p + 1, ids[reuse + p + 1], all + (size_t)p * e->vocab, e->vocab,
                        cmd->logprobs, tokenizer);
            memcpy(logits, all + (size_t)(nfresh - 1) * e->vocab, (size_t)e->vocab * sizeof(float));
            free(all);
            echoed = 1;
        }
    }
    if (!echoed && !brk.control) {
        if (lone) g_coli_prompt_break = &brk;
        if (!imaged) {
            e->prefill(e->ctx, ids + reuse, n_prompt - reuse, logits);
            if (!brk.control && ms_roll_takes(n_prompt, parked)) {
                pw = ms_prof_in(e, MS_PROF_CKPT);
                ms_ckpt_store(&g_ms.roll, ids, n_prompt);
                ms_prof_out(e, pw);
            }
        } else
            e->image_prefill(e->ctx, ids + reuse, n_prompt - reuse, logits);
        g_coli_prompt_break = NULL;
    }
    if (imaged) e->image_end(e->ctx);
    if (brk.control) {
        /* The layers before the stop wrote this prompt's rows into the caches, which a later position would read
         * as its past: the state starts over, and the next request reads its prompt whole. */
        e->reset(e->ctx, -1);
        coli_prompt_break_log(brk.control == 1, 0, n_prompt);
        if (brk.control == 1) coli_serve_write_error(stdout, cmd->id, "CANCELLED");
        else {
            ColiServeDone done = { 0, 0.0, 0.0, ms_rss_gb(), n_prompt, 0 };
            coli_serve_write_done(stdout, cmd->id, &done);
        }
        fflush(stdout);
        coli_serve_command_dispose(cmd);
        return 0;
    }
    if (cmd->pin) {
        coli_pin_pool_init(&g_ms.pins, e->vocab);
        if (coli_pin_store(&g_ms.pins, ids, n_prompt, logits)) {
            fprintf(stderr, "[PIN] scatto a %d token\n", n_prompt);
            fflush(stderr);
        }
    }
    if (e->prof_report) e->prof_report(e->ctx, n_prompt, rows_read);
    rq->turn_started = turn_started; rq->disk0 = disk0; rq->expert0 = expert0; rq->attn0 = attn0;
    rq->engram0 = engram0; rq->forwards0 = forwards0; rq->hits0 = hits0; rq->miss0 = miss0;
    rq->ebytes0 = ebytes0; rq->n_prompt = n_prompt; rq->budget = budget;
    memcpy(rq->mir_bytes0, mir_bytes0, sizeof mir_bytes0); memcpy(rq->mir_reads0, mir_reads0, sizeof mir_reads0);
    return 1;
}

/* The idle prefill's poll: whatever waits on stdin is the next request or the end of the input. It stays unread
 * for the serve loop, which is why this is not ms_prompt_poll. */
static int ms_idle_poll(ColiPromptBreak *b) {
    if (coli_serve_stdin_ready() || coli_rt_term_flag) b->control = 1;
    return b->control;
}

/* SUBMIT idle=1 (<env>_IDLE_REPLY): the payload is the conversation up to the end of the reply just generated, as
 * the next prompt will start. Restored at the longest checkpoint it starts with, its tail is prefilled and the
 * state kept in g_ms.idle. Only a text some checkpoint starts is read: a cold prompt in idle time would hold the
 * RAM and the device of a long prefill for a request that may never come. Stopped between two layers by anything
 * on stdin; the layers before the stop wrote into the live state, so it starts over as after a cancelled prompt
 * and the next request restores what it would have restored without this. DONE when the text was read or needed
 * no reading, ERROR CANCELLED when it was stopped; the gateway waits for neither. */
static void ms_idle_prefill(const MsEngine *e, Tok *tokenizer, ColiServeCommand *cmd, int *ids, float *logits,
                            const char *snap) {
    double started = mes_now();
    int n = tok_encode(tokenizer, (const char *)cmd->payload, (int)cmd->payload_bytes, ids, e->max_positions + 1);
    MsCkpt *base = n <= e->max_positions ? ms_ckpt_longest(ids, n) : NULL;
    const char *skip = NULL;
    if (e->parked && e->parked(e->ctx)) skip = "a short request holds the state";
    else if (n > e->max_positions) skip = "outside what a checkpoint holds";
    else if (g_ms.idle.valid && g_ms.idle.len == n && !memcmp(g_ms.idle.ids, ids, (size_t)n * sizeof(int)))
        skip = "already held";
    else if (!base) skip = "no checkpoint starts this text";
    else if (n - base->len > ms_idle_reply_max()) {
        static char why[64];
        snprintf(why, sizeof why, "more rows than %s_IDLE_REPLY_MAX", e->es->env);
        skip = why;
    }
    ColiPromptBreak brk = { .poll = ms_idle_poll, .id = cmd->id };
    /* the first check is before the restore: a request that already waits finds the state as the turn left it */
    if (!skip && !coli_prompt_poll(&brk)) {
        /* what the turn's stat lines add up between two prints: the next turn's are its own */
        uint64_t count0[3] = { e->es->pf_issued, e->es->pf_used, e->es->pf_waited };
        if (e->quiet) e->quiet(e->ctx, 1);
        /* a tail fed without its prefix restored would be kept as a state of the whole text */
        int reuse = ms_ckpt_restore(base, ids, n);
        if (!reuse) skip = "its checkpoint did not restore";
        else {
            g_coli_prompt_break = &brk;
            e->prefill(e->ctx, ids + reuse, n - reuse, logits);
            g_coli_prompt_break = NULL;
            if (brk.control) e->reset(e->ctx, -1);
            else {
                ms_ckpt_store(&g_ms.idle, ids, n);
                ms_state_save(snap);
            }
        }
        if (e->quiet) e->quiet(e->ctx, 0);
        e->es->pf_issued = count0[0]; e->es->pf_used = count0[1]; e->es->pf_waited = count0[2];
    }
    if (skip) fprintf(stderr, "%s idle reply: not prefilled, %s (%d tokens)\n", e->tag, skip, n);
    else if (brk.control)
        fprintf(stderr, "%s idle reply: cancelled by the next request after %.2fs (%d rows on %d restored)\n",
                e->tag, mes_now() - started, n - base->len, base->len);
    else
        fprintf(stderr, "%s idle reply: prefilled %d rows on %d restored in %.2fs; the next prompt starts from %d "
                        "tokens\n", e->tag, n - base->len, base->len, mes_now() - started, n);
    fflush(stderr);
    if (brk.control) coli_serve_write_error(stdout, cmd->id, "CANCELLED");
    else {
        ColiServeDone done = { 0, 0.0, 0.0, ms_rss_gb(), n, 0 };
        coli_serve_write_done(stdout, cmd->id, &done);
    }
    fflush(stdout);
}

/* An IMAGE command: one image waits for the SUBMIT that names it. A second one before that SUBMIT replaces the
 * first and says so: answering about the wrong photo is worse than refusing. */
static void ms_image(const MsEngine *e, ColiServeCommand *cmd, MsImage *image) {
    uint64_t expected = (uint64_t)cmd->grid_h * cmd->grid_w * (uint64_t)e->image_floats * sizeof(float);
    if (!e->image_floats) coli_serve_write_error(stdout, cmd->id, "this container has no vision tower");
    else if (cmd->grid_h < 1 || cmd->grid_w < 1 || cmd->payload_bytes != expected)
        coli_serve_write_error(stdout, cmd->id, "IMAGE payload does not match its grid");
    else {
        if (image->data) fprintf(stderr, "%s a second IMAGE replaced the first\n", e->tag);
        free(image->data);
        image->data = (float *)coli_serve_command_take_payload(cmd);
        image->h = cmd->grid_h; image->w = cmd->grid_w;
    }
    coli_serve_command_dispose(cmd);
}

/* ---- several conversations at once (KV_SLOTS>1) ---------------------------------
 * The gateway's cache slots, each a conversation with a state of its own (the engine's bind). A SUBMIT on a free
 * slot starts its request at once through ms_start, on that slot's state: its prefix reuse and pins work as a lone
 * serve's. Then every step picks the next token of each active request and runs one forward over a row of each
 * (forward_rows). A request's frames are a lone request's; they interleave by id. As alone, STOP ends a request
 * with DONE and CANCEL with ERROR CANCELLED. */
typedef struct {
    char id[COLI_SERVE_ID_CAP];
    float temperature, top_p;
    int logprobs, active, stop, cancel, limited, emitted;
    float *logits;                /* the logits the next pick reads */
    MsReq rq;
} MsMuxReq;

static void ms_mux_finish(const MsEngine *e, MsMuxReq *r) {
    r->active = 0;
    if (r->cancel) { coli_serve_write_error(stdout, r->id, "CANCELLED"); return; }
    if (r->stop) r->limited = 0;
    double wall = mes_now() - r->rq.turn_started;
    uint64_t turn_hits = e->es->hits - r->rq.hits0, turn_miss = e->es->miss - r->rq.miss0;
    ColiServeDone done = {
        r->emitted, wall > 0 ? r->emitted / wall : 0.0,
        (turn_hits + turn_miss) ? 100.0 * turn_hits / (double)(turn_hits + turn_miss) : 0.0,
        ms_rss_gb(), r->rq.n_prompt, r->limited,
    };
    coli_serve_write_done(stdout, r->id, &done);
    ms_prof(e, &r->rq, wall, r->emitted);
    ms_hits(e);
}

/* The next token of an active request, as the lone loop picks and sends it: 1 with the token when the request
 * goes on, 0 when it ended. */
static int ms_mux_pick(const MsEngine *e, Tok *tokenizer, MsMuxReq *r, const int *eos_ids, int n_eos, int *tk_out) {
    if (r->cancel || r->stop || r->emitted >= r->rq.budget) { ms_mux_finish(e, r); return 0; }
    int token = ms_sample(r->logits, e->vocab, r->temperature, r->top_p);
    for (int i = 0; i < n_eos; i++) if (token == eos_ids[i]) { r->limited = 0; ms_mux_finish(e, r); return 0; }
    char piece[512];
    int written = tok_decode(tokenizer, &token, 1, piece, (int)sizeof(piece));
    if (written > 0) {
        if (r->logprobs > 0) {
            char lp[1024];
            coli_logprob_tail(lp, sizeof lp, r->logits, e->vocab, token, r->logprobs);
            coli_serve_write_data_lp(stdout, r->id, piece, (size_t)written, lp);
        } else coli_serve_write_data(stdout, r->id, piece, (size_t)written);
    }
    r->emitted++;
    if (r->emitted >= r->rq.budget) { ms_mux_finish(e, r); return 0; }
    *tk_out = token; return 1;
}

static void ms_mux(const MsEngine *e, Tok *tokenizer, const char *snap) {
    int n = e->slots, V = e->vocab, input_eof = 0;
    int eos_ids[8];
    int n_eos = ms_eos(e, snap, eos_ids, 8);
    coli_serve_write_ready_caps(stdout, ms_rss_gb(), e->image_floats ? "vision=1" : "vision=0");
    ms_emap(e);
    MsMuxReq *rq = mes_zalloc((size_t)n, sizeof *rq, "requests");
    int *slots = mes_alloc((size_t)n * sizeof(int), "rows"), *tok = mes_alloc((size_t)n * sizeof(int), "tokens");
    float *lo = mes_alloc((size_t)n * V * sizeof(float), "step logits");
    int *ids = mes_alloc(((size_t)e->max_positions + 1) * sizeof(int), "prompt ids");
    for (int i = 0; i < n; i++) rq[i].logits = mes_alloc((size_t)V * sizeof(float), "logits");
    MsImage image = { NULL, 0, 0 };
    unsigned long long steps = 0, nrows = 0;
    fprintf(stderr, "%s serving %d conversations at once (KV_SLOTS)\n", e->tag, n);
    for (;;) {
        int active = 0; for (int i = 0; i < n; i++) active += rq[i].active;
        /* idle: wait for a command; decoding: take one only when one is there */
        if (!input_eof && (!active || coli_serve_stdin_ready())) {
            ColiServeCommand command;
            if (!active) mes_ram_wait(e->es);
            ColiServeReadResult result = coli_serve_read_command(stdin, &ms_wire, &command);
            if (result == COLI_SERVE_READ_EOF || result == COLI_SERVE_READ_BAD_FRAME) input_eof = 1;
            else if (result == COLI_SERVE_READ_NOMEM) {
                coli_serve_write_error(stdout, command.id, "out of memory");
                input_eof = 1;
            }
            else if (result == COLI_SERVE_READ_BAD_REQUEST) {
                if (command.kind == COLI_SERVE_COMMAND_SUBMIT)
                    coli_serve_write_error(stdout, command.id, "bad submit header");
                coli_serve_command_dispose(&command);
            } else if (command.kind == COLI_SERVE_COMMAND_IMAGE) {
                ms_image(e, &command, &image);
            } else if (command.kind == COLI_SERVE_COMMAND_CANCEL || command.kind == COLI_SERVE_COMMAND_STOP) {
                int found = 0;
                for (int i = 0; i < n; i++) if (rq[i].active && !strcmp(rq[i].id, command.id)) {
                    found = 1;
                    if (command.kind == COLI_SERVE_COMMAND_STOP) rq[i].stop = 1; else rq[i].cancel = 1;
                }
                if (!found && command.kind == COLI_SERVE_COMMAND_CANCEL)
                    coli_serve_write_error(stdout, command.id, "NOT_FOUND");
                coli_serve_command_dispose(&command);
            } else if (command.kind != COLI_SERVE_COMMAND_SUBMIT) {
                coli_serve_command_dispose(&command);
            } else if (command.idle) {   /* the checkpoints it needs are a lone conversation's (ms_prefix_cache) */
                coli_serve_write_error(stdout, command.id, "IDLE_REPLY_OFF");
                coli_serve_command_dispose(&command);
            } else if (command.slot < 0 || command.slot >= n || rq[command.slot].active) {
                coli_serve_write_error(stdout, command.id,
                                       command.slot < 0 || command.slot >= n ? "invalid cache slot" : "SLOT_BUSY");
                coli_serve_command_dispose(&command);
            } else {
                MsMuxReq *t = &rq[command.slot];
                float *keep = t->logits;
                memset(t, 0, sizeof *t); t->logits = keep;
                snprintf(t->id, sizeof t->id, "%s", command.id);
                t->temperature = command.temperature; t->top_p = command.top_p; t->logprobs = command.logprobs;
                e->bind(e->ctx, command.slot);
                if (ms_start(e, tokenizer, &command, ids, t->logits, &image, &t->rq, 0)) {
                    t->active = 1; t->limited = 1;
                    coli_serve_command_dispose(&command);
                }
            }
        }
        active = 0; for (int i = 0; i < n; i++) active += rq[i].active;
        if (!active) { if (input_eof) break; continue; }
        int S = 0, ended = 0;
        for (int i = 0; i < n; i++) if (rq[i].active) {
            int tk;
            if (!ms_mux_pick(e, tokenizer, &rq[i], eos_ids, n_eos, &tk)) { ended = 1; continue; }
            slots[S] = i; tok[S] = tk; S++;
        }
        if (S) {
            e->forward_rows(e->ctx, slots, tok, S, lo);
            steps++; nrows += (unsigned long long)S;
            for (int s = 0; s < S; s++) memcpy(rq[slots[s]].logits, lo + (size_t)s * V, (size_t)V * sizeof(float));
        }
        if (ended) ms_emap(e);
    }
    fprintf(stderr, "%s KV_SLOTS=%d: %llu decode steps, %llu rows (%.2f a step)\n", e->tag, n, steps, nrows,
            steps ? (double)nrows / (double)steps : 0.0);
    e->bind(e->ctx, 0);
    for (int i = 0; i < n; i++) free(rq[i].logits);
    free(rq); free(slots); free(tok); free(lo); free(ids); free(image.data);
}

/* -------------------------------------------------------------- a turn ---- */

static void ms_emit(const char *id, Tok *tokenizer, int token, const float *logits, int vocab, int lp_token,
                    int logprobs) {
    char piece[512];
    int written = tok_decode(tokenizer, &token, 1, piece, (int)sizeof(piece));
    if (written > 0) {
        if (logprobs > 0) {
            /* La distribuzione da cui il token e stato estratto e ancora quella in `logits`: ms_sample non la
             * modifica. */
            char lp[1024];
            coli_logprob_tail(lp, sizeof lp, logits, vocab, lp_token, logprobs);
            coli_serve_write_data_lp(stdout, id, piece, (size_t)written, lp);
        } else coli_serve_write_data(stdout, id, piece, (size_t)written);
    }
}

static int ms_is_eos(int token, const int *eos_ids, int n_eos) {
    int stop = 0;
    for (int i = 0; i < n_eos; i++) if (token == eos_ids[i]) stop = 1;
    return stop;
}

/* One lone request from its SUBMIT to its DONE. */
static void ms_turn(const MsEngine *e, Tok *tokenizer, ColiServeCommand *command, int *ids, float *logits,
                    MsImage *image, const int *eos_ids, int n_eos, const char *snap) {
    MsTurn t;
    if (e->unpark) e->unpark(e->ctx);   /* a conversation the last request parked: back first */
    if (!ms_start(e, tokenizer, command, ids, logits, image, &t.rq, 1)) return;
    const MsReq *rq = &t.rq;
    int budget = rq->budget;
    t.prefill_bytes = e->es->expert_bytes - rq->ebytes0;
    t.prefill_disk = e->es->t_disk - rq->disk0;
    t.prefill_expert = ms_count(e->t_expert) - rq->expert0; t.prefill_wall = mes_now() - rq->turn_started;
    t.prefill_attn = ms_count(e->t_attn) - rq->attn0; t.prefill_engram = ms_count(e->t_engram) - rq->engram0;
    t.prefill_miss = e->es->miss - rq->miss0; t.prefill_fwd = *e->forwards;
    int emitted = 0, limited = 1, cancelled = 0, done_early = 0;
    if (e->turn_begin) e->turn_begin(e->ctx);
    while (emitted < budget && !cancelled && !done_early) {
        int token = ms_sample(logits, e->vocab, command->temperature, command->top_p);
        if (ms_is_eos(token, eos_ids, n_eos)) { limited = 0; break; }
        ms_emit(command->id, tokenizer, token, logits, e->vocab, token, command->logprobs);
        emitted++;
        /* #1332: look at stdin once per token so a client that walked away stops paying for a turn nobody
         * wants. A CANCEL aborts, a STOP ends it through the normal DONE path -- the two are not the same frame
         * and must not share an outcome. */
        while (coli_serve_stdin_ready()) {
            ColiServeCommand control;
            ColiServeReadResult inner = coli_serve_read_command(stdin, &ms_wire, &control);
            if (inner == COLI_SERVE_READ_EOF) { done_early = 1; break; }
            if (control.kind == COLI_SERVE_COMMAND_CANCEL && !strcmp(control.id, command->id)) cancelled = 1;
            else if (control.kind == COLI_SERVE_COMMAND_STOP && !strcmp(control.id, command->id)) {
                limited = 0; done_early = 1;
            } else if (control.kind == COLI_SERVE_COMMAND_SUBMIT)
                coli_serve_write_error(stdout, control.id, "SLOT_BUSY");
            coli_serve_command_dispose(&control);
        }
        if (coli_rt_term_flag) { limited = 0; done_early = 1; }   /* SIGTERM: the turn ends as after a STOP */
        if (cancelled || done_early || emitted >= budget) break;
        const int *extra = NULL;
        int accepted = 0;
        if (e->advance)
            accepted = e->advance(e->ctx, token, budget - emitted, command->temperature, command->top_p, logits,
                                  &extra);
        else e->forward(e->ctx, &token, 1, logits);
        /* the tokens a draft committed past this one: their logprobs are read off the row that verified them */
        for (int i = 0; i < accepted; i++) {
            if (ms_is_eos(extra[i], eos_ids, n_eos)) { limited = 0; done_early = 1; break; }
            ms_emit(command->id, tokenizer, extra[i], logits, e->vocab, token, command->logprobs);
            emitted++;
        }
    }
    if (e->turn_end) e->turn_end(e->ctx, &t);
    /* Before DONE or CANCELLED: the gateway's process group can get SIGINT or SIGTERM the moment the client has its
     * answer or has left (a hub switching models), and a save still running then would be lost. A cancelled turn's
     * prompt is in the roll all the same. The reply text is already out. */
    ms_state_save(snap);
    if (cancelled) {
        coli_serve_write_error(stdout, command->id, "CANCELLED");
        coli_serve_command_dispose(command);
        return;
    }
    double wall = mes_now() - rq->turn_started;
    uint64_t turn_hits = e->es->hits - rq->hits0, turn_miss = e->es->miss - rq->miss0;
    ColiServeDone done = {
        emitted, wall > 0 ? emitted / wall : 0.0,
        (turn_hits + turn_miss) ? 100.0 * turn_hits / (double)(turn_hits + turn_miss) : 0.0,
        ms_rss_gb(), rq->n_prompt, limited,
    };
    coli_serve_write_done(stdout, command->id, &done);
    ms_prof(e, rq, wall, emitted);
    if (e->turn_done) e->turn_done(e->ctx, turn_hits, turn_miss);
    ms_hits(e);
    ms_emap(e);
    coli_serve_command_dispose(command);
}

/* The serve protocol on stdin and stdout until the input ends; the checkpoints are saved on the way out. */
static void ms_serve(const MsEngine *e, Tok *tokenizer, const char *snap) {
    g_ms.e = e;
    if (e->slots > 1) { ms_mux(e, tokenizer, snap); return; }
    coli_serve_stdio_init();
    int eos_ids[8];
    int n_eos = ms_eos(e, snap, eos_ids, 8);
    ms_state_load(snap);
    /* SIGTERM (the hub's stop, to the process group): the blocking read below returns with EINTR, a turn or a
     * prompt ends at its next poll, and the loop leaves through the save; the default action would lose a held
     * state that no turn saved yet */
    coli_rt_term_arm();
    /* CAPS between READY and STAT: the gateway reads it in the handshake, so it knows the served modalities
     * before the first request. */
    coli_serve_write_ready_caps(stdout, ms_rss_gb(), e->image_floats ? "vision=1" : "vision=0");
    ms_emap(e);
    float *logits = mes_alloc((size_t)e->vocab * sizeof(float), "logits");
    /* tok_encode stops at its output capacity: one extra id distinguishes a full, valid read-only prompt from a
     * silently truncated one. */
    int *ids = mes_alloc(((size_t)e->max_positions + 1) * sizeof(int), "prompt ids");
    MsImage image = { NULL, 0, 0 };
    for (;;) {
        ColiServeCommand command;
        mes_ram_wait(e->es);
        if (coli_rt_term_flag) break;
        ColiServeReadResult result = coli_serve_read_command(stdin, &ms_wire, &command);
        if (result == COLI_SERVE_READ_EOF || result == COLI_SERVE_READ_BAD_FRAME) break;
        if (result == COLI_SERVE_READ_NOMEM) {
            coli_serve_write_error(stdout, command.id, "out of memory"); break; }
        if (result == COLI_SERVE_READ_BAD_REQUEST) {
            if (command.kind == COLI_SERVE_COMMAND_SUBMIT)
                coli_serve_write_error(stdout, command.id, "bad submit header");
            coli_serve_command_dispose(&command);
        } else if (command.kind == COLI_SERVE_COMMAND_IMAGE) ms_image(e, &command, &image);
        else if (command.kind != COLI_SERVE_COMMAND_SUBMIT) {
            /* CANCEL and STOP for a turn that is not running: the protocol's NOT_FOUND */
            if (command.kind == COLI_SERVE_COMMAND_CANCEL)
                coli_serve_write_error(stdout, command.id, "NOT_FOUND");
            coli_serve_command_dispose(&command);
        } else if (command.idle) {
            /* never a turn: without the switch the text is refused, not answered */
            if (ms_idle_reply()) ms_idle_prefill(e, tokenizer, &command, ids, logits, snap);
            else coli_serve_write_error(stdout, command.id, "IDLE_REPLY_OFF");
            coli_serve_command_dispose(&command);
        } else ms_turn(e, tokenizer, &command, ids, logits, &image, eos_ids, n_eos, snap);
    }
    ms_state_save(snap);
    free(ids); free(logits); free(image.data);
}

#endif /* MOE_SERVE_H */

/* serve_sample ranks only the best SAMPLE_HEAD tokens when the nucleus fits in them.
 * It must pick what a sort of the whole vocabulary picks for the same draw of rand():
 * the reference below is the engine's sampler before the head, kept verbatim but for
 * the comparator. With distinct probabilities the comparator is the one it shipped
 * with (probability only); with ties, the total order serve_sample uses. */
#define main dsv41_main_unused
#include "../deepseek_v41.c"
#undef main

static int ref_prob_only(const void *a, const void *b) {
    float pa = ((const SampleProb *)a)->p, pb = ((const SampleProb *)b)->p;
    return (pb > pa) - (pa > pb);
}

static int ref_sample(const float *logits, int vocab, float temperature, float top_p,
                      int (*order)(const void *, const void *)) {
    SampleProb *rank = xmalloc((size_t)vocab * sizeof(SampleProb), "sampling");
    float top = logits[0];
    for (int i = 1; i < vocab; i++) if (logits[i] > top) top = logits[i];
    double total = 0.0;
    for (int i = 0; i < vocab; i++) {
        float p = expf((logits[i] - top) / temperature);
        total += p;
        rank[i].p = p; rank[i].id = i;
    }
    qsort(rank, (size_t)vocab, sizeof(SampleProb), order);
    double cut = (top_p > 0.0f && top_p < 1.0f) ? top_p * total : total, kept = 0.0;
    int n = 0;
    while (n < vocab && kept < cut) kept += rank[n++].p;
    double draw = ((double)rand() / RAND_MAX) * kept, acc = 0.0;
    int pick = rank[0].id;
    for (int i = 0; i < n; i++) { acc += rank[i].p; if (acc >= draw) { pick = rank[i].id; break; } }
    free(rank);
    return pick;
}

static uint64_t seed = 0x9E3779B97F4A7C15ull;
static double uniform(void) {
    seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
    return (double)(seed >> 11) / 9007199254740992.0;
}

int main(void) {
    enum { VOCAB = 129280 };
    float *logits = xmalloc((size_t)VOCAB * sizeof(float), "logits");
    const float temps[] = {0.3f, 0.7f, 1.0f, 1.5f};
    const float tops[] = {0.1f, 0.5f, 0.9f, 0.95f, 0.999f, 1.0f};
    int cases = 0, head = 0, failures = 0;
    for (int trial = 0; trial < 9; trial++) {
        /* peaked, flat and tied distributions: a nucleus inside the head, past it, and
         * equal probabilities straddling its edge */
        int ties = trial % 3 == 2;
        double spread = trial % 3 == 0 ? 40.0 : trial % 3 == 1 ? 3.0 : 12.0;
        for (int i = 0; i < VOCAB; i++) {
            double v = spread * uniform() * uniform();
            logits[i] = ties ? (float)floor(v * 4.0) / 4.0f : (float)v;
        }
        for (size_t a = 0; a < sizeof temps / sizeof temps[0]; a++)
            for (size_t b = 0; b < sizeof tops / sizeof tops[0]; b++) {
                unsigned draw_seed = (unsigned)(trial * 1000 + a * 10 + b + 1);
                srand(draw_seed);
                int want = ref_sample(logits, VOCAB, temps[a], tops[b], ties ? sample_desc : ref_prob_only);
                srand(draw_seed);
                int got = serve_sample(logits, VOCAB, temps[a], tops[b]);
                cases++;
                if (want != got) {
                    fprintf(stderr, "trial %d temp %.2f top_p %.3f: full sort picks %d, serve_sample %d\n",
                            trial, temps[a], tops[b], want, got);
                    failures++;
                }
                /* how often the head alone decided (the nucleus fit in SAMPLE_HEAD) */
                float top = logits[0];
                for (int i = 1; i < VOCAB; i++) if (logits[i] > top) top = logits[i];
                double total = 0.0;
                float *p = xmalloc((size_t)VOCAB * sizeof(float), "p");
                for (int i = 0; i < VOCAB; i++) { p[i] = expf((logits[i] - top) / temps[a]); total += p[i]; }
                SampleProb *rank = xmalloc((size_t)SAMPLE_HEAD * sizeof(SampleProb), "head");
                sample_head(p, VOCAB, rank, SAMPLE_HEAD);
                double kept = 0.0;
                for (int i = 0; i < SAMPLE_HEAD; i++) kept += rank[i].p;
                if (tops[b] < 1.0f && kept >= tops[b] * total) head++;
                free(rank); free(p);
            }
    }
    free(logits);
    if (failures) { fprintf(stderr, "dsv41 sample: %d of %d picks differ\n", failures, cases); return 1; }
    printf("dsv41 sample: %d picks equal the full sort's (%d decided within the best %d)\n", cases, head,
           SAMPLE_HEAD);
    return 0;
}

/* test_mxfp4_rows.c -- mxfp4_rows.h against quant.h's matmul_mxfp4, byte for byte.
 *
 *  1. toy and DeepSeek V4.1 expert shapes (2304 x 5120 gate/up, 5120 x 2304 down), S = 1..33 activation rows,
 *     the output rows cut into uneven chunks as a shared counter hands them out: every y must be the bytes
 *     matmul_mxfp4 writes, with and without the prefetch.
 *  2. `bench [matrices]`: one thread, the matrices cycled so the weights come from DRAM (16 x 6.3 MB by default):
 *     ms per matrix for both kernels and the bytes of weights a second. A measurement, not a gate.
 *  3. `team [experts] [rows] [experts a layer]`: the OpenMP team (OMP_NUM_THREADS) on whole experts of 18.8 MB
 *     (40 by default, 0.75 GB), a layer's experts at a time (5) with `rows` positions each (1, a decode step):
 *     the engine's three regions an expert with the SwiGLU and the weighting serial between them, against the
 *     one region a layer of deepseek_v41.c's experts_fp4, and the team's plain read of the same bytes. The
 *     outputs must be the same bytes. A measurement too.
 *
 * Build: make tests/test_mxfp4_rows; run: ./tests/test_mxfp4_rows [bench [matrices] | team [experts] [rows] [k]] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "../compat.h"
#include "../quant.h"
#include "../mxfp4_rows.h"

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 11); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int fails;

static void *must(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes ? bytes : 64)) { fprintf(stderr, "out of memory\n"); exit(2); }
    return p;
}

typedef struct { uint8_t *q4, *e8; int O, I; } Mat;
/* random nibbles; exponents around 2^-6 .. 2^1 as a checkpoint's are, so sums neither vanish nor overflow */
static Mat mat_new(int O, int I) {
    Mat m = {must((size_t)O * I / 2), must((size_t)O * I / 32), O, I};
    for (size_t i = 0; i < (size_t)O * I / 2; i++) m.q4[i] = (uint8_t)rnd();
    for (size_t i = 0; i < (size_t)O * I / 32; i++) m.e8[i] = (uint8_t)(121 + rnd() % 8);
    return m;
}
static void mat_free(Mat *m) { free(m->q4); free(m->e8); }
static float *acts(int S, int I) {
    float *x = must((size_t)S * I * sizeof(float));
    for (size_t i = 0; i < (size_t)S * I; i++) x[i] = ((float)(rnd() % 20001) - 10000.f) / 4096.f;
    return x;
}

/* the new kernel over [0, O) in chunks of `chunk` rows (the last one short), y laid out as matmul_mxfp4's */
static void run_new(float *y, const float *x, const Mat *m, int S, int chunk, int ahead) {
    const float **xr = must((size_t)S * sizeof(*xr));
    float **yr = must((size_t)S * sizeof(*yr));
    float *acc = must(mx4r_acc_floats(chunk, S) * sizeof(float));
    for (int s = 0; s < S; s++) { xr[s] = x + (size_t)s * m->I; yr[s] = y + (size_t)s * m->O; }
    for (int o0 = 0; o0 < m->O; o0 += chunk)
        mx4r_rows(yr, xr, m->q4, m->e8, S, m->I, o0, o0 + chunk < m->O ? o0 + chunk : m->O, acc, ahead);
    free(acc); free(yr); free(xr);
}

static void check(int O, int I, int S, int chunk, int ahead) {
    Mat m = mat_new(O, I);
    float *x = acts(S, I);
    float *ref = must((size_t)S * O * sizeof(float)), *y = must((size_t)S * O * sizeof(float));
    matmul_mxfp4(ref, x, m.q4, m.e8, S, I, O);
    memset(y, 0xA5, (size_t)S * O * sizeof(float));
    run_new(y, x, &m, S, chunk, ahead);
    if (memcmp(ref, y, (size_t)S * O * sizeof(float))) {
        double worst = 0;
        for (size_t i = 0; i < (size_t)S * O; i++) {
            double d = fabs((double)ref[i] - y[i]) / (fabs((double)ref[i]) + 1e-30);
            if (d > worst) worst = d;
        }
        printf("  [FAIL] %d x %d, S %d, chunks of %d, ahead %d: max relative error %.3g\n", O, I, S, chunk, ahead,
               worst);
        fails++;
    }
    free(y); free(ref); free(x); mat_free(&m);
}

static void bench(int nm) {
    enum { O = 2304, I = 5120 };
    static const int rows[] = {1, 2, 3, 4, 8, 15, 32};
    Mat *m = must((size_t)nm * sizeof(*m));
    for (int i = 0; i < nm; i++) m[i] = mat_new(O, I);
    const double bytes = (double)O * I / 2 + (double)O * I / 32;
    omp_set_num_threads(1);
    printf("one thread, %d matrices of %d x %d cycled (%.0f MB; half of them from 8 rows on): ms per matrix, "
           "best of 3 passes (2 from 15 rows on)\n", nm, O, I, nm * bytes / 1e6);
    printf("%5s %12s %12s %8s %14s %14s\n", "rows", "matmul_mxfp4", "mxfp4_rows", "ratio", "old ms/row", "new ms/row");
    for (size_t k = 0; k < sizeof rows / sizeof *rows; k++) {
        const int S = rows[k];
        float *x = acts(S, I), *y = must((size_t)S * O * sizeof(float));
        const int use = S < 8 || nm < 2 ? nm : nm / 2, reps = S < 15 ? 3 : 2;
        double told = 1e30, tnew = 1e30;
        for (int rep = 0; rep < reps; rep++) {
            double t = now();
            for (int i = 0; i < use; i++) matmul_mxfp4(y, x, m[i].q4, m[i].e8, S, I, O);
            t = (now() - t) / use;
            if (t < told) told = t;
            t = now();
            for (int i = 0; i < use; i++) run_new(y, x, &m[i], S, mx4r_chunk(S), 0);
            t = (now() - t) / use;
            if (t < tnew) tnew = t;
        }
        printf("%5d %12.3f %12.3f %7.2fx %14.3f %14.3f", S, told * 1e3, tnew * 1e3, told / tnew, told * 1e3 / S,
               tnew * 1e3 / S);
        if (S == 1) printf("   (%.2f -> %.2f GB/s)", bytes / told / 1e9, bytes / tnew / 1e9);
        printf("\n");
        free(y); free(x);
    }
    static const int ahead[] = {0, 128, 256, 512, 1024, 2048, 4096};
    float *x = acts(1, I), *y = must((size_t)O * sizeof(float));
    printf("one row, weights asked for ahead (GB/s of weights, best of 5):");
    for (size_t k = 0; k < sizeof ahead / sizeof *ahead; k++) {
        double best = 1e30;
        for (int rep = 0; rep < 5; rep++) {
            double t = now();
            for (int i = 0; i < nm; i++) run_new(y, x, &m[i], 1, mx4r_chunk(1), ahead[k]);
            t = (now() - t) / nm;
            if (t < best) best = t;
        }
        printf("  %d: %.2f", ahead[k], bytes / best / 1e9);
    }
    printf("\n");
    free(y); free(x);
    for (int i = 0; i < nm; i++) mat_free(&m[i]);
    free(m);
}

enum { TD = 5120, TF = 2304, TK_MAX = 32 };
typedef struct { Mat w1, w3, w2; } Expert;
static float swiglu1(float g, float u, float limit) {
    if (limit > 0.0f) {
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
        if (g > limit) g = limit;
    }
    return (g / (1.0f + expf(-g))) * u;
}

/* deepseek_v41.c's expert_ffn_rows and the weighting experts_cpu does after it */
static void expert_old(const Expert *e, const float *x, int S, float wgt, float *gate, float *up, float *down,
                       float *out) {
    matmul_mxfp4(gate, x, e->w1.q4, e->w1.e8, S, TD, TF);
    matmul_mxfp4(up, x, e->w3.q4, e->w3.e8, S, TD, TF);
    if ((int64_t)S * TF >= 65536) {
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t)S * TF; i++) gate[i] = swiglu1(gate[i], up[i], 10.0f);
    } else {
        for (int64_t i = 0; i < (int64_t)S * TF; i++) gate[i] = swiglu1(gate[i], up[i], 10.0f);
    }
    matmul_mxfp4(down, gate, e->w2.q4, e->w2.e8, S, TF, TD);
    for (int64_t i = 0; i < (int64_t)S * TD; i++) out[i] = wgt * down[i];
}

/* deepseek_v41.c's experts_fp4: k experts of S rows each in one region */
static void experts_new(const Expert *e, int k, const float *x, int S, float wgt, float *hid, float *out,
                        int chunk1, int ahead) {
    const int step = S > 1 ? MX4R_CHUNK : chunk1, ngu = (TF + step - 1) / step, ndn = (TD + step - 1) / step;
    const int rows = k * S;
    float **row = must((size_t)rows * 4 * sizeof(*row));
    float **hr = row, **ur = row + rows, **yr = row + 2 * rows;
    const float **xr = (const float **)(row + 3 * rows);
    for (int r = 0; r < rows; r++) {
        xr[r] = x + (size_t)(r % S) * TD;
        yr[r] = out + (size_t)r * TD;
        hr[r] = hid + (size_t)r * TF;
        ur[r] = hid + (size_t)(rows + r) * TF;
    }
    #pragma omp parallel
    {
        float acc[MX4R_ACC_FLOATS] __attribute__((aligned(32)));
        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < k * ngu; i++) {
            const Expert *s = &e[i / ngu];
            const int at = i / ngu * S, o0 = i % ngu * step, o1 = o0 + step < TF ? o0 + step : TF;
            mx4r_rows(hr + at, xr + at, s->w1.q4, s->w1.e8, S, TD, o0, o1, acc, ahead);
            mx4r_rows(ur + at, xr + at, s->w3.q4, s->w3.e8, S, TD, o0, o1, acc, ahead);
            for (int r = at; r < at + S; r++)
                for (int o = o0; o < o1; o++) hr[r][o] = swiglu1(hr[r][o], ur[r][o], 10.0f);
        }
        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < k * ndn; i++) {
            const Expert *s = &e[i / ndn];
            const int at = i / ndn * S, o0 = i % ndn * step, o1 = o0 + step < TD ? o0 + step : TD;
            mx4r_rows(yr + at, (const float *const *)hr + at, s->w2.q4, s->w2.e8, S, TF, o0, o1, acc, ahead);
            for (int r = at; r < at + S; r++)
                for (int o = o0; o < o1; o++) yr[r][o] = wgt * yr[r][o];
        }
    }
    free(row);
}

static uint64_t read_all(const Mat *m) {
    const size_t n = (size_t)m->O * m->I / 2 / 8, ns = (size_t)m->O * m->I / 32 / 8;
    uint64_t sum = 0;
    #pragma omp parallel for schedule(static) reduction(+:sum)
    for (size_t i = 0; i < n; i++) { uint64_t v; memcpy(&v, m->q4 + 8 * i, 8); sum += v; }
    #pragma omp parallel for schedule(static) reduction(+:sum)
    for (size_t i = 0; i < ns; i++) { uint64_t v; memcpy(&v, m->e8 + 8 * i, 8); sum += v; }
    return sum;
}

static void team(int ne, int S, int k) {
    if (k > TK_MAX) k = TK_MAX;
    if (k > ne) k = ne;
    ne -= ne % k;
    Expert *e = must((size_t)ne * sizeof(*e));
    for (int i = 0; i < ne; i++) { e[i].w1 = mat_new(TF, TD); e[i].w3 = mat_new(TF, TD); e[i].w2 = mat_new(TD, TF); }
    const double bytes = 3.0 * ((double)TF * TD / 2 + (double)TF * TD / 32);
    float *x = acts(S, TD), *gate = must((size_t)S * TF * sizeof(float)), *up = must((size_t)S * TF * sizeof(float));
    float *down = must((size_t)S * TD * sizeof(float)), *hid = must((size_t)k * S * TF * 2 * sizeof(float));
    float *old = must((size_t)k * S * TD * sizeof(float)), *out = must((size_t)k * S * TD * sizeof(float));
    static const int chunk[] = {MX4R_CHUNK1, 16, 64, 128, 231, 2304};
    static const int ahead[] = {2048, 0};
    printf("%d threads, %d experts of %.1f MB, %d a layer, %d row%s each: ms an expert, best of 3 passes\n",
           omp_get_max_threads(), ne, bytes / 1e6, k, S, S > 1 ? "s" : "");
    double told = 1e30, tread = 1e30;
    uint64_t sink = 0;
    for (int rep = 0; rep < 3; rep++) {
        double t = now();
        for (int l = 0; l < ne; l += k)
            for (int i = 0; i < k; i++) expert_old(&e[l + i], x, S, 0.37f, gate, up, down, old + (size_t)i * S * TD);
        t = (now() - t) / ne;
        if (t < told) told = t;
        t = now();
        for (int i = 0; i < ne; i++) sink += read_all(&e[i].w1) + read_all(&e[i].w3) + read_all(&e[i].w2);
        t = (now() - t) / ne;
        if (t < tread) tread = t;
    }
    printf("  %-44s %7.3f ms  %6.2f GB/s\n", "three regions an expert (matmul_mxfp4)", told * 1e3, bytes / told / 1e9);
    for (size_t c = 0; c < (S > 1 ? 1 : sizeof chunk / sizeof *chunk); c++)
        for (size_t a = 0; a < (S > 1 || c ? 1 : sizeof ahead / sizeof *ahead); a++) {
            double tnew = 1e30;
            for (int rep = 0; rep < 3; rep++) {
                double t = now();
                for (int l = 0; l < ne; l += k) experts_new(&e[l], k, x, S, 0.37f, hid, out, chunk[c], ahead[a]);
                t = (now() - t) / ne;
                if (t < tnew) tnew = t;
            }
            char what[64];
            if (S > 1) snprintf(what, sizeof what, "one region a layer");
            else snprintf(what, sizeof what, "one region a layer, %d rows a call, ahead %d", chunk[c], ahead[a]);
            printf("  %-44s %7.3f ms  %6.2f GB/s  %.2fx\n", what, tnew * 1e3, bytes / tnew / 1e9, told / tnew);
            /* both ended on the last layer */
            if (memcmp(old, out, (size_t)k * S * TD * sizeof(float))) {
                printf("  [FAIL] the outputs differ\n");
                fails++;
            }
        }
    printf("  %-44s %7.3f ms  %6.2f GB/s  (checksum %llx)\n", "plain read of the same bytes", tread * 1e3,
           bytes / tread / 1e9, (unsigned long long)sink);
    printf("  [%s] one region == three regions byte for byte\n", fails ? "FAIL" : "PASS");
    free(out); free(old); free(hid); free(down); free(up); free(gate); free(x);
    for (int i = 0; i < ne; i++) { mat_free(&e[i].w1); mat_free(&e[i].w3); mat_free(&e[i].w2); }
    free(e);
}

int main(int argc, char **argv) {
    int status = 0;
    if (!mx4r_ok(64)) {
        printf("mxfp4_rows: no kernel in this build (AVX2 only), skipped\n");
    } else if (argc > 1 && !strcmp(argv[1], "bench")) {
        bench(argc > 2 && atoi(argv[2]) > 0 ? atoi(argv[2]) : 16);
    } else if (argc > 1 && !strcmp(argv[1], "team")) {
        team(argc > 2 && atoi(argv[2]) > 0 ? atoi(argv[2]) : 40, argc > 3 && atoi(argv[3]) > 0 ? atoi(argv[3]) : 1,
             argc > 4 && atoi(argv[4]) > 0 ? atoi(argv[4]) : 5);
        status = fails != 0;
    } else {
        for (int S = 1; S <= 33; S++) {
            check(37, 64, S, 5, 0);
            check(64, 128, S, mx4r_chunk(S), 96);      /* the tiny fixture's gate/up */
            check(128, 64, S, mx4r_chunk(S), 0);       /* ... and its down */
            check(41, 1056, S, 7, 0);                  /* 33 groups: a short last tile at every tile size */
        }
        static const int real[] = {1, 2, 3, 4, 5, 7, 8, 13, 16, 17, 33};
        for (size_t k = 0; k < sizeof real / sizeof *real; k++) {
            check(2304, 5120, real[k], mx4r_chunk(real[k]), real[k] == 1 ? 1024 : 0);
            check(5120, 2304, real[k], mx4r_chunk(real[k]), 0);
        }
        printf("  [%s] mxfp4_rows == matmul_mxfp4 byte for byte (toy and 2304 x 5120 / 5120 x 2304, S 1..33)\n",
               fails ? "FAIL" : "PASS");
        status = fails != 0;
    }
    return status;
}

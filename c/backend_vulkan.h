#ifndef COLIBRI_BACKEND_VULKAN_H
#define COLIBRI_BACKEND_VULKAN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque persistent device copy of one resident quantized tensor,
 * mirroring backend_cuda.h. On Strix Halo the "upload" writes into
 * HOST_VISIBLE|DEVICE_LOCAL memory — same physical RAM the iGPU reads,
 * so there is no PCIe copy, unlike the discrete-CUDA path. */
typedef struct ColiVkTensor ColiVkTensor;

/* Bring up instance/device/queue/pipeline. Returns 1 on success.
 * spv_path points at the compiled qmatmul.spv. */
int  coli_vk_init(const char *spv_path);
void coli_vk_shutdown(void);
int  coli_vk_available(void);
void coli_vk_mem_info(size_t *used_bytes, size_t *tensor_count);
/* GLM-5.3 SwiGLU clamp for the fused gate_up kernel. 0 disables (GLM-5.2). */
void coli_vk_set_swiglu_limit(float limit);

/* VRAM pressure-proofing (both no-ops when the extension is absent):
 * alloc_priority sets the eviction-priority class of SUBSEQUENT weight uploads
 * (VK_EXT_memory_priority; scratches and the KV mirror pin themselves at 1.0) —
 * the engine brackets the bulk expert-tier fill at 0.4 so an oversubscribed heap
 * evicts cold experts, never the per-token attention working set.
 * mem_budget reports device-local usage/budget in GB (VK_EXT_memory_budget);
 * returns 0 if unavailable. */
void coli_vk_alloc_priority(float p);
int  coli_vk_mem_budget(double *used_gb, double *budget_gb);

/* y[S,O] = (x[S,I] @ dequant(W[O,I])^T) * scale[O].
 * fmt matches QT in glm.c: 1=int8, 2=int4. (0=f32,3=int2 fall back to CPU.)
 * First call uploads W+scales; later calls reuse the resident copy.
 * Returns 1 on success, 0 if unavailable / unsupported fmt. */
int  coli_vk_matmul(ColiVkTensor **tensor,
                    float *y, const float *x,
                    const void *weights, const float *scales,
                    int fmt, int S, int I, int O, int gs);
/* Up to 16 independent resident matmuls of one fmt over S positions in ONE submit: x holds
 * each input [S*I_c] back to back and y receives each output [S*O_c] the same way. */
int  coli_vk_matmul_batch(ColiVkTensor *const *tensors, int count, float *y, const float *x, int S);
/* Row-major block GEMM for prefill: y[S,O] = x[S,I] W^T, fmt 8 with gs 32 only, tiled in shared
 * memory (needs qmatmul_gemm.spv beside the main shader). Returns 0 -> caller falls back. */
int  coli_vk_gemm(ColiVkTensor **tensor, float *y, const float *x, const void *weights, const float *scales,
                  int fmt, int S, int I, int O, int gs);

/* Fused first half of the expert MLP in ONE dispatch (VK equivalent of
 * grouped_hidden_w4_dual): hidden[s,o] = silu(gate(x)) * up(x), reading x once for both
 * projections. D = input (hidden) dim, I = moe_inter. gate/up upload on first call.
 * Returns 0 if unavailable (no gate_up shader) / unsupported fmt so the caller falls back. */
int  coli_vk_gate_up(ColiVkTensor **gate, ColiVkTensor **up,
                     float *hidden, const float *x,
                     const void *gw, const float *gs,
                     const void *uw, const float *us,
                     int fmt, int S, int D, int I, int grp);

/* Full batched expert MLP for `count` experts in ONE submit, hidden staying on-device:
 * for each c, y_c = down_c(silu(gate_c(x_c)) * up_c(x_c)). x/y packed [sum(rows)*D];
 * experts are resident (gate/up: D->I, down: I->D). Mirrors coli_cuda_expert_group.
 * Returns 0 -> caller falls back to CPU. */
int  coli_vk_expert_group(ColiVkTensor *const *gates, ColiVkTensor *const *ups,
                          ColiVkTensor *const *downs, const int *rows, int count,
                          float *y, const float *x);
/* Async form: _issue submits the group and returns immediately (one in flight max);
 * the caller computes its CPU share, then _take joins and reads back the packed y.
 * Both return 0 on failure (caller computes those experts on the CPU instead). */
int  coli_vk_expert_group_issue(ColiVkTensor *const *gates, ColiVkTensor *const *ups,
                                ColiVkTensor *const *downs, const int *rows, int count,
                                const float *x);
int  coli_vk_expert_group_take(float *y);

/* Upload a resident tensor without computing (expert tier: gate/up/down uploaded once,
 * then driven by coli_vk_expert_group). fmt 10 is MXFP4 whose `scales` are the raw ue8m0
 * group bytes [O, I/grp], passed as-is. Returns 0 on failure/unsupported fmt. */
int  coli_vk_tensor_ensure(ColiVkTensor **tensor, const void *weights, const float *scales, int fmt, int I, int O, int grp);
/* Refill a resident tensor with new weights of the same shape (a staging slot); no GPU work may read it. */
int  coli_vk_tensor_rewrite(ColiVkTensor *t, const void *weights, const float *scales);
/* Streamed expert groups: upload a chunk's n input rows (D floats, D % 4 == 0) once, issue groups whose packed row
 * r is row xrows[r] of them (gathered on the GPU), and read a group's outputs in place until the next issue.
 * Each returns 0 / NULL when the caller must use the copying calls. */
int  coli_vk_stream_rows(const float *x, int n, int D);
int  coli_vk_expert_group_issue_rows(ColiVkTensor *const *gates, ColiVkTensor *const *ups,
                                     ColiVkTensor *const *downs, const int *rows, int count, const int *xrows);
const float *coli_vk_expert_group_take_ptr(void);
/* The router gate (bf16, fmt 9) over the S rows of the last coli_vk_stream_rows: y [S, w->O], bit-identical to
 * the CPU's 8-lane FMA sums. Returns 0 -> caller scores on the CPU. */
int  coli_vk_gate_rows(ColiVkTensor *w, int S, float *y);
/* Indexer scores out[t, j] = sum_h relu(q[t,h,:] . k[j,:]) * w[t,h]; q [S, H, D], k [L, D], w [S, H], out [S, L],
 * S * L <= 2^31. Returns 0 -> caller scores on the CPU. */
int  coli_vk_index_scores(float *out, const float *q, int S, const float *k, int L, const float *w, int H, int D);
/* The shared expert (fp8 w1, w3, w2) for S rows in one submit: out [S, w2->O] = w2(SwiGLU(w1 x, w3 x)), the
 * SwiGLU clamped at the limit coli_vk_set_swiglu_limit set. Returns 0 -> caller runs the steps. */
int  coli_vk_shared_prefill(ColiVkTensor *w1, ColiVkTensor *w3, ColiVkTensor *w2, const float *x, int S, float *out);
/* Upload a layer's attention rows once; coli_vk_attn_prefill with kv0 = NULL then reads them (rows0 + rows1 must
 * match). Returns 0 -> pass the rows to every call. */
int  coli_vk_attn_kv(const float *kv0, int rows0, const float *kv1, int rows1, int hd);
/* A fresh prefill block's attention from the q latent qr [S, wq_b->I] to out [S, wo_b->O] in one submit: wq_b,
 * RoPE (tab: the S rows' cos/sin pairs, [S, rd/2, 2]), sparse attention over kv0/kv1 and idx as in
 * coli_vk_sparse_attention, inverse RoPE, the `groups` wo_a blocks and wo_b; the intermediates stay in VRAM.
 * Returns 0 -> caller runs the steps separately. */
int  coli_vk_attn_prefill(ColiVkTensor *wq_b, ColiVkTensor *const *wo_a, int groups, ColiVkTensor *wo_b,
                          const float *qr, int S, const float *tab, int rd, const float *kv0, int rows0,
                          const float *kv1, int rows1, const int *idx, int count, int H, int hd,
                          const float *sinks, float scale, float *out);
/* coli_vk_attn_prefill for one decode position, on the single-position GEMV kernel (qr [wq_b->I], tab [rd]).
 * Returns 0 -> caller runs the steps separately. */
int  coli_vk_attn_decode(ColiVkTensor *wq_b, ColiVkTensor *const *wo_a, int groups, ColiVkTensor *wo_b,
                         const float *qr, const float *tab, int rd, const float *kv0, int rows0,
                         const float *kv1, int rows1, const int *idx, int count, int H, int hd,
                         const float *sinks, float scale, float *out);
/* One decode position's attention output projection (wo_a groups, then wo_b) in one submit; heads [groups *
 * wo_a[0]->I], out [wo_b->O]. Returns 0 -> caller runs the steps. */
int  coli_vk_out_decode(ColiVkTensor *const *wo_a, int groups, ColiVkTensor *wo_b, const float *heads, float *out);
/* coli_vk_shared_prefill for one decode position on the GEMV kernel. Returns 0 -> caller runs the steps. */
int  coli_vk_shared_decode(ColiVkTensor *w1, ColiVkTensor *w3, ColiVkTensor *w2, const float *x, float *out);
/* The same split in two: _begin submits (0 -> not started), _end waits and writes out [w2->O]. Between them only
 * the expert-group path may use the GPU. */
int  coli_vk_shared_decode_begin(ColiVkTensor *w1, ColiVkTensor *w3, ColiVkTensor *w2, const float *x);
int  coli_vk_shared_decode_end(float *out);
/* V4.1 sparse attention over S positions: rows below rows0 from kv0, the rest from kv1; q/out [S,H,hd], hd <= 512,
 * count <= 1024. Returns 0 -> caller runs the CPU kernel. */
int  coli_vk_sparse_attention(float *out, const float *q, const float *kv0, int rows0, const float *kv1, int rows1,
                             const int *idx, int S, int H, int hd, int count, const float *sinks, float scale);

/* SECOND DEVICE (COLI_VK_DEV2): a self-contained context on another Vulkan GPU that
 * hosts ONLY tier experts and runs ONLY the async expert-group path. devidx: -1 =
 * auto (best real GPU that is not device 0), >=0 = enumeration index (the same
 * physical device is allowed with a warning — pre-hardware test mode). Its group
 * may be in flight simultaneously with device 0's. Tensors remember their device
 * (coli_vk_tensor_dev); free/bytes work on either. */
int  coli_vk_init_dev2(const char *spv_path, int devidx);
int  coli_vk_dev2_available(void);
int  coli_vk_tensor_dev(const ColiVkTensor *t);
int  coli_vk_mem_budget2(double *used_gb, double *budget_gb);
int  coli_vk_tensor_ensure2(ColiVkTensor **tensor, const void *weights, const float *scales, int fmt, int I, int O, int grp);
int  coli_vk_expert_group_issue2(ColiVkTensor *const *gates, ColiVkTensor *const *ups,
                                 ColiVkTensor *const *downs, const int *rows, int count,
                                 const float *x);
int  coli_vk_expert_group_take2(float *y);
int  coli_vk_expert_group2(ColiVkTensor *const *gates, ColiVkTensor *const *ups,
                           ColiVkTensor *const *downs, const int *rows, int count,
                           float *y, const float *x);

/* MLA absorb attention core (decode). The KV latent/rope caches live in persistent
 * per-layer device buffers: _ensure allocates a layer's cache at max_rows (once; resize
 * via _reset), _row mirrors one host row (absolute position), _reset drops all layers.
 * The caller keeps a valid-watermark and re-mirrors rows after any invalidation.
 * absorb runs S causal query rows over cache rows [st0, T) in one submit:
 * q [S,H*(Q+R)] roped, kv_b [H*(Q+V), K] uploads once (fmt 1=int8/2=int4),
 * ctx out [S,H*V]. Returns 0 -> caller falls back to CPU. */
int  coli_vk_kv_ensure(int layer, int max_rows, int K, int Rd);
int  coli_vk_kv_row(int layer, int pos, const float *L, const float *R);
void coli_vk_kv_reset(void);
int  coli_vk_attention_absorb(ColiVkTensor **kvb, const void *w, const float *sc, int fmt, int grp,
                              float *ctx, const float *q, int layer, int S, int H,
                              int Q, int R, int V, int K, int st0, int T, float scale);
/* Two resident matmuls sharing one input x in ONE submit (q_a + kv_a prologue pair).
 * Returns 0 -> caller falls back to single-matmul calls. */
/* q-prep chain: [q_a+kv_a pair] -> rmsnorm(q latent) -> q_b in ONE submit (needs
 * rmsnorm.spv next to the main shader; returns 0 without it -> 3-submit path).
 * lnw = the q-latent RMS-norm weights [Oqa], resident per layer after first call. */
int  coli_vk_attn_qprep(int layer,
                        ColiVkTensor **qa,  const void *wqa,  const float *sqa,  int Oqa,
                        ColiVkTensor **kva, const void *wkva, const float *skva, int Okva,
                        ColiVkTensor **qb,  const void *wqb,  const float *sqb,  int Oqb,
                        int fmt, int grp, const float *lnw, float eps,
                        const float *x, int S, int I, float *q_out, float *kv_out,
                        float *lat_out /* normed q latent [S,Oqa], NULLable — DSA indexer input */);
int  coli_vk_matmul_pair(ColiVkTensor **t1p, float *y1, const void *w1, const float *s1, int O1,
                         ColiVkTensor **t2p, float *y2, const void *w2, const float *s2, int O2,
                         int fmt, const float *x, int S, int I, int grp);

/* Fused variant: absorb + resident o-projection ([Dout, H*V]) in one submit; ctx stays
 * on-device, only out [S,Dout] is read back. Falls back like absorb (returns 0). */
int  coli_vk_attention_absorb_project(ColiVkTensor **kvb, const void *w, const float *sc, int fmt, int grp,
                              ColiVkTensor **ot, const void *ow, const float *osc, int ofmt, int ogrp,
                              float *out, const float *q, int layer, int S, int H,
                              int Q, int R, int V, int K, int st0, int T, float scale, int Dout);

void   coli_vk_tensor_free(ColiVkTensor *t);
/* In-place weight swap for a resident tensor of the same shape/format (no new VRAM). Returns 0 on mismatch. */
int    coli_vk_tensor_refill(ColiVkTensor *t, const void *weights, const float *scales, int fmt, int I, int O, int gs);
size_t coli_vk_tensor_bytes(const ColiVkTensor *t);

/* 1 if the selected device is an integrated GPU (shares physical memory with
 * the host), 0 otherwise or when no device is selected. */
int coli_vk_device_integrated(void);

#ifdef __cplusplus
}
#endif

#endif

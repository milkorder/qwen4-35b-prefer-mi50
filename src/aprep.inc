// aprep.inc - speed step (g), 2026-12-16: attention prep (norms, rope, cache writes, indexer key/pool/query) batched over the chunk tokens.
// Env APREPB=1 (needs BATCH>1); n==1 (decode) keeps the per-token path. Each kernel is a copy of the per-token one with the token moved into the grid
// (or, for the pooled key, one block per pool), same float ops in the same order, so results stay bit-identical.
// Pools: pool pp is written when position 4*pp+3 is processed and reads only raw indexer keys 4*pp..4*pp+3, all written before that; in the batched
// version all raw keys of the chunk are written first, then every pool completed inside the chunk is computed in one launch (pools are independent).
// Head range A_H0/A_NH (from attn.inc) is accepted for the q heads; the default 0/16 = all heads on one card.
static int G_APREPB = 0;
static float *PB_akn, *PB_kraw;
static size_t aprepb_bytes(int ch) { return (G_APREPB && ch > 1) ? (size_t)ch * (512 + 128) * 4 : 0; }
static void alloc_aprepb(int ch) { PB_akn = dal<float>((size_t)ch * 512); PB_kraw = dal<float>((size_t)ch * 128); }
// batched BF16 projection, one block per (row, token): same 8-lane fmaf chains and hsum8 as k_mv_f (bf16 path, N != 1)
__global__ void k_mm_bf16(const uint16_t *W, int N, int K, const float *X, int T, float *out) {
    const int n = blockIdx.x, t = blockIdx.y, tid = threadIdx.x; __shared__ float S[32];
    const uint16_t *wb = W + (size_t)n * K; const float *x = X + (size_t)t * K;
    if (tid < 8) { float a = 0; for (int i = 0; i < K; i += 8) { float w = __uint_as_float((unsigned)wb[i + tid] << 16); float xv = bf16r(x[i + tid]); a = fmaf(w, xv, a); } S[tid] = a; }
    __syncthreads();
    if (tid == 0) out[(size_t)t * N + n] = hsum8(S);
}
// = k_rms2 on per-token rows: block b -> token b / per, row b % per. Row layout: in_tok rows per token, input stride xs between rows inside a token,
// token stride tin / tout elements. ws = weight stride per row (0 = shared weight).
__global__ void k_rms2_bt(const float *x, int xs, const float *w, int ws, float *y, int ys, int n, float eps, int per, int in_tok, int tin, int tout) {
    const int t = blockIdx.x / per, r = blockIdx.x % per;
    const float *xr = x + (size_t)t * tin + (size_t)r * xs; float *yr = y + (size_t)t * tout + (size_t)r * ys; const float *wr = w ? w + (size_t)r * ws : nullptr;
    __shared__ float sc;
    if (threadIdx.x == 0) { double s = 0; for (int i = 0; i < n; i++) s += (double)(xr[i] * xr[i]); float mean = (float)(s / (double)n); sc = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads(); float scale = sc;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = wr ? (xr[i] * scale) * wr[i] : xr[i] * scale; yr[i] = v; }
}
// = k_copy2d of the gate halves of q: block b -> token b/16, head b%16
__global__ void k_gate_split_b(const float *qf, float *ag) {
    const int t = blockIdx.x / 16, h = blockIdx.x % 16; const float *x = qf + (size_t)t * 8192 + (size_t)h * 512 + 256; float *y = ag + (size_t)t * 4096 + (size_t)h * 256;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) y[i] = x[i];
}
// = k_rope: block b -> token b / per, head b % per; position table row pos0 + t (+ qoff)
__global__ void k_rope_b(float *x, int stride, int per, int tok, const float *CS, const float *SN, int pos0, int qoff) {
    int j = threadIdx.x; if (j >= 32) return; const int t = blockIdx.x / per, h = blockIdx.x % per; const int pos = pos0 + t + qoff;
    float *hh = x + (size_t)t * tok + (size_t)h * stride; const float *cs = CS + (size_t)pos * 32, *sn = SN + (size_t)pos * 32;
    float x0 = hh[j], x1 = hh[j + 32];
    hh[j] = fmaf(x0, cs[j], -(x1 * sn[j])); hh[j + 32] = fmaf(x0, sn[j], x1 * cs[j]);
}
// rows of len floats, token t -> cache row pos0 + t (f16)
__global__ void k_f2h_rows_b(const float *x, uint16_t *cache, int pos0, int len) {
    const int t = blockIdx.y; const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < len) cache[(size_t)(pos0 + t) * len + i] = f2h(x[(size_t)t * len + i]);
}
// = k_pool for pools pp0 + blockIdx.x
__global__ void k_pool_b(const uint16_t *ikr, int pp0, const float *iknw, float eps, const float *CS, const float *SN, uint16_t *ipk, float *pnew) {
    const int pp = pp0 + blockIdx.x; const float *cs = CS + (size_t)(4 * pp) * 32, *sn = SN + (size_t)(4 * pp) * 32;
    __shared__ float s[128], o[128]; __shared__ float scl; int i = threadIdx.x;
    float v = h2f(ikr[(size_t)(4 * pp) * 128 + i]); for (int k = 1; k < 4; k++) v = v + h2f(ikr[(size_t)(4 * pp + k) * 128 + i]); v = v * 0.25f; s[i] = v; __syncthreads();
    if (i == 0) { double t = 0; for (int j = 0; j < 128; j++) t += (double)(s[j] * s[j]); float mean = (float)(t / 128.0); scl = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads(); o[i] = (s[i] * scl) * iknw[i]; __syncthreads();
    if (i < 32) { float x0 = o[i], x1 = o[i + 32]; float a = fmaf(x0, cs[i], -(x1 * sn[i])), b = fmaf(x0, sn[i], x1 * cs[i]); o[i] = a; o[i + 32] = b; }
    __syncthreads(); if (blockIdx.x == 0) pnew[i] = o[i];   // pnew is a 128-float scratch that nothing reads (checked by grep)
    __syncthreads(); ipk[(size_t)pp * 128 + i] = f2h(o[i]);
}
static void glin_bf16_b(const std::string &name, const float *X, float *Y, int n) {
    DW &w = getW(name); if (w.t->type != 30 || w.N == 1) { for (int t = 0; t < n; t++) glin(name, X + (size_t)t * w.K, Y + (size_t)t * w.N); return; }
    hipLaunchKernelGGL(k_mm_bf16, dim3(w.N, n), dim3(64), 0, 0, (const uint16_t *)w.d, w.N, w.K, X, n, Y); CK(hipGetLastError());
}
#include "bf16b.inc"   // session 89
#include "aprepf.inc"   // session 25
// Session 166: batched attention prep fused for sn3 (n = 2..4), env APREPSN=1 (default) / APREPSN=0 (old launches).
// k_aprep_sn = k_aprep1 (apf.inc) with blockIdx.y = token t: replaces the 7 launches k_rms2_bt(q), k_gate_split_b, k_rms2_bt(k),
// k_rope_b(q, qoff), k_rope_b(k), k_f2h_rows_b(k), k_f2h_rows_b(v). Thread 0 runs k_rms2_bt's serial double sum i = 0..255 in order,
// same scale/weight/rope expressions, same f2h cache writes -> bit-identical.
static int G_APREPSN = -1;
static inline bool aprepsn_on(int n) { if (G_APREPSN < 0) G_APREPSN = getenv("APREPSN") ? atoi(getenv("APREPSN")) : 1; return G_APREPSN != 0 && sn3_on(n); }
__global__ __launch_bounds__(256) void k_aprep_sn(const float *qf, const float *qnw, float *aq, float *agate, const float *kp, const float *knw, float *akn_,
                                                  const float *vp, uint16_t *kc, uint16_t *vc, const float *CS, const float *SN, int pos0, int qoff, float eps) {
    __shared__ float X[256]; __shared__ float sc;
    const int b = blockIdx.x, tk = blockIdx.y, t = threadIdx.x; const bool isq = b < 16; const int h = isq ? b : b - 16;
    const float *xr = isq ? qf + (size_t)tk * 8192 + (size_t)h * 512 : kp + (size_t)tk * 512 + (size_t)h * 256;
    const float *w = isq ? qnw : knw; const int pos = pos0 + tk + (isq ? qoff : 0);
    const float *cs = CS + (size_t)pos * 32, *sn = SN + (size_t)pos * 32;
    X[t] = xr[t];
    if (isq) agate[(size_t)tk * 4096 + (size_t)h * 256 + t] = qf[(size_t)tk * 8192 + (size_t)h * 512 + 256 + t];
    __syncthreads();
    if (t == 0) { double s = 0; for (int i = 0; i < 256; i++) s += (double)(X[i] * X[i]); float mean = (float)(s / (double)256); sc = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads();
    const float v = (X[t] * sc) * w[t];
    __syncthreads();
    X[t] = v;
    __syncthreads();
    if (t < 32) { const float x0 = X[t], x1 = X[t + 32]; X[t] = fmaf(x0, cs[t], -(x1 * sn[t])); X[t + 32] = fmaf(x0, sn[t], x1 * cs[t]); }
    __syncthreads();
    const float o = X[t];
    if (isq) aq[(size_t)tk * 4096 + (size_t)h * 256 + t] = o;
    else { akn_[(size_t)tk * 512 + (size_t)h * 256 + t] = o; kc[(size_t)(pos0 + tk) * 512 + (size_t)h * 256 + t] = f2h(o); vc[(size_t)(pos0 + tk) * 512 + (size_t)h * 256 + t] = f2h(vp[(size_t)tk * 512 + (size_t)h * 256 + t]); }
}
// k_iq_nr_sn: indexer query norm + rope in place, one block per (iq head, token): replaces k_rms2_bt(B_iq) + k_rope_b(B_iq).
// 128 rows, thread 0 serial double sum i = 0..127 in k_rms2_bt's order, then k_rope_b's rotation on dims 0..63 -> bit-identical.
__global__ __launch_bounds__(128) void k_iq_nr_sn(float *iq, const float *w, const float *CS, const float *SN, int pos0, float eps) {
    __shared__ float X[128]; __shared__ float sc;
    const int h = blockIdx.x, tk = blockIdx.y, t = threadIdx.x;
    float *xr = iq + (size_t)tk * 512 + (size_t)h * 128;
    const int pos = pos0 + tk; const float *cs = CS + (size_t)pos * 32, *sn = SN + (size_t)pos * 32;
    X[t] = xr[t];
    __syncthreads();
    if (t == 0) { double s = 0; for (int i = 0; i < 128; i++) s += (double)(X[i] * X[i]); float mean = (float)(s / (double)128); sc = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads();
    const float v = (X[t] * sc) * w[t];
    __syncthreads();
    X[t] = v;
    __syncthreads();
    if (t < 32) { const float x0 = X[t], x1 = X[t + 32]; X[t] = fmaf(x0, cs[t], -(x1 * sn[t])); X[t + 32] = fmaf(x0, sn[t], x1 * cs[t]); }
    __syncthreads();
    xr[t] = X[t];
}

static void aprep_batched(LState &s, const std::string &p, int p0, int n) {
    if (p0 + n - 1 >= NCTX) { fprintf(stderr, "position %d over context %d\n", p0 + n - 1, NCTX); exit(7); }
    const int qoff = G_MUT == 4 ? 1 : 0;
    const bool full = (A_H0 == 0 && A_NH == 16);
    const int k0 = A_H0 / 8, nk = (A_H0 + A_NH - 1) / 8 - k0 + 1;   // KV heads touched by q heads [A_H0, A_H0 + A_NH)
    const bool asn = full && aprepsn_on(n);
    if (asn) {
        hipLaunchKernelGGL(k_aprep_sn, dim3(18, n), dim3(256), 0, 0, B_qfull, FW(p + "attn_q_norm.weight"), B_aqn, B_agate, B_kproj, FW(p + "attn_k_norm.weight"), PB_akn,
                           B_vproj, s.kc, s.vc, D_CS, D_SN, p0, qoff, 1e-6f);
    } else if (full) {
        hipLaunchKernelGGL(k_rms2_bt, dim3(16 * n), dim3(64), 0, 0, B_qfull, 512, FW(p + "attn_q_norm.weight"), 0, B_aqn, 256, 256, 1e-6f, 16, 16, 8192, 4096);
        hipLaunchKernelGGL(k_gate_split_b, dim3(16 * n), dim3(256), 0, 0, B_qfull, B_agate);
        hipLaunchKernelGGL(k_rms2_bt, dim3(2 * n), dim3(64), 0, 0, B_kproj, 256, FW(p + "attn_k_norm.weight"), 0, PB_akn, 256, 256, 1e-6f, 2, 2, 512, 512);
        hipLaunchKernelGGL(k_rope_b, dim3(16 * n), dim3(32), 0, 0, B_aqn, 256, 16, 4096, D_CS, D_SN, p0, qoff);
        hipLaunchKernelGGL(k_rope_b, dim3(2 * n), dim3(32), 0, 0, PB_akn, 256, 2, 512, D_CS, D_SN, p0, 0);
        hipLaunchKernelGGL(k_f2h_rows_b, dim3(2, n), dim3(256), 0, 0, PB_akn, s.kc, p0, 512);
        hipLaunchKernelGGL(k_f2h_rows_b, dim3(2, n), dim3(256), 0, 0, B_vproj, s.vc, p0, 512);
    } else {
        hipLaunchKernelGGL(k_rms2_bt_r, dim3(A_NH * n), dim3(64), 0, 0, B_qfull, 512, FW(p + "attn_q_norm.weight"), 0, B_aqn, 256, 256, 1e-6f, A_NH, 16, 8192, 4096, A_H0);
        hipLaunchKernelGGL(k_gate_split_b_r, dim3(A_NH * n), dim3(256), 0, 0, B_qfull, B_agate, A_H0, A_NH);
        hipLaunchKernelGGL(k_rms2_bt_r, dim3(nk * n), dim3(64), 0, 0, B_kproj, 256, FW(p + "attn_k_norm.weight"), 0, PB_akn, 256, 256, 1e-6f, nk, 2, 512, 512, k0);
        hipLaunchKernelGGL(k_rope_b_r, dim3(A_NH * n), dim3(32), 0, 0, B_aqn, 256, 16, 4096, D_CS, D_SN, p0, qoff, A_H0);
        hipLaunchKernelGGL(k_rope_b_r, dim3(nk * n), dim3(32), 0, 0, PB_akn, 256, 2, 512, D_CS, D_SN, p0, 0, k0);
        hipLaunchKernelGGL(k_f2h_rows_b_r, dim3((nk * 256 + 255) / 256, n), dim3(256), 0, 0, PB_akn, s.kc, p0, k0, nk);
        hipLaunchKernelGGL(k_f2h_rows_b_r, dim3((nk * 256 + 255) / 256, n), dim3(256), 0, 0, B_vproj, s.vc, p0, k0, nk);
    }
    pp_lap(PP_APQKV);   // session 25 PROF: q/k norms, gate split, rope, k/v cache writes
    glin_bf16_aprep(p + "indexer.k_proj.weight", B_mixed1, PB_kraw, n);
    hipLaunchKernelGGL(k_f2h_rows_b, dim3(1, n), dim3(128), 0, 0, PB_kraw, s.ikr, p0, 128);
    const int pp0 = p0 / 4, pp1 = (p0 + n) / 4;   // pools completed at positions p0..p0+n-1 are pp0 .. pp1-1 (same as counting n_pool > old_pool per token)
    if (pp1 > pp0) hipLaunchKernelGGL(k_pool_b, dim3(pp1 - pp0), dim3(128), 0, 0, s.ikr, pp0, FW(p + "indexer.k_norm.weight"), 1e-6f, D_CS, D_SN, s.ipk, pnew);
    pp_lap(PP_APIK);   // session 25 PROF: indexer k projection + raw key write + pooling
    glin_bf16_aprep(p + "indexer.q_proj.weight", B_mixed1, B_iq, n);
    if (asn) {
        hipLaunchKernelGGL(k_iq_nr_sn, dim3(4, n), dim3(128), 0, 0, B_iq, FW(p + "indexer.q_norm.weight"), D_CS, D_SN, p0, 1e-6f);
    } else {
    hipLaunchKernelGGL(k_rms2_bt, dim3(4 * n), dim3(64), 0, 0, B_iq, 128, FW(p + "indexer.q_norm.weight"), 0, B_iq, 128, 128, 1e-6f, 4, 4, 512, 512);
    hipLaunchKernelGGL(k_rope_b, dim3(4 * n), dim3(32), 0, 0, B_iq, 128, 4, 512, D_CS, D_SN, p0, 0);
    }
    CK(hipGetLastError());
}

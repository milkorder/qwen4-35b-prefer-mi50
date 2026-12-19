// span.inc - speed step (a), 2026-12-16: layer_span() = layer_tok() for n consecutive tokens of one layer, with every dense Q8_0 projection
#include "hc.inc"   // step (f) batched hc mixes (before hc_mix_b)
// (hc down/up, qkv_gate, beta_alpha, ssm_out, attn q/k/v/output, shared expert gate/up/down) done as ONE batched int8 GEMM (k_mm_q8_0) that keeps
// each output's exact summing order (per-32 block integer dot of 4-element lanes, fmaf over blocks per lane, then hsum8), so results stay
// bit-identical to the one-token engine. Everything else (norms, GDN recurrence, attention, router, experts, F32/BF16 projections) still runs
// per token in token order, on per-token slices of batch buffers. Enabled with env BATCH=<chunk tokens> (0/1 = step-9b one-token path).
static int BATCH = 0;
static float *B_xn, *B_li, *B_lo, *B_hg, *B_mixed1, *B_inj1, *B_ao, *B_mixed2, *B_inj2, *B_qkvz, *B_gba, *B_gfo, *B_qfull, *B_kproj, *B_vproj, *B_aqn, *B_agate, *B_iq,
    *B_agated, *B_flg, *B_fwn, *B_fmoe, *B_fsg, *B_fsu, *B_fssw, *B_fsh, *B_fsgl; static int *B_ftk; static float *B_fprobs; static uint16_t *BA_D0; static int8_t *BA_Q; static const float *BA_PREQ = nullptr; static bool BA_KEEPQ = false;
static const size_t B_PER_TOK_F = 8192 + 260 + 256 + 8192 + 2048 + 4 + 2048 + 2048 + 4 + 12288 + 64 + 4096 + 8192 + 512 + 512 + 4096 + 4096 + 512 + 4096 + 256 + 8 + 2048 + 512 + 512 + 512 + 2048 + 1;
static size_t batch_bytes(int ch) { return ch > 1 ? (size_t)ch * (B_PER_TOK_F * 4 + 8 * 4 + 8192 + 8192 / 32 * 2) + 64 * 16 * 30 : 0; }
static void alloc_batch(int ch) {
    size_t c = ch; B_xn = dal<float>(c * 8192); B_li = dal<float>(c * 260); B_lo = dal<float>(c * 256); B_hg = dal<float>(c * 8192); B_mixed1 = dal<float>(c * 2048); B_inj1 = dal<float>(c * 4);
    B_ao = dal<float>(c * 2048); B_mixed2 = dal<float>(c * 2048); B_inj2 = dal<float>(c * 4); B_qkvz = dal<float>(c * 12288); B_gba = dal<float>(c * 64); B_gfo = dal<float>(c * 4096);
    B_qfull = dal<float>(c * 8192); B_kproj = dal<float>(c * 512); B_vproj = dal<float>(c * 512); B_aqn = dal<float>(c * 4096); B_agate = dal<float>(c * 4096); B_iq = dal<float>(c * 512);
    B_agated = dal<float>(c * 4096); B_flg = dal<float>(c * 256); B_fwn = dal<float>(c * 8); B_fmoe = dal<float>(c * 2048); B_fsg = dal<float>(c * 512); B_fsu = dal<float>(c * 512);
    B_fssw = dal<float>(c * 512); B_fsh = dal<float>(c * 2048); B_fsgl = dal<float>(c * 1); B_ftk = dal<int>(c * 8); B_fprobs = dal<float>(c * 256); BA_D0 = dal<uint16_t>(c * 8192 / 32); BA_Q = dal<int8_t>(c * 8192);
}
// batched Q8_0 x Q8_0-activation GEMM: block = 64 weight rows x 16 tokens, 256 threads; thread = 1 row x 4 tokens, 8 lane accumulators per token.
__global__ __launch_bounds__(256) void k_mm_q8_0(const uint8_t *W, size_t rb, int N, int K, const uint16_t *yd, const int8_t *yq, int T, float *out) {
    const int n0 = blockIdx.x * 64, t0 = blockIdx.y * 16, tid = threadIdx.x, r = tid & 63, tg = tid >> 6, nb = K / 32;
    __shared__ int Wq[64][33]; __shared__ float Wd[64][4]; __shared__ int Xq[16][33]; __shared__ float Xd[16][4];
    float acc[4][8]; for (int j = 0; j < 4; j++) for (int l = 0; l < 8; l++) acc[j][l] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
        { const int lr = tid >> 2, bb = tid & 3, n = n0 + lr, b = b0 + bb;
          if (n < N && b < nb) { const uint8_t *p = W + (size_t)n * rb + (size_t)b * 34; Wd[lr][bb] = h2f(rd16(p)); const uint16_t *q16 = (const uint16_t *)(p + 2);
              for (int l = 0; l < 8; l++) Wq[lr][bb * 8 + l] = (int)((uint32_t)q16[2 * l] | ((uint32_t)q16[2 * l + 1] << 16)); }
          else { Wd[lr][bb] = 0.0f; for (int l = 0; l < 8; l++) Wq[lr][bb * 8 + l] = 0; } }
        if (tid < 64) { const int lt = tid >> 2, bb = tid & 3, t = t0 + lt, b = b0 + bb;
          if (t < T && b < nb) { Xd[lt][bb] = h2f(yd[(size_t)t * nb + b]); const int *q = (const int *)(yq + ((size_t)t * nb + b) * 32); for (int l = 0; l < 8; l++) Xq[lt][bb * 8 + l] = q[l]; }
          else { Xd[lt][bb] = 0.0f; for (int l = 0; l < 8; l++) Xq[lt][bb * 8 + l] = 0; } }
        __syncthreads();
        const int nbb = min(4, nb - b0);
        for (int bb = 0; bb < nbb; bb++) { const float dw = Wd[r][bb];
            for (int j = 0; j < 4; j++) { const int lt = tg * 4 + j; const float d = dw * Xd[lt][bb];
                for (int l = 0; l < 8; l++) { const int s = __builtin_amdgcn_sdot4(Wq[r][bb * 8 + l], Xq[lt][bb * 8 + l], 0, false); acc[j][l] = fmaf(d, (float)s, acc[j][l]); } } }
        __syncthreads();
    }
    const int n = n0 + r; if (n < N) for (int j = 0; j < 4; j++) { const int t = t0 + tg * 4 + j; if (t < T) out[(size_t)t * N + n] = hsum8(acc[j]); }
}

// batched router (speed phase, 2026-12-16 ~4:20 PM PST): one block per token, same code and order as k_route (probs kept in thread-private
// memory instead of the shared fprobs scratch, same values), so each token's top-8 ids and weights are bit-identical to the one-token kernel.
__global__ void k_route_b(const float *LG, float *PR, int *TK, float *WN, int mut) {
    const int t = blockIdx.x; if (threadIdx.x) return;
    const float *lg = LG + (size_t)t * 256; int *topk = TK + (size_t)t * 8; float *wn = WN + (size_t)t * 8;
    float *probs = PR + (size_t)t * 256;   // global scratch per token, like the original fprobs (thread-private arrays were tried first: not bit-exact)
    float mx = -INFINITY; for (int i = 0; i < 256; i++) mx = (mx < lg[i]) ? lg[i] : mx;
    double sum = 0; for (int g = 0; g < 32; g++) { float v[8]; for (int l = 0; l < 8; l++) { v[l] = v_expf_s(lg[g * 8 + l] - mx); probs[g * 8 + l] = v[l]; } sum += (double)hsum8(v); }
    float inv = (float)(1.0 / sum); for (int i = 0; i < 256; i++) probs[i] *= inv;
    bool used[256]; for (int i = 0; i < 256; i++) used[i] = false;
    for (int k = 0; k < 8; k++) { int b = -1; for (int i = 0; i < 256; i++) if (!used[i] && (b < 0 || probs[i] > probs[b])) b = i; used[b] = true; topk[k] = b; }
    double sd = 0; for (int k = 0; k < 8; k++) sd += probs[topk[k]];
    float s = (float)sd; s = (s < 6.103515625e-5f) ? 6.103515625e-5f : s;
    for (int k = 0; k < 8; k++) wn[k] = mut == 8 ? probs[topk[k]] : __fdiv_rn(probs[topk[k]], s);
}
// batched F32 projection (router ffn_gate_inp, shared-expert gate_inp_shexp): one block per (row, token), same 8-lane fmaf chains and hsum8 as k_mv_f.
__global__ void k_mm_f32(const float *W, int N, int K, const float *X, int T, float *out) {
    const int n = blockIdx.x, t = blockIdx.y, tid = threadIdx.x; __shared__ float S[32];
    const float *wf = W + (size_t)n * K; const float *x = X + (size_t)t * K;
    if (tid < 8) { float a = 0; for (int i = 0; i < K; i += 8) a = fmaf(wf[i + tid], x[i + tid], a); S[tid] = a; }
    __syncthreads();
    if (tid == 0) out[(size_t)t * N + n] = hsum8(S);
}
#include "mmf.inc"
#include "rtf.inc"   // session 24
#include "q8f.inc"   // session 26
#include "moutf.inc"
#include "moutq.inc"   // session 27
#include "hcdf.inc"
#include "hcdf2.inc"
#include "hcb2.inc"
#include "hcb3.inc"   // session 130   // session 29
#include "hcrf.inc"   // session 30
#include "rmsb.inc"   // session 92
static int G_NOMM = 0;   // env NOMM=1: glin_b falls back to the per-token path (for A/B checks)
#include "q8pf.inc"   // session 76
#include "q8pf2.inc"   // session 81
#include "q8pf3.inc"   // session 84
#include "q8pf4.inc"
#include "q8pf5.inc"
#include "q8pf6.inc"   // session 131   // session 129   // session 86
#include "q8pf8.inc"   // session 172
#include "q8qb.inc"   // session 87
#include "f32b.inc"   // session 90
#include "f32b2.inc"   // session 118
#include "sn3.inc"
#include "q5k_fast.inc"
static void glin_b(const std::string &name, const float *X, float *Y, int n) {   // X: n rows of K, Y: n rows of N
    DW &w = getW(name); const int ty = w.t->type, K = w.K, N = w.N;
    if (ty == 0 && N == 1 && n > 1 && G_MMF) { hipLaunchKernelGGL(k_mv_f1_b, dim3(n), dim3(64), 0, 0, w.d, K, X, Y); CK(hipGetLastError()); } else
    if (ty == 0 && N != 1 && n > 1 && !G_NOMM && !(getenv("NOF32B") && atoi(getenv("NOF32B")))) {
        if (sn3_on(n) && (K % 4 == 0) && !(((uintptr_t)w.d | (uintptr_t)X) & 15)) sn3_f32_mv((const float *)w.d, N, K, X, n, Y); else
        if (G_F32B == 2 && G_RTF == 1 && K <= 2048 && N % 16 == 0 && K % 64 == 0) hipLaunchKernelGGL(k_mm_f32_t16, dim3(N / 16, (n + 31) / 32), dim3(256), 0, 0, (const float *)w.d, N, K, X, n, Y); else   // session 118
        if (G_F32B == 1 && G_RTF == 1 && K <= 2048 && N % 4 == 0 && K % 512 == 0) hipLaunchKernelGGL(k_mm_f32_t4, dim3(N / 4, (n + 31) / 32), dim3(256), 0, 0, (const float *)w.d, N, K, X, n, Y); else   // session 90
        if (G_RTF == 1 && K <= 2048) hipLaunchKernelGGL(k_mm_f32_t, dim3(N, (n + 31) / 32), dim3(256), 0, 0, (const float *)w.d, N, K, X, n, Y); else
        hipLaunchKernelGGL(k_mm_f32, dim3(N, n), dim3(64), 0, 0, (const float *)w.d, N, K, X, n, Y); CK(hipGetLastError());
    } else    if (ty == 8 && n > 1 && !G_NOMM) {
        const int nbk = n * (K / 32);
        if (BA_PREQ == X) { if (!BA_KEEPQ) BA_PREQ = nullptr; } else {
                if (G_Q8QB >= 1) hipLaunchKernelGGL(k_quant_q8_0_p, dim3((nbk * 32 + 255) / 256), dim3(256), 0, 0, X, nbk, BA_D0, BA_Q); else   // session 87
        hipLaunchKernelGGL(k_quant_q8_0, dim3((nbk + 63) / 64), dim3(64), 0, 0, X, nbk, BA_D0, BA_Q);
        BA_PREQ = BA_KEEPQ ? X : nullptr; }
        if (sn3_on(n) && !w.rp) sn3_q8_mv(w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); else
        if (w.rp) hipLaunchKernelGGL(k_mm_q8_0_rp, dim3((N + 63) / 64, (n + 15) / 16), dim3(256), 0, 0, w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); else   // session 41
        if (G_HCDF == 2 && N <= 320 && K >= 4096 && K % 128 == 0) hipLaunchKernelGGL(k_mm_q8_0_hcd2, dim3((N + 15) / 16, (n + 31) / 32), dim3(256), 0, 0, w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); else   // session 122: hc_down_mv (N=256/260, K=8192)
        if (G_HCDF == 1 && N == 260) hipLaunchKernelGGL(k_mm_q8_0_r16, dim3((N + 15) / 16, (n + 15) / 16), dim3(64), 0, 0, w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); else   // session 29: hc down only
        if (G_Q8F == 1 && (N + 63) / 64 <= 65535) hipLaunchKernelGGL(k_mm_q8_0_s, dim3((n + 15) / 16, (N + 63) / 64), dim3(256), 0, 0, w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); else
        if (G_Q8PF == 2 && ((N + 63) / 64) * ((n + 31) / 32) >= 480) hipLaunchKernelGGL(k_mm_q8_0_pf32, dim3((N + 63) / 64, (n + 31) / 32), dim3(256), 0, 0, w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); else   // session 81
        if (G_Q8PF == 8 && n > 4 && K % 128 == 0 && ((N + 63) / 64) * ((n + 31) / 32) >= 240) hipLaunchKernelGGL(k_mm_q8_0_pf8, dim3((N + 63) / 64, (n + 31) / 32), dim3(256), 0, 0, w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); else   // session 172
        if (G_Q8PF == 8 && n > 4 && K % 128 == 0) hipLaunchKernelGGL(k_mm_q8_0_pf8_16, dim3((N + 63) / 64, (n + 15) / 16), dim3(256), 0, 0, w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); else
        if (G_Q8PF == 8 && K % 128 == 0) hipLaunchKernelGGL(k_mm_q8_0_pf3, dim3((N + 63) / 64, (n + 15) / 16), dim3(256), 0, 0, w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); else
        if (G_Q8PF == 7 && K % 128 == 0 && N >= 8192 && ((N + 127) / 128) * ((n + 31) / 32) >= 180) hipLaunchKernelGGL(k_mm_q8_0_pf6, dim3((N + 127) / 128, (n + 31) / 32), dim3(256), 0, 0, w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); else   // session 132
        if (G_Q8PF == 7 && K % 128 == 0) hipLaunchKernelGGL(k_mm_q8_0_pf3, dim3((N + 63) / 64, (n + 15) / 16), dim3(256), 0, 0, w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); else
        if (G_Q8PF == 6 && K % 128 == 0 && ((N + 127) / 128) * ((n + 31) / 32) >= 180) hipLaunchKernelGGL(k_mm_q8_0_pf6, dim3((N + 127) / 128, (n + 31) / 32), dim3(256), 0, 0, w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); else   // session 131
        if (G_Q8PF == 6 && K % 128 == 0) hipLaunchKernelGGL(k_mm_q8_0_pf3, dim3((N + 63) / 64, (n + 15) / 16), dim3(256), 0, 0, w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); else
        if (G_Q8PF == 5 && K % 128 == 0 && ((N + 63) / 64) * ((n + 31) / 32) >= 120) hipLaunchKernelGGL(k_mm_q8_0_pf5, dim3((N + 63) / 64, (n + 31) / 32), dim3(256), 0, 0, w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); else   // session 129
        if (G_Q8PF == 5 && K % 128 == 0) hipLaunchKernelGGL(k_mm_q8_0_pf3, dim3((N + 63) / 64, (n + 15) / 16), dim3(256), 0, 0, w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); else
        if (G_Q8PF == 4 && K % 128 == 0) hipLaunchKernelGGL(k_mm_q8_0_pf4, dim3((N + 63) / 64, (n + 15) / 16), dim3(256), 0, 0, w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); else   // session 86
        if (G_Q8PF == 3 && K % 128 == 0) hipLaunchKernelGGL(k_mm_q8_0_pf3, dim3((N + 63) / 64, (n + 15) / 16), dim3(256), 0, 0, w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); else   // session 84
        if (G_Q8PF >= 1 && G_Q8PF <= 8) hipLaunchKernelGGL(k_mm_q8_0_pf, dim3((N + 63) / 64, (n + 15) / 16), dim3(256), 0, 0, w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); else   // session 76
        hipLaunchKernelGGL(k_mm_q8_0, dim3((N + 63) / 64, (n + 15) / 16), dim3(256), 0, 0, w.d, w.rb, N, K, BA_D0, BA_Q, n, Y); CK(hipGetLastError());
    } else if (ty == 13 && n > 1 && !G_NOMM && q5kf_on()) {
        q5k_fast_run(w.d, w.rb, N, K, X, n, Y);
    } else for (int t = 0; t < n; t++) glin(name, X + (size_t)t * K, Y + (size_t)t * N);
}
#include "apf.inc"   // session 61
#include "plen.inc"   // session 63
#include "shgu.inc"   // session 68
#include "hcmq.inc"   // session 54 (before hcf.inc)
#include "hcrx.inc"   // session 64 (before hcf.inc)
#include "hcf.inc"
// Session 157: Parallel float64 tree-sum RMSNorm for non-Q8_0 hc_mix_b (blk.40 Q5_K hc_attn/hc_ffn/hc_head, n >= 1).
// Same parallel reduction order as k_hc_rmsq_bp (hcb3.inc): 256 threads x 2 float4s (8 floats/thread) in registers,
// wave64 __shfl_down double sum -> 4-element LDS WS[4] -> thread 0 scalar mean/rsqrt -> coalesced float4 normalized store.
// Only 36 bytes LDS, zero extra VRAM; gated to G_MTP != 0 && G_RMSP == 1 so MTP=0 is 100% untouched.
__global__ __launch_bounds__(256, 4) void k_hc_rms_bp(
    const float *__restrict__ x, const float *__restrict__ w,
    float *__restrict__ y, float eps) {
    const int b = blockIdx.x, stm = b & 3, tid = threadIdx.x;
    const float4 *__restrict__ xr4 = (const float4 *)(x + (size_t)b * 2048);
    const float4 *__restrict__ wr4 = (const float4 *)(w + (size_t)stm * 2048);
    float4 *__restrict__ yr4 = (float4 *)(y + (size_t)b * 2048);

    const float4 a = xr4[tid];
    const float4 c = xr4[tid + 256];
    double ps = (double)(a.x * a.x) + (double)(a.y * a.y) + (double)(a.z * a.z) + (double)(a.w * a.w)
              + (double)(c.x * c.x) + (double)(c.y * c.y) + (double)(c.z * c.z) + (double)(c.w * c.w);
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) ps += __shfl_down(ps, off, 64);
    __shared__ double WS[4];
    __shared__ float sc;
    if ((tid & 63) == 0) WS[tid >> 6] = ps;
    __syncthreads();
    if (tid == 0) {
        const double s = ((WS[0] + WS[1]) + WS[2]) + WS[3];
        const float mean = (float)(s / 2048.0);
        sc = __fdiv_rn(1.0f, sqrtf(mean + eps));
    }
    __syncthreads();
    const float scale = sc;

    const float4 wa = wr4[tid];
    const float4 wc = wr4[tid + 256];
    yr4[tid] = make_float4((a.x * scale) * wa.x, (a.y * scale) * wa.y, (a.z * scale) * wa.z, (a.w * scale) * wa.w);
    yr4[tid + 256] = make_float4((c.x * scale) * wc.x, (c.y * scale) * wc.y, (c.z * scale) * wc.z, (c.w * scale) * wc.w);
}
static void hc_mix_b(float *R, int n, const std::string &norm, const std::string &down, const std::string &upn, bool has_inj, float *Bm, float *Bi) {
    if (n == 1 && G_HCF && hc_fast1(R, norm, down, upn, has_inj, Bm, Bi)) return;
    const int nd = getW(down).N, nlo = has_inj ? nd - 4 : nd;
    if (G_HCB == 3 && n > 1 && G_HCRF == 1 && getW(down).t->type == 8 && !G_NOMM) { hipLaunchKernelGGL(k_hc_rmsq_bp, dim3(4 * n), dim3(256), 0, 0, R, FW(norm), B_xn, BA_D0, BA_Q, 1e-6f); BA_PREQ = B_xn; } else   // session 130
    if (G_HCB == 2 && n > 1 && G_HCRF == 1 && getW(down).t->type == 8 && !G_NOMM) { hipLaunchKernelGGL(k_hc_rmsq_b, dim3(4 * n), dim3(256), 0, 0, R, FW(norm), B_xn, BA_D0, BA_Q, 1e-6f); BA_PREQ = B_xn; } else   // session 125
    if (G_MTP != 0 && G_RMSP == 1) hipLaunchKernelGGL(k_hc_rms_bp, dim3(4 * n), dim3(256), 0, 0, R, FW(norm), B_xn, 1e-6f); else   // session 157: parallel RMSNorm for non-Q8_0 hc_mix_b (blk.40 Q5_K, n >= 1)
        if (G_RMSB == 1 && G_HCB && n > 1 && G_HCRF == 1) hipLaunchKernelGGL(k_rms2_b_m, dim3((4 * n + 15) / 16), dim3(256), 0, 0, R, 2048, FW(norm), 2048, B_xn, 2048, 2048, 1e-6f, 4, 4 * n); else   // session 92
    if (G_HCB && n > 1 && G_HCRF == 1) hipLaunchKernelGGL(k_rms2_b_l, dim3(4 * n), dim3(256), 0, 0, R, 2048, FW(norm), 2048, B_xn, 2048, 2048, 1e-6f, 1.0f, 0, 4); else   // session 30
    if (G_HCB && n > 1) hipLaunchKernelGGL(k_rms2_b, dim3(4 * n), dim3(256), 0, 0, R, 2048, FW(norm), 2048, B_xn, 2048, 2048, 1e-6f, 1.0f, 0, 4);
    else for (int t = 0; t < n; t++) hipLaunchKernelGGL(k_rms2, dim3(4), dim3(256), 0, 0, R + (size_t)t * 8192, 2048, FW(norm), 2048, B_xn + (size_t)t * 8192, 2048, 2048, 1e-6f, 1.0f, 0);
    pp_lap(PP_HCRMS);   // session 26: also for n > 1 (PROF only)
    glin_b(down, B_xn, B_li, n);
    pp_lap(PP_HCDOWN);   // session 26: also for n > 1 (PROF only)
    if (G_HCB && n > 1) hipLaunchKernelGGL(k_hc_post_b, dim3(n), dim3(256), 0, 0, B_li, nd, nlo, has_inj ? 1 : 0, B_lo, has_inj ? Bi : (float *)nullptr, G_MUT);
    else for (int t = 0; t < n; t++) hipLaunchKernelGGL(k_hc_post, dim3(1), dim3(256), 0, 0, B_li + (size_t)t * nd, nd, nlo, has_inj ? 1 : 0, B_lo + (size_t)t * nlo, has_inj ? Bi + (size_t)t * 4 : (float *)nullptr, G_MUT);
    pp_lap(PP_HCPOST);   // session 26: also for n > 1 (PROF only)
    glin_b(upn, B_lo, B_hg, n);
    pp_lap(PP_HCUP);   // session 26: also for n > 1 (PROF only)
    if (G_HCB && n > 1) hipLaunchKernelGGL(k_hc_mix_b, dim3(8, n), dim3(256), 0, 0, B_xn, B_hg, Bm);
    else for (int t = 0; t < n; t++) hipLaunchKernelGGL(k_hc_mix, dim3(8), dim3(256), 0, 0, B_xn + (size_t)t * 8192, B_hg + (size_t)t * 8192, Bm + (size_t)t * 2048);
}
// session 62 (PLEH=1): decode PLE host gather hoisted to the start of the token step. ple_tok (layer 1) did 16 preads + a blocking
// hipMemcpy to P_RAW in the middle of the step, which waits for all queued GPU work (layer 0 + layer 1 so far) and leaves the GPU idle while
// the host reads the file and restarts launching. ple_prefetch does the same preads and the same copy into P_RAW right after the previous
// step's logits copy (GPU already idle); ple_tok then skips its copy for that position. Same bytes in P_RAW -> bit-identical.
static int G_PLEH = 0, PLEH_POS = -1;
static void ple_gather_upload(int pos, const int *toks) {
    uint64_t rows[16]; ple_rows(toks, pos, rows); const GTensor &tt = MD.T("per_layer_token_embd.weight"); const GFile &gf = MD.f[tt.shard - 1]; const size_t rb = 72;
    uint8_t raw[16 * 72]; for (int h = 0; h < 16; h++) if (pread(gf.fd, raw + h * rb, rb, tt.abs_off + rows[h] * rb) != (ssize_t)rb) { perror("pread ple"); exit(5); }
    CK(hipMemcpy(P_RAW, raw, sizeof raw, hipMemcpyHostToDevice));
}
static void ple_prefetch(int pos, const int *toks) { ple_gather_upload(pos, toks); PLEH_POS = pos; }
static void ple_tok(float *res, int pos, const int *toks) {   // = layer_tok's layer-1 PLE block, unchanged
    std::string p = LP(1); const size_t rb = 72;
    if (G_PLEH == 1 && PLEH_POS == pos) PLEH_POS = -1; else ple_gather_upload(pos, toks);   // session 62
    hipLaunchKernelGGL(k_iq4nl_rows, dim3(16), dim3(128), 0, 0, P_RAW, rb, 128, 16, P_emb);
    pp_lap(PP_P_EMB);   // session 63 sub-laps (PROF only)
    glin(p + "ple_key.weight", P_emb, P_key); pp_lap(PP_P_KEY); glin(p + "ple_value.weight", P_emb, P_val); pp_lap(PP_P_VAL);
    if (G_PLEN == 1) {   // session 63
    hipLaunchKernelGGL(k_rms2s, dim3(4), dim3(256), 0, 0, P_key, FW(p + "ple_norm_key.weight"), P_kn, 1e-6f);
    hipLaunchKernelGGL(k_rms2s, dim3(4), dim3(256), 0, 0, res, FW(p + "ple_norm_query.weight"), P_qn, 1e-6f);
    hipLaunchKernelGGL(k_ple_gate_s, dim3(4), dim3(256), 0, 0, P_kn, P_qn, P_gate, 1.0f / sqrtf(2048.0f)); pp_lap(PP_P_KQG);
    hipLaunchKernelGGL(k_ple_gated, dim3(32), dim3(256), 0, 0, P_val, P_gate, P_gated);
    hipLaunchKernelGGL(k_rms2s, dim3(4), dim3(256), 0, 0, P_gated, FW(p + "ple_norm_conv.weight"), P_normd, 1e-6f); pp_lap(PP_P_RC);
    } else {
    hipLaunchKernelGGL(k_rms2, dim3(4), dim3(256), 0, 0, P_key, 2048, FW(p + "ple_norm_key.weight"), 2048, P_kn, 2048, 2048, 1e-6f, 1.0f, 0);
    hipLaunchKernelGGL(k_rms2, dim3(4), dim3(256), 0, 0, res, 2048, FW(p + "ple_norm_query.weight"), 2048, P_qn, 2048, 2048, 1e-6f, 1.0f, 0);
    hipLaunchKernelGGL(k_ple_gate, dim3(1), dim3(64), 0, 0, P_kn, P_qn, P_gate, 1.0f / sqrtf(2048.0f)); pp_lap(PP_P_KQG);
    hipLaunchKernelGGL(k_ple_gated, dim3(32), dim3(256), 0, 0, P_val, P_gate, P_gated);
    hipLaunchKernelGGL(k_rms2, dim3(4), dim3(256), 0, 0, P_gated, 2048, FW(p + "ple_norm_conv.weight"), 2048, P_normd, 2048, 2048, 1e-6f, 1.0f, 0); pp_lap(PP_P_RC); }
    hipLaunchKernelGGL(k_ple_conv, dim3(32), dim3(256), 0, 0, P_normd, PLE_HIST, (const uint16_t *)getW(p + "ple_conv1d.weight").d, P_co, G_MUT);
    hipLaunchKernelGGL(k_ple_add, dim3(32), dim3(256), 0, 0, res, P_gated, P_co);
}
#include "grp.inc"
#include "attn.inc"
#include "gdnw.inc"   // session 52 (before gdn.inc)
#include "gdnf2.inc"   // session 53 (before gdn.inc)
#include "gdn.inc"
#include "aprep.inc"
#include "pleb.inc"
#include "shb.inc"
#include "routep.inc"
#include "routef2.inc"   // session 48
#include "rfuse.inc"   // session 50
#include "routeb2.inc"   // session 91
#include "rfuse2.inc"   // session 51 (RFUSE=2)
#include "rfuse3.inc"   // session 51b (RFUSE=3)
#include "expf2.inc"   // session 31 (before expf.inc)
#include "expf3.inc"   // session 49 (before expf.inc)
#include "expf4.inc"   // session 59 (before expf.inc)
#include "expf5.inc"   // session 104
#include "expd.inc"   // session 105
#include "expf.inc"
#include "sn3_moe.inc"
#define TS_(B, w) ((B) + (size_t)t * (w))
static void layer_span_tail(const std::string &p, float *R, int n) {
    pp_lap(PP_MOPROJ);   // session 27: mixer_out split (PROF only)
    if (G_MOUTF >= 1 && n > 1) hipLaunchKernelGGL(k_hc_combine_b, dim3(32, n), dim3(256), 0, 0, R, B_ao, B_inj1, G_MUT); else
    for (int t = 0; t < n; t++) hipLaunchKernelGGL(k_hc_combine, dim3(32), dim3(256), 0, 0, R + (size_t)t * 8192, TS_(B_ao, 2048), TS_(B_inj1, 4), G_MUT);
    pp_lap(PP_MOCOMB);
    P2_HCSEL = 1; hc_mix_b(R, n, p + "hc_ffn_norm.weight", p + "hc_ffn_down_inject.weight", p + "hc_ffn_up.weight", true, B_mixed2, B_inj2);
    pp_lap(PP_HC2);
    if (n == 1 && G_RFUSE == 3 && rfuse3_try(p + "ffn_gate_inp.weight", B_mixed2)) {} else   // session 51b
    if (n == 1 && (G_RFUSE == 2 || G_RFUSE == 4 || G_RFUSE == 5 || G_RFUSE == 6 || G_RFUSE == 7 || G_RFUSE == 8 || G_RFUSE == 9) && rfuse2_try(p + "ffn_gate_inp.weight", B_mixed2)) {} else   // session 51
    if (n == 1 && G_RFUSE == 1 && rfuse_try(p + "ffn_gate_inp.weight", B_mixed2)) {} else { RFUSE_DID = false;   // session 50
    glin_b(p + "ffn_gate_inp.weight", B_mixed2, B_flg, n); }
    pp_lap(PP_ROUTEG);
    if (n == 1 && RFUSE_DID) {} else   // session 50: router already done by k_mv_f_l_route
    if (n == 1 && G_ROUTEF2 == 1) hipLaunchKernelGGL(k_route_p2, dim3(1), dim3(256), 0, 0, B_flg, B_fprobs, B_ftk, B_fwn, G_MUT); else   // session 48
    if (n == 1 && G_ROUTEP) hipLaunchKernelGGL(k_route_p, dim3(1), dim3(256), 0, 0, B_flg, B_fprobs, B_ftk, B_fwn, G_MUT); else
    if (G_RTB == 1 && n > 1 && !(getenv("NOROUTEB") && atoi(getenv("NOROUTEB")))) hipLaunchKernelGGL(k_route_bp, dim3(n), dim3(256), 0, 0, B_flg, B_fprobs, B_ftk, B_fwn, G_MUT); else   // session 91
    if (n > 1 && !(getenv("NOROUTEB") && atoi(getenv("NOROUTEB")))) hipLaunchKernelGGL(k_route_b, dim3(n), dim3(64), 0, 0, B_flg, B_fprobs, B_ftk, B_fwn, G_MUT);
    else hipLaunchKernelGGL(k_route, dim3(1), dim3(1), 0, 0, B_flg, fprobs, B_ftk, B_fwn, G_MUT);
    pp_lap(PP_ROUTE);
    if (n == 1 && G_EXPF && experts_fast1(p)) { /* GPU-resident single-token experts (expf.inc) */ }
    else if (experts_fast_sn(p, n)) { /* GPU-resident deduplicated small-n experts (sn3.inc) */ }
    else if (G_GROUP) experts_grouped(p, n);
    else for (int t = 0; t < n; t++) {   // routed experts per token (step (a) layout)
        float *m2 = TS_(B_mixed2, 2048); int *tk = TS_(B_ftk, 8);
        glin(p + "ffn_gate_exps.weight", m2, fg, 8, 0, tk); glin(p + "ffn_up_exps.weight", m2, fu, 8, 0, tk);
        hipLaunchKernelGGL(k_swiglu, dim3(16), dim3(256), 0, 0, fg, fu, fsw, 4096, G_MUT);
        glin(p + "ffn_down_exps.weight", fsw, fdn, 8, 512, tk);
        hipLaunchKernelGGL(k_moe_sum, dim3(8), dim3(256), 0, 0, fdn, TS_(B_fwn, 8), TS_(B_fmoe, 2048));
    }
    pp_lap(PP_EXP);
    if (n == 1 && (G_SHGU == 1 || G_SHGU == 2) && shgu_try(p, B_mixed2, B_fsg, B_fsu, B_fssw)) {} else if (shgu_sn_try(p, B_mixed2, B_fssw, n)) {} else {   // session 68
    BA_KEEPQ = (G_Q8QB == 2); glin_b(p + "ffn_gate_shexp.weight", B_mixed2, B_fsg, n); glin_b(p + "ffn_up_shexp.weight", B_mixed2, B_fsu, n); BA_KEEPQ = false; BA_PREQ = nullptr;
    if (G_SHB && n > 1) hipLaunchKernelGGL(k_swiglu_b, dim3(2, n), dim3(256), 0, 0, B_fsg, B_fsu, B_fssw, 512, G_MUT == 9 ? 0 : G_MUT);
    else
    for (int t = 0; t < n; t++) hipLaunchKernelGGL(k_swiglu, dim3(2), dim3(256), 0, 0, TS_(B_fsg, 512), TS_(B_fsu, 512), TS_(B_fssw, 512), 512, G_MUT == 9 ? 0 : G_MUT);
    }
    glin_b(p + "ffn_down_shexp.weight", B_fssw, B_fsh, n); pp_lap(PP_SHMM); glin_b(p + "ffn_gate_inp_shexp.weight", B_mixed2, B_fsgl, n); pp_lap(PP_SHGI);
    if (G_SHB && n > 1) {
        hipLaunchKernelGGL(k_ffn_out_b, dim3(8, n), dim3(256), 0, 0, B_fmoe, B_fsh, B_fsgl, SHB_ffo, G_MUT);
        hipLaunchKernelGGL(k_hc_combine_b, dim3(32, n), dim3(256), 0, 0, R, SHB_ffo, B_inj2, G_MUT == 12 ? 0 : G_MUT);
    } else
    for (int t = 0; t < n; t++) {
        hipLaunchKernelGGL(k_ffn_out, dim3(8), dim3(256), 0, 0, TS_(B_fmoe, 2048), TS_(B_fsh, 2048), TS_(B_fsgl, 1), ffo, G_MUT);
        hipLaunchKernelGGL(k_hc_combine, dim3(32), dim3(256), 0, 0, R + (size_t)t * 8192, ffo, TS_(B_inj2, 4), G_MUT == 12 ? 0 : G_MUT);
    }
    pp_lap(PP_SHEXP); pp_end(n);
}
// Session 169: KV-only blk.40 path for the MTP prompt catch-up (mtp_catchup_batched). Env B40KV=1 (default) / B40KV=0 (old full layer_span).
// After mtp_catchup_batched returns, MTP_CHUNK_R (the layer output) is never read; blk.40 is an attention layer (ST[40]: kc, vc, ikr, ipk only),
// PLE runs only for il == 1, so the only persistent state written is ST[40].kc, .vc, .ikr, .ipk. This path computes exactly those, with the same
// launches / kernels as layer_span + aprep_batched for the K, V and indexer-K parts (same float ops, same order -> bit-identical caches), and skips
// attn_q / attn_gate, Q norm + Q rope, indexer.q_proj + its norm/rope, attention, attn_output and the whole tail (FFN / MoE / shared expert).
// k_aprep1_kv = blocks 16..17 (k heads) of k_aprep1 (apf.inc), same body.
__global__ __launch_bounds__(256) void k_aprep1_kv(const float *kp, const float *knw, float *akn_,
                                                   const float *vp, uint16_t *kc, uint16_t *vc, const float *csk, const float *snk, float eps) {
    __shared__ float X[256]; __shared__ float sc;
    const int h = blockIdx.x, t = threadIdx.x;
    const float *xr = kp + (size_t)h * 256;
    const float *w = knw; const float *cs = csk, *sn = snk;
    X[t] = xr[t];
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
    { akn_[(size_t)h * 256 + t] = o; kc[(size_t)h * 256 + t] = f2h(o); vc[(size_t)h * 256 + t] = f2h(vp[(size_t)h * 256 + t]); }
}
// k_aprep_sn_kv = blocks 16..17 (k heads) of k_aprep_sn (aprep.inc), same body, blockIdx.y = token.
__global__ __launch_bounds__(256) void k_aprep_sn_kv(const float *kp, const float *knw, float *akn_,
                                                     const float *vp, uint16_t *kc, uint16_t *vc, const float *CS, const float *SN, int pos0, float eps) {
    __shared__ float X[256]; __shared__ float sc;
    const int h = blockIdx.x, tk = blockIdx.y, t = threadIdx.x;
    const float *xr = kp + (size_t)tk * 512 + (size_t)h * 256;
    const float *w = knw; const int pos = pos0 + tk;
    const float *cs = CS + (size_t)pos * 32, *sn = SN + (size_t)pos * 32;
    X[t] = xr[t];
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
    { akn_[(size_t)tk * 512 + (size_t)h * 256 + t] = o; kc[(size_t)(pos0 + tk) * 512 + (size_t)h * 256 + t] = f2h(o); vc[(size_t)(pos0 + tk) * 512 + (size_t)h * 256 + t] = f2h(vp[(size_t)tk * 512 + (size_t)h * 256 + t]); }
}
// = aprep_batched without the q / gate / indexer-q parts
static void aprep_batched_kv(LState &s, const std::string &p, int p0, int n) {
    if (p0 + n - 1 >= NCTX) { fprintf(stderr, "position %d over context %d\n", p0 + n - 1, NCTX); exit(7); }
    const bool full = (A_H0 == 0 && A_NH == 16);
    const int k0 = A_H0 / 8, nk = (A_H0 + A_NH - 1) / 8 - k0 + 1;
    const bool asn = full && aprepsn_on(n);
    if (asn) {
        hipLaunchKernelGGL(k_aprep_sn_kv, dim3(2, n), dim3(256), 0, 0, B_kproj, FW(p + "attn_k_norm.weight"), PB_akn,
                           B_vproj, s.kc, s.vc, D_CS, D_SN, p0, 1e-6f);
    } else if (full) {
        hipLaunchKernelGGL(k_rms2_bt, dim3(2 * n), dim3(64), 0, 0, B_kproj, 256, FW(p + "attn_k_norm.weight"), 0, PB_akn, 256, 256, 1e-6f, 2, 2, 512, 512);
        hipLaunchKernelGGL(k_rope_b, dim3(2 * n), dim3(32), 0, 0, PB_akn, 256, 2, 512, D_CS, D_SN, p0, 0);
        hipLaunchKernelGGL(k_f2h_rows_b, dim3(2, n), dim3(256), 0, 0, PB_akn, s.kc, p0, 512);
        hipLaunchKernelGGL(k_f2h_rows_b, dim3(2, n), dim3(256), 0, 0, B_vproj, s.vc, p0, 512);
    } else {
        hipLaunchKernelGGL(k_rms2_bt_r, dim3(nk * n), dim3(64), 0, 0, B_kproj, 256, FW(p + "attn_k_norm.weight"), 0, PB_akn, 256, 256, 1e-6f, nk, 2, 512, 512, k0);
        hipLaunchKernelGGL(k_rope_b_r, dim3(nk * n), dim3(32), 0, 0, PB_akn, 256, 2, 512, D_CS, D_SN, p0, 0, k0);
        hipLaunchKernelGGL(k_f2h_rows_b_r, dim3((nk * 256 + 255) / 256, n), dim3(256), 0, 0, PB_akn, s.kc, p0, k0, nk);
        hipLaunchKernelGGL(k_f2h_rows_b_r, dim3((nk * 256 + 255) / 256, n), dim3(256), 0, 0, B_vproj, s.vc, p0, k0, nk);
    }
    glin_bf16_aprep(p + "indexer.k_proj.weight", B_mixed1, PB_kraw, n);
    hipLaunchKernelGGL(k_f2h_rows_b, dim3(1, n), dim3(128), 0, 0, PB_kraw, s.ikr, p0, 128);
    const int pp0 = p0 / 4, pp1 = (p0 + n) / 4;
    if (pp1 > pp0) hipLaunchKernelGGL(k_pool_b, dim3(pp1 - pp0), dim3(128), 0, 0, s.ikr, pp0, FW(p + "indexer.k_norm.weight"), 1e-6f, D_CS, D_SN, s.ipk, pnew);
    CK(hipGetLastError());
}
static void layer_span_kv_only(int il, float *R, int p0, int n) {
    std::string p = LP(il); LState &s = ST[il]; G_CUR_N = n; q8qd_clear();
    P2_HCSEL = 0; hc_mix_b(R, n, p + "hc_attn_norm.weight", p + "hc_attn_down_inject.weight", p + "hc_attn_up.weight", true, B_mixed1, B_inj1);
    BA_KEEPQ = (G_Q8QB == 2); glin_b(p + "attn_k.weight", B_mixed1, B_kproj, n); glin_b(p + "attn_v.weight", B_mixed1, B_vproj, n); BA_KEEPQ = false; BA_PREQ = nullptr;
    if (G_APREPB && n > 1) aprep_batched_kv(s, p, p0, n); else
    for (int t = 0; t < n; t++) {
        const int pos = p0 + t; if (pos >= NCTX) { fprintf(stderr, "position %d over context %d\n", pos, NCTX); exit(7); }
        const int N = pos + 1, n_pool = N / 4, old_pool = pos / 4; const float *cs = D_CS + (size_t)pos * 32, *sn = D_SN + (size_t)pos * 32;
        if (G_APF == 1 && n == 1 && G_MUT == 0) hipLaunchKernelGGL(k_aprep1_kv, dim3(2), dim3(256), 0, 0, TS_(B_kproj, 512), FW(p + "attn_k_norm.weight"), akn,
            TS_(B_vproj, 512), s.kc + (size_t)pos * 512, s.vc + (size_t)pos * 512, cs, sn, 1e-6f); else {
        hipLaunchKernelGGL(k_rms2, dim3(2), dim3(64), 0, 0, TS_(B_kproj, 512), 256, FW(p + "attn_k_norm.weight"), 0, akn, 256, 256, 1e-6f, 1.0f, 0);
        hipLaunchKernelGGL(k_rope, dim3(2), dim3(32), 0, 0, akn, 256, cs, sn);
        hipLaunchKernelGGL(k_f2h, dim3(2), dim3(256), 0, 0, akn, s.kc + (size_t)pos * 512, 512); hipLaunchKernelGGL(k_f2h, dim3(2), dim3(256), 0, 0, TS_(B_vproj, 512), s.vc + (size_t)pos * 512, 512); }
        glin(p + "indexer.k_proj.weight", TS_(B_mixed1, 2048), kraw);
        hipLaunchKernelGGL(k_f2h, dim3(1), dim3(128), 0, 0, kraw, s.ikr + (size_t)pos * 128, 128);
        if (n_pool > old_pool) hipLaunchKernelGGL(k_pool, dim3(1), dim3(128), 0, 0, s.ikr, old_pool, FW(p + "indexer.k_norm.weight"), 1e-6f, D_CS + (size_t)(4 * old_pool) * 32, D_SN + (size_t)(4 * old_pool) * 32, s.ipk, pnew);
    }
}
static void layer_span(int il, float *R, int p0, int n, const int *toks, bool skip_ple = false) {
    std::string p = LP(il); LState &s = ST[il]; G_CUR_N = n; q8qd_clear();   // session 32 / 39
    pp_begin((is_recr(il) ? 0 : 1) + (n == 1 ? 2 : 0));   // n == 1 (decode) timed in its own PROF buckets
    if (il == 1 && !skip_ple) { if (G_PLEB && n > 1) ple_batched(R, p0, n, toks); else for (int t = 0; t < n; t++) ple_tok(R + (size_t)t * 8192, p0 + t, toks); }
    pp_lap(PP_PLE);
    P2_HCSEL = 0; hc_mix_b(R, n, p + "hc_attn_norm.weight", p + "hc_attn_down_inject.weight", p + "hc_attn_up.weight", true, B_mixed1, B_inj1);
    pp_lap(PP_HC1);
    if (is_recr(il)) {
        BA_KEEPQ = (G_Q8QB == 2); glin_b(p + "attn_qkv_gate.weight", B_mixed1, B_qkvz, n); glin_b(p + "ssm_beta_alpha.weight", B_mixed1, B_gba, n); BA_KEEPQ = false; BA_PREQ = nullptr;
        pp_lap(PP_MIXIN);
        if (G_GDNB && (n > 1 || G_GDNF1 == 1)) gdn_batched(s, p, n, il); else   // session 33: GDNF1=1 = decode too
        for (int t = 0; t < n; t++) {   // recurrence, token order
            float *qz = TS_(B_qkvz, 12288);
            hipLaunchKernelGGL(k_gdn_conv, dim3(32), dim3(256), 0, 0, qz, s.conv, FW(p + "ssm_conv1d.weight"), csil, G_MUT);
            hipLaunchKernelGGL(k_rms2, dim3(16), dim3(64), 0, 0, csil, 128, (const float *)nullptr, 0, gqn, 128, 128, 1e-6f / 128.0f, 1.0f / sqrtf(128.0f), 1);
            hipLaunchKernelGGL(k_rms2, dim3(16), dim3(64), 0, 0, csil + 2048, 128, (const float *)nullptr, 0, gkn, 128, 128, 1e-6f / 128.0f, 1.0f / sqrtf(128.0f), 1);
            hipLaunchKernelGGL(k_copy2d, dim3(1), dim3(256), 0, 0, csil + 4096, 4096, gvv, 4096, 4096);
            hipLaunchKernelGGL(k_gdn_bg, dim3(1), dim3(32), 0, 0, TS_(B_gba, 64), FW(p + "ssm_dt.bias"), FW(p + "ssm_a"), gbeta, ggate);
            hipLaunchKernelGGL(k_gdn_delta, dim3(32), dim3(128), 0, 0, gqn, gkn, gvv, gbeta, ggate, s.ssm, gattn, 1.0f / sqrtf(128.0f), G_MUT);
            hipLaunchKernelGGL(k_gdn_gnorm, dim3(32), dim3(128), 0, 0, gattn, FW(p + "ssm_norm.weight"), qz, TS_(B_gfo, 4096), 1e-6f, G_MUT);
        }
        pp_lap(PP_REC);
        glin_b(p + "ssm_out.weight", B_gfo, B_ao, n);
    } else {
        BA_KEEPQ = (G_Q8QB == 2); glin_b(p + "attn_q.weight", B_mixed1, B_qfull, n); glin_b(p + "attn_k.weight", B_mixed1, B_kproj, n); glin_b(p + "attn_v.weight", B_mixed1, B_vproj, n); BA_KEEPQ = false; BA_PREQ = nullptr;
        pp_lap(PP_MIXIN);
        if (G_APREPB && n > 1) aprep_batched(s, p, p0, n); else
        for (int t = 0; t < n; t++) {   // per token: norms, rope, cache writes, indexer key + pooling, indexer query (token order)
            const int pos = p0 + t; if (pos >= NCTX) { fprintf(stderr, "position %d over context %d\n", pos, NCTX); exit(7); }
            const int N = pos + 1, n_pool = N / 4, old_pool = pos / 4; const float *cs = D_CS + (size_t)pos * 32, *sn = D_SN + (size_t)pos * 32;
            float *qf = TS_(B_qfull, 8192), *aq = TS_(B_aqn, 4096), *iqt = TS_(B_iq, 512);
            const int qpos = G_MUT == 4 ? pos + 1 : pos;
            if (G_APF == 1 && n == 1 && G_MUT == 0) hipLaunchKernelGGL(k_aprep1, dim3(18), dim3(256), 0, 0, qf, FW(p + "attn_q_norm.weight"), aq, TS_(B_agate, 4096), TS_(B_kproj, 512), FW(p + "attn_k_norm.weight"), akn,
                TS_(B_vproj, 512), s.kc + (size_t)pos * 512, s.vc + (size_t)pos * 512, D_CS + (size_t)qpos * 32, D_SN + (size_t)qpos * 32, cs, sn, 1e-6f); else {   // session 61
            hipLaunchKernelGGL(k_rms2, dim3(16), dim3(64), 0, 0, qf, 512, FW(p + "attn_q_norm.weight"), 0, aq, 256, 256, 1e-6f, 1.0f, 0);
            hipLaunchKernelGGL(k_copy2d, dim3(16), dim3(256), 0, 0, qf + 256, 512, TS_(B_agate, 4096), 256, 256);
            hipLaunchKernelGGL(k_rms2, dim3(2), dim3(64), 0, 0, TS_(B_kproj, 512), 256, FW(p + "attn_k_norm.weight"), 0, akn, 256, 256, 1e-6f, 1.0f, 0);
            hipLaunchKernelGGL(k_rope, dim3(16), dim3(32), 0, 0, aq, 256, D_CS + (size_t)qpos * 32, D_SN + (size_t)qpos * 32); hipLaunchKernelGGL(k_rope, dim3(2), dim3(32), 0, 0, akn, 256, cs, sn);
            hipLaunchKernelGGL(k_f2h, dim3(2), dim3(256), 0, 0, akn, s.kc + (size_t)pos * 512, 512); hipLaunchKernelGGL(k_f2h, dim3(2), dim3(256), 0, 0, TS_(B_vproj, 512), s.vc + (size_t)pos * 512, 512); }
            glin(p + "indexer.k_proj.weight", TS_(B_mixed1, 2048), kraw);
            hipLaunchKernelGGL(k_f2h, dim3(1), dim3(128), 0, 0, kraw, s.ikr + (size_t)pos * 128, 128);
            if (n_pool > old_pool) hipLaunchKernelGGL(k_pool, dim3(1), dim3(128), 0, 0, s.ikr, old_pool, FW(p + "indexer.k_norm.weight"), 1e-6f, D_CS + (size_t)(4 * old_pool) * 32, D_SN + (size_t)(4 * old_pool) * 32, s.ipk, pnew);
            glin(p + "indexer.q_proj.weight", TS_(B_mixed1, 2048), iqt);
            hipLaunchKernelGGL(k_rms2, dim3(4), dim3(64), 0, 0, iqt, 128, FW(p + "indexer.q_norm.weight"), 0, iqt, 128, 128, 1e-6f, 1.0f, 0);
            hipLaunchKernelGGL(k_rope, dim3(4), dim3(32), 0, 0, iqt, 128, cs, sn);
        }
        pp_lap(PP_APREP);
        if (G_ATTB) attn_batched(s, p0, n); else
        for (int t = 0; t < n; t++) {   // per token: QSA selection + attention over cells 0..pos (later cells of this chunk are already in the cache but masked)
            const int pos = p0 + t; const int N = pos + 1, n_kv = ((N + 255) / 256) * 256, n_pool = N / 4;
            const int npp = std::max(64, ((n_pool + 1 + 63) / 64) * 64); int n_top = std::min(npp, 512); if (G_MUT == 6) n_top -= 1;
            hipLaunchKernelGGL(k_idx_score, dim3((npp + 63) / 64), dim3(64), 0, 0, TS_(B_iq, 512), s.ipk, n_pool, npp, 1.0f / sqrtf(128.0f), score, G_MUT);
            hipLaunchKernelGGL(k_topk, dim3(1), dim3(1), 0, 0, score, npp, n_top, N, N - 1, aidx, atopk, akeep);
            const bool split = n_kv >= 512; const int nch = split ? 6 : 1, csz = split ? (n_kv + 5) / 6 : n_kv;
            hipLaunchKernelGGL(k_att_scores, dim3((16 * N + 63) / 64), dim3(64), 0, 0, TS_(B_aqn, 4096), s.kc, N, 1.0f / sqrtf(256.0f), sv);
            hipLaunchKernelGGL(k_att_chunk, dim3(16, nch), dim3(256), 0, 0, sv, s.vc, akeep, N, n_kv, N - 1, csz, nch, Mo, So, Acc, G_MUT);
            hipLaunchKernelGGL(k_att_reduce, dim3(16), dim3(256), 0, 0, Mo, So, Acc, nch, split ? 1 : 0, actx);
            hipLaunchKernelGGL(k_gate_mul, dim3(16), dim3(256), 0, 0, actx, TS_(B_agate, 4096), TS_(B_agated, 4096), 4096);
        }
        pp_lap(PP_ATTN);
        glin_b(p + "attn_output.weight", B_agated, B_ao, n);
    }
    layer_span_tail(p, R, n);
}
static void layer_span_attn_pre(int il, float *R, int n) {
    std::string p = LP(il); G_CUR_N = n; q8qd_clear();
    P2_HCSEL = 0; hc_mix_b(R, n, p + "hc_attn_norm.weight", p + "hc_attn_down_inject.weight", p + "hc_attn_up.weight", true, B_mixed1, B_inj1);
    BA_KEEPQ = (G_Q8QB == 2); glin_b(p + "attn_q.weight", B_mixed1, B_qfull, n); glin_b(p + "attn_k.weight", B_mixed1, B_kproj, n); glin_b(p + "attn_v.weight", B_mixed1, B_vproj, n); BA_KEEPQ = false; BA_PREQ = nullptr;
}
static void layer_span_attn_mid(int il, int p0, int n) {
    std::string p = LP(il); LState &s = ST[il]; G_CUR_N = n; q8qd_clear(); BA_KEEPQ = false; BA_PREQ = nullptr;
    if (G_APREPB && n > 1) aprep_batched(s, p, p0, n); else
    for (int t = 0; t < n; t++) {
        const int pos = p0 + t; if (pos >= NCTX) { fprintf(stderr, "position %d over context %d\n", pos, NCTX); exit(7); }
        const int N = pos + 1, n_pool = N / 4, old_pool = pos / 4; const float *cs = D_CS + (size_t)pos * 32, *sn = D_SN + (size_t)pos * 32;
        float *qf = TS_(B_qfull, 8192), *aq = TS_(B_aqn, 4096), *iqt = TS_(B_iq, 512);
        const int qpos = G_MUT == 4 ? pos + 1 : pos;
        if (G_APF == 1 && n == 1 && G_MUT == 0) hipLaunchKernelGGL(k_aprep1, dim3(18), dim3(256), 0, 0, qf, FW(p + "attn_q_norm.weight"), aq, TS_(B_agate, 4096), TS_(B_kproj, 512), FW(p + "attn_k_norm.weight"), akn,
            TS_(B_vproj, 512), s.kc + (size_t)pos * 512, s.vc + (size_t)pos * 512, D_CS + (size_t)qpos * 32, D_SN + (size_t)qpos * 32, cs, sn, 1e-6f); else {
        hipLaunchKernelGGL(k_rms2, dim3(16), dim3(64), 0, 0, qf, 512, FW(p + "attn_q_norm.weight"), 0, aq, 256, 256, 1e-6f, 1.0f, 0);
        hipLaunchKernelGGL(k_copy2d, dim3(16), dim3(256), 0, 0, qf + 256, 512, TS_(B_agate, 4096), 256, 256);
        hipLaunchKernelGGL(k_rms2, dim3(2), dim3(64), 0, 0, TS_(B_kproj, 512), 256, FW(p + "attn_k_norm.weight"), 0, akn, 256, 256, 1e-6f, 1.0f, 0);
        hipLaunchKernelGGL(k_rope, dim3(16), dim3(32), 0, 0, aq, 256, D_CS + (size_t)qpos * 32, D_SN + (size_t)qpos * 32); hipLaunchKernelGGL(k_rope, dim3(2), dim3(32), 0, 0, akn, 256, cs, sn);
        hipLaunchKernelGGL(k_f2h, dim3(2), dim3(256), 0, 0, akn, s.kc + (size_t)pos * 512, 512); hipLaunchKernelGGL(k_f2h, dim3(2), dim3(256), 0, 0, TS_(B_vproj, 512), s.vc + (size_t)pos * 512, 512); }
        glin(p + "indexer.k_proj.weight", TS_(B_mixed1, 2048), kraw);
        hipLaunchKernelGGL(k_f2h, dim3(1), dim3(128), 0, 0, kraw, s.ikr + (size_t)pos * 128, 128);
        if (n_pool > old_pool) hipLaunchKernelGGL(k_pool, dim3(1), dim3(128), 0, 0, s.ikr, old_pool, FW(p + "indexer.k_norm.weight"), 1e-6f, D_CS + (size_t)(4 * old_pool) * 32, D_SN + (size_t)(4 * old_pool) * 32, s.ipk, pnew);
        glin(p + "indexer.q_proj.weight", TS_(B_mixed1, 2048), iqt);
        hipLaunchKernelGGL(k_rms2, dim3(4), dim3(64), 0, 0, iqt, 128, FW(p + "indexer.q_norm.weight"), 0, iqt, 128, 128, 1e-6f, 1.0f, 0);
        hipLaunchKernelGGL(k_rope, dim3(4), dim3(32), 0, 0, iqt, 128, cs, sn);
    }
    attn_batched(s, p0, n);
}
static void layer_span_attn_post(int il, float *R, int n) {
    std::string p = LP(il); G_CUR_N = n; q8qd_clear(); BA_KEEPQ = false; BA_PREQ = nullptr;
    glin_b(p + "attn_output.weight", B_agated, B_ao, n);
    layer_span_tail(p, R, n);
}

#undef TS_

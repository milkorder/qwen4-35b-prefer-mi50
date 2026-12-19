// hcf.inc - 2026-12-16 session 16: single-token hyper-connection mix, env HCF=1, used only when n == 1 (decode).
// Old one-token mix = 7 launches: k_rms2 (4 blocks; thread 0 sums 2048 squares in double straight from global memory), k_quant_q8_0,
// k_mv_q8_0(f) down (8192 -> 260), k_hc_post, k_quant_q8_0, k_mv_q8_0(f) up (256 -> 8192), k_hc_mix.
// New = 5 launches: k_hcf_rmsq (stream row staged in LDS, the same serial double sum in the same order, then normalise and q8_0-quantise in the
// same kernel), down matvec on the pre-quantised activation, k_hcf_postq (post + silu + q8_0 quantise), up matvec, k_hc_mix.
// Bit-exact: every float/double op is the same expression in the same order as k_rms2 / k_quant_q8_0 / k_hc_post (max over |x| is order-free).
static int G_HCF = 0;
__global__ __launch_bounds__(256) void k_hcf_rmsq(const float *x, const float *w, float *y, uint16_t *qd, int8_t *qq, float eps) {
    const int b = blockIdx.x, tid = threadIdx.x; const float *xr = x + (size_t)b * 2048, *wr = w + (size_t)b * 2048; float *yr = y + (size_t)b * 2048;
    __shared__ float X[2048]; __shared__ float sc;
    for (int i = tid; i < 2048; i += 256) X[i] = xr[i];
    __syncthreads();
    if (tid == 0) { double s = 0; for (int i = 0; i < 2048; i++) s += (double)(X[i] * X[i]); float mean = (float)(s / (double)2048); sc = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads(); const float scale = sc;
    for (int i = tid; i < 2048; i += 256) { float v = (X[i] * scale) * wr[i]; yr[i] = v; X[i] = v; }
    __syncthreads();
    if (tid < 64) { const int bb = b * 64 + tid; const float *xb = X + tid * 32; float mx = 0; for (int i = 0; i < 32; i++) mx = fmaxf(mx, fabsf(xb[i]));
        qd[bb] = f2h(__fdiv_rn(mx, 127.f)); float id = mx != 0.0f ? __fdiv_rn(127.f, mx) : 0.0f;
        for (int i = 0; i < 32; i++) qq[(size_t)bb * 32 + i] = (int8_t)rintf(xb[i] * id); }
}
__global__ __launch_bounds__(256) void k_hcf_postq(float *li, int nd, int nlo, int has_inj, float *lo, float *inj, uint16_t *qd, int8_t *qq, int mut) {
    __shared__ float LO[512]; const int tid = threadIdx.x;
    for (int i = tid; i < nd; i += 256) { float v = mut == 11 ? li[i] : li[i] * 0.25f; li[i] = v; if (i < nlo) { float s = silu_s(v); lo[i] = s; LO[i] = s; } else if (has_inj) inj[i - nlo] = v; }
    __syncthreads();
    if (tid < nlo / 32) { const float *xb = LO + tid * 32; float mx = 0; for (int i = 0; i < 32; i++) mx = fmaxf(mx, fabsf(xb[i]));
        qd[tid] = f2h(__fdiv_rn(mx, 127.f)); float id = mx != 0.0f ? __fdiv_rn(127.f, mx) : 0.0f;
        for (int i = 0; i < 32; i++) qq[(size_t)tid * 32 + i] = (int8_t)rintf(xb[i] * id); }
}
static void hcf_mv(DW &w, float *out) {   // Q8_0 matvec on the already-quantised ACT_D0 / ACT_Q (same kernels glin would pick)
    const size_t es = (size_t)w.N * w.rb;
    if (G_HCU == 1 && w.K == 256 && w.rb == 272 && (w.N & 31) == 0 && !w.rp && !((uintptr_t)w.d & 15)) hipLaunchKernelGGL(k_mv_q8_0u, dim3(w.N / 32), dim3(256), 0, 0, w.d, w.N, ACT_D0, ACT_Q, out); else   // session 60 (hc up)
    if ((G_HCUW == 1 || G_HCUW == 2) && w.K <= 512 && w.N >= 4096 && !w.rp) hipLaunchKernelGGL(k_mv_q8_0r8, dim3((w.N + 31) / 32), dim3(256), 0, 0, w.d, w.rb, w.N, w.K, ACT_D0, ACT_Q, out); else   // session 46 (hc up)
    if (G_MWU == 1 && G_HCDW >= 1 && w.K <= 8192 && (w.K & 255) == 0 && w.N <= 512 && !w.rp) hipLaunchKernelGGL(k_mv_q8_0_mwu, dim3(w.N), dim3(256), 0, 0, w.d, w.rb, w.K, ACT_D0, ACT_Q, out); else   // session 102
    if (G_HCDW >= 1 && w.K <= 8192 && w.N <= 512 && !w.rp) hipLaunchKernelGGL(k_mv_q8_0_mw, dim3(w.N), dim3(256), 0, 0, w.d, w.rb, w.K, ACT_D0, ACT_Q, out); else   // session 42 (hc down)
    if (w.rp) hipLaunchKernelGGL(k_mv_q8_0_rp, dim3((w.N + 3) / 4, 1), dim3(256), 0, 0, w.d, (size_t)0, (size_t)0, w.N, w.K, ACT_D0, ACT_Q, 0, (const int *)nullptr, out); else   // session 41
    if (G_MVQ8F == 2 && (w.K & 255) == 0) hipLaunchKernelGGL(k_mv_q8_0g, dim3((w.N + 3) / 4), dim3(256), 0, 0, w.d, w.rb, w.N, w.K, ACT_D0, ACT_Q, out); else   // session 40
    if (G_MVF & 2) hipLaunchKernelGGL(k_mv_q8_0f, dim3((w.N + 3) / 4, 1), dim3(256), 0, 0, w.d, w.rb, es, w.N, w.K, ACT_D0, ACT_Q, 0, (const int *)nullptr, out);
    else hipLaunchKernelGGL(k_mv_q8_0, dim3(w.N, 1), dim3(64), 0, 0, w.d, w.rb, es, w.N, w.K, ACT_D0, ACT_Q, 0, (const int *)nullptr, out);
}
#include "rmsu.inc"   // session 103
#include "rmsp.inc"   // session 114
// session 39: hc_fast1 writes ACT_Q; its body clears the Q8QD cache
static bool hc_fast1_(float *R, const std::string &norm, const std::string &down, const std::string &upn, bool has_inj, float *Bm, float *Bi) {
    DW &wd = getW(down), &wu = getW(upn); const int nd = wd.N, nlo = has_inj ? nd - 4 : nd;
    if (wd.t->type != 8 || wu.t->type != 8 || wd.K != 8192 || wu.K != nlo || wu.N != 8192 || nd > 512 || nlo % 32) return false;
    if (G_RMSP == 1 && G_RMSU == 1) hipLaunchKernelGGL(k_hcf_rmsq_p, dim3(4), dim3(256), 0, 0, R, FW(norm), B_xn, ACT_D0, ACT_Q, 1e-6f); else   // session 114
    if (G_RMSU == 1) hipLaunchKernelGGL(k_hcf_rmsq_u, dim3(4), dim3(256), 0, 0, R, FW(norm), B_xn, ACT_D0, ACT_Q, 1e-6f); else   // session 103
    if (G_HCRX == 1) hipLaunchKernelGGL(k_hcf_rmsq_x, dim3(4), dim3(256), 0, 0, R, FW(norm), B_xn, ACT_D0, ACT_Q, 1e-6f, G_HCRX_S0); else   // session 64
    if (G_HCRF1 == 1) hipLaunchKernelGGL(k_hcf_rmsq_f, dim3(4), dim3(256), 0, 0, R, FW(norm), B_xn, ACT_D0, ACT_Q, 1e-6f); else   // session 43
    hipLaunchKernelGGL(k_hcf_rmsq, dim3(4), dim3(256), 0, 0, R, FW(norm), B_xn, ACT_D0, ACT_Q, 1e-6f);
    pp_lap(G_PROF == 2 ? (P2_HCSEL ? P2_HCRMS2 : P2_HCRMS1) : PP_HCRMS);   // session 65
    hcf_mv(wd, B_li);
    pp_lap(PP_HCDOWN);
    hipLaunchKernelGGL(k_hcf_postq, dim3(1), dim3(256), 0, 0, B_li, nd, nlo, has_inj ? 1 : 0, B_lo, has_inj ? Bi : (float *)nullptr, ACT_D0, ACT_Q, G_MUT);
    pp_lap(PP_HCPOST);
    hcf_mv(wu, B_hg);
    pp_lap(PP_HCUP);
    if (G_HCMQ == 1 && Bm == B_mixed1) { hipLaunchKernelGGL(k_hc_mix_q, dim3(8), dim3(256), 0, 0, B_xn, B_hg, Bm, ACT_D0, ACT_Q); Q8QD_X = Bm; Q8QD_NX = 2048; } else   // session 54
    hipLaunchKernelGGL(k_hc_mix, dim3(8), dim3(256), 0, 0, B_xn, B_hg, Bm);
    CK(hipGetLastError());
    return true;
}

static bool hc_fast1(float *R, const std::string &norm, const std::string &down, const std::string &upn, bool has_inj, float *Bm, float *Bi) { q8qd_clear(); return hc_fast1_(R, norm, down, upn, has_inj, Bm, Bi); }

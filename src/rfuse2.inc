// rfuse2.inc - speed session 51 (2026-12-17): fused decode router logits + router with small LDS, env RFUSE=2 (RFUSE=1 = session 50 kernel).
// k_mv_f_l_route (rfuse.inc) LDS: x staged as float4 XS4[512] = 8 KB, each wave's whole weight row WS4[4][512] = 32 KB, router arrays ~2.3 KB
// -> 43.4 KB = 1 block per CU. The grid is 64 blocks on 60 CUs, so 4 CUs run a second block after the first finishes (a 2-round tail).
// k_mv_f_l_route2: x stays fully staged (8 KB); each wave stages its row in 4 chunks of 512 floats (WC4[4][128] = 8 KB), and lanes 0..7 run
// the SAME chain a = fmaf(W[i + l], x[i + l], a), i = 0, 8, ..., K - 8, continuing the same accumulator across chunks (same operands, same
// order), then the same hsum8. Router tail, counter, fences and glc loads unchanged (rf2_body). LDS ~18.4 KB -> up to 3 blocks per CU.
__global__ __launch_bounds__(256) void k_mv_f_l_route2(const float *W, int N, int K, const float *x, float *out, int *cnt, float *PRg, int *topk, float *wn, int mut) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, tid = threadIdx.x; int n = blockIdx.x * 4 + wv; const bool ok = n < N; if (!ok) n = N - 1;
    __shared__ float4 XS4[512]; __shared__ float4 WC4[4][128]; __shared__ float S[4][8]; __shared__ int LAST;
    const float4 *x4 = (const float4 *)x, *w4 = (const float4 *)(W + (size_t)n * K); const int K4 = K >> 2;   // K == 2048 (host-checked)
    for (int i = tid; i < K4; i += 256) XS4[i] = x4[i];
    const float *XS = (const float *)XS4, *WC = (const float *)WC4[wv];
    float a = 0;
    for (int c0 = 0; c0 < K; c0 += 512) {
        const float4 *src = w4 + (c0 >> 2);
        WC4[wv][lane] = src[lane]; WC4[wv][lane + 64] = src[lane + 64];
        __syncthreads();
        if (lane < 8) for (int i = 0; i < 512; i += 8) a = fmaf(WC[i + lane], XS[c0 + i + lane], a);
        __syncthreads();
    }
    if (lane < 8) S[wv][lane] = a;
    __syncthreads();
    if (lane == 0 && ok) out[n] = hsum8(S[wv]);
    // ---- router tail (same as k_mv_f_l_route)
    __threadfence();
    __syncthreads();
    if (tid == 0) { const int old = atomicAdd(cnt, 1); LAST = (old == (int)gridDim.x - 1); }
    __syncthreads();
    if (!LAST) return;
    if (tid == 0) atomicExch(cnt, 0);
    __threadfence();
    const float lg = __hip_atomic_load(out + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __shared__ float L[256], P[256], WM[4], INV; __shared__ float WV[8][4]; __shared__ int WI[8][4];
    rf2_body(lg, PRg, topk, wn, mut, L, P, WM, &INV, WV, WI);
}
#include "rfuse4.inc"   // session 67
#include "rfuse5.inc"   // session 99
#include "rfprobe.inc"   // session 107 (timing-only probe)
#include "rfuse6.inc"   // session 109 (RFUSE=6)
#include "rfuse7.inc"   // session 110 (RFUSE=7)
#include "rfuse8.inc"   // session 111 (RFUSE=8)
#include "rfuse9.inc"   // session 112 (RFUSE=9)
static bool rfuse2_try(const std::string &name, const float *x) {
    RFUSE_DID = false;
    if ((G_RFUSE != 2 && G_RFUSE != 4 && G_RFUSE != 5 && G_RFUSE != 6 && G_RFUSE != 7 && G_RFUSE != 8 && G_RFUSE != 9) || G_RTF1 != 1 || G_ROUTEF2 != 1) return false;   // session 67: 4 = k_mv_f_l_route4
    DW &w = getW(name);
    if (w.t->type != 0 || w.N != 256 || w.K != 2048 || (((uintptr_t)w.d | (uintptr_t)x) & 15)) return false;
    if (!RFUSE_CNT) RFUSE_CNT = dal<int>(1);
    if (G_RFUSE == 9) hipLaunchKernelGGL(k_mv_f_l_route9, dim3(64), dim3(256), 0, 0, (const float *)w.d, 256, 2048, x, B_flg, RFUSE_CNT, B_fprobs, B_ftk, B_fwn, G_MUT); else   // session 112
    if (G_RFUSE == 8) hipLaunchKernelGGL(k_mv_f_l_route8, dim3(64), dim3(256), 0, 0, (const float *)w.d, 256, 2048, x, B_flg, RFUSE_CNT, B_fprobs, B_ftk, B_fwn, G_MUT); else   // session 111
    if (G_RFUSE == 7) hipLaunchKernelGGL(k_mv_f_l_route7, dim3(64), dim3(256), 0, 0, (const float *)w.d, 256, 2048, x, B_flg, RFUSE_CNT, B_fprobs, B_ftk, B_fwn, G_MUT); else   // session 110
    if (G_RFUSE == 6) hipLaunchKernelGGL(k_mv_f_l_route6, dim3(64), dim3(256), 0, 0, (const float *)w.d, 256, 2048, x, B_flg, RFUSE_CNT, B_fprobs, B_ftk, B_fwn, G_MUT); else   // session 109
    if (G_RFPROBE == 2 && G_RFUSE == 2) { if (!RFP_R) { RFP_R = dal<unsigned long long>(32); CK(hipMemset(RFP_R, 0, 32 * sizeof(unsigned long long))); }   // session 108
        hipLaunchKernelGGL(k_mv_f_l_route2p2, dim3(64), dim3(256), 0, 0, (const float *)w.d, 256, 2048, x, B_flg, RFUSE_CNT, B_fprobs, B_ftk, B_fwn, G_MUT, RFP_R); } else
    if (G_RFPROBE == 1 && G_RFUSE == 2) { if (!RFP_R) { RFP_R = dal<unsigned long long>(16); CK(hipMemset(RFP_R, 0, 16 * sizeof(unsigned long long))); }   // session 107
        hipLaunchKernelGGL(k_mv_f_l_route2p, dim3(64), dim3(256), 0, 0, (const float *)w.d, 256, 2048, x, B_flg, RFUSE_CNT, B_fprobs, B_ftk, B_fwn, G_MUT, RFP_R); } else
    if (G_RFUSE == 5) hipLaunchKernelGGL(k_mv_f_l_route5, dim3(64), dim3(256), 0, 0, (const float *)w.d, 256, 2048, x, B_flg, RFUSE_CNT, B_fprobs, B_ftk, B_fwn, G_MUT); else   // session 99
    if (G_RFUSE == 4) hipLaunchKernelGGL(k_mv_f_l_route4, dim3(64), dim3(256), 0, 0, (const float *)w.d, 256, 2048, x, B_flg, RFUSE_CNT, B_fprobs, B_ftk, B_fwn, G_MUT); else   // session 67
    hipLaunchKernelGGL(k_mv_f_l_route2, dim3(64), dim3(256), 0, 0, (const float *)w.d, 256, 2048, x, B_flg, RFUSE_CNT, B_fprobs, B_ftk, B_fwn, G_MUT);
    CK(hipGetLastError()); RFUSE_DID = true; return true;
}

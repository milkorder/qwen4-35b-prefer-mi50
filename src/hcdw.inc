// hcdw.inc - speed session 42 (2026-12-16): decode hc down (hc_*_down_inject, Q8_0 8192 -> 260) one row per block, env HCDW
// (1 = hc down in hc_fast1; 2 = also decode glin Q8_0 matvecs with K <= 8192 and N <= 512, informational).
// k_mv_q8_0f: 4 rows per block -> 65 blocks for N = 260; each wave walks K = 8192 in 4 chunks of 64 blocks (load, barrier, 64-step chain, barrier).
// k_mv_q8_0_mw: one row per 256-thread block (N = 260 -> 260 blocks); thread t owns Q8_0 block t (K / 32 <= 256): it loads the block's 34 bytes
// and the activation block, computes the 8 dword sdot4 values S[t][l] and D[t] = h2f(weight d) * h2f(act d) (same expressions) into LDS,
// one barrier, then lanes 0..7 of wave 0 run the same 8 chains acc_l = fmaf(D[b], (float)S[b][l], acc_l) for b = 0..nb-1 in order and the
// same hsum8 -> bit-identical to k_mv_q8_0f. LDS rows padded to 9 ints (conflict-free stores).
static int G_HCDW = 0;
static void pp_q8mv(const std::string &nm);   // per-name decode Q8_0 matvec laps, defined after pp_lap (q35e.hip)
__global__ __launch_bounds__(256) void k_mv_q8_0_mw(const uint8_t *W, size_t rb, int K, const uint16_t *yd, const int8_t *yq, float *out) {
    const int n = blockIdx.x, t = threadIdx.x, nb = K >> 5;
    __shared__ int S[256 * 9]; __shared__ float D[256]; __shared__ float A[8];
    const uint8_t *row = W + (size_t)n * rb;
    if (t < nb) { const uint8_t *p = row + (size_t)t * 34; const int *x = (const int *)(yq + (size_t)t * 32);
#pragma unroll
        for (int l = 0; l < 8; l++) S[t * 9 + l] = __builtin_amdgcn_sdot4((int)ld4a2(p + 2 + 4 * l), x[l], 0, false);
        D[t] = h2f(rd16(p)) * h2f(yd[t]); }
    __syncthreads();
    if (t < 8) { float acc = 0; for (int b = 0; b < nb; b++) acc = fmaf(D[b], (float)S[b * 9 + t], acc); A[t] = acc; }
    __syncthreads();
    if (t == 0) out[n] = hsum8(A);
}

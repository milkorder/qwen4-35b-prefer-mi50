// q8pf3.inc - speed session 84 (2026-12-17): env Q8PF=3 (n > 1, glin_b, K % 128 == 0). Same as k_mm_q8_0_pf (q8pf.inc) except where the
// activation ints come from. In k_mm_q8_0_pf every wave works on 4 tokens (tg = wave index) and reads them from LDS as broadcast reads; at
// the 84-VGPR cap the compiler had no registers to hold them ahead, so the bb loop did ~10 serial "ds_read -> s_waitcnt lgkmcnt(0)" steps per
// 32 v_dot4. Here the activation ints are wave-uniform scalar loads (s_load) straight from yq into SGPRs, used directly as the v_dot4 operand:
// no X int staging, no X LDS reads, fewer VGPRs. Same int values (yq block of the same token/block), same sdot4(W, X), same d = dw * xd
// (Xd still staged in LDS exactly as before), same fmaf into the same 8 lane accumulators in the same order, same hsum8 -> bit-identical.
// Tokens past T read token T-1 (clamped, valid address); their results are never written (out only for tt < T), as before.
// K % 128 == 0 (all blocks of every chunk valid) is required by the host hook; other K fall back to k_mm_q8_0_pf.
__global__ __launch_bounds__(256, 3) void k_mm_q8_0_pf3(const uint8_t *__restrict__ W, size_t rb, int N, int K, const uint16_t *__restrict__ yd, const int8_t *__restrict__ yq, int T, float *__restrict__ out) {
    const int n0 = blockIdx.x * 64, t0 = blockIdx.y * 16, tid = threadIdx.x, r = tid & 63, tg = __builtin_amdgcn_readfirstlane(tid >> 6), nb = K / 32;
    __shared__ int Wq[64][33]; __shared__ float Wd[64][4]; __shared__ float Xd[16][4];
    float acc[4][8]; for (int j = 0; j < 4; j++) for (int l = 0; l < 8; l++) acc[j][l] = 0.0f;
    const int lr = tid >> 2, bq = tid & 3, n = n0 + lr, t = t0 + lr;
    uint32_t pwd = 0, pxd = 0; bool wv = false, dv = false; int pwq[8];
    const int8_t *xrow[4];   // wave-uniform: token rows of this wave (clamped to T - 1)
#pragma unroll
    for (int j = 0; j < 4; j++) xrow[j] = yq + (size_t)min(t0 + tg * 4 + j, T - 1) * nb * 32;
#pragma unroll
    for (int l = 0; l < 8; l++) pwq[l] = 0;
#define Q8PF3_LOAD(B0) { const int b = (B0) + bq; \
        wv = n < N && b < nb; dv = t < T && b < nb; \
        { const uint8_t *p = W + (size_t)min(n, N - 1) * rb + (size_t)min(b, nb - 1) * 34; pwd = rd16(p); const uint16_t *q16 = (const uint16_t *)(p + 2); \
          _Pragma("unroll") for (int l = 0; l < 8; l++) pwq[l] = (int)((uint32_t)q16[2 * l] | ((uint32_t)q16[2 * l + 1] << 16)); } \
        pxd = yd[(size_t)min(t, T - 1) * nb + min(b, nb - 1)]; }
#define Q8PF3_STORE() { Wd[lr][bq] = wv ? h2f((uint16_t)pwd) : 0.0f; _Pragma("unroll") for (int l = 0; l < 8; l++) Wq[lr][bq * 8 + l] = wv ? pwq[l] : 0; \
        if (tid < 64) Xd[lr][bq] = dv ? h2f((uint16_t)pxd) : 0.0f; }
    Q8PF3_LOAD(0); Q8PF3_STORE(); __syncthreads();
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const bool more = b0 + 4 < nb;
        if (more) Q8PF3_LOAD(b0 + 4);
#pragma unroll 1
        for (int bb = 0; bb < 4; bb++) { const float dw = Wd[r][bb];
            for (int j = 0; j < 4; j++) { const int lt = tg * 4 + j; const float d = dw * Xd[lt][bb];
                const int *xq = (const int *)(xrow[j] + (size_t)(b0 + bb) * 32);
                for (int l = 0; l < 8; l++) { const int s = __builtin_amdgcn_sdot4(Wq[r][bb * 8 + l], xq[l], 0, false); acc[j][l] = fmaf(d, (float)s, acc[j][l]); } } }
        __syncthreads();
        if (more) { Q8PF3_STORE(); __syncthreads(); }
    }
#undef Q8PF3_LOAD
#undef Q8PF3_STORE
    if (n0 + r < N) for (int j = 0; j < 4; j++) { const int tt = t0 + tg * 4 + j; if (tt < T) out[(size_t)tt * N + n0 + r] = hsum8(acc[j]); }
}

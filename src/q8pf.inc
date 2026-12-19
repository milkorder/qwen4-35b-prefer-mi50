// q8pf.inc - speed session 76 (2026-12-17): dense Q8_0 batched prefill GEMM with next-chunk prefetch, env Q8PF=1 (n > 1, glin_b).
// k_mm_q8_0 (span.inc): per 4-block (128-wide) K chunk every thread loads its weight block (and threads 0-63 an activation block),
// waits for the global loads, writes LDS, barrier, math, barrier -> one exposed global-memory round trip per chunk (16 per 2048-wide row).
// k_mm_q8_0_pf: the NEXT chunk's weight block / activation block are loaded into registers before the current chunk's math and written
// to LDS after the second barrier (same 2 barriers per chunk). LDS contents, the math (same sdot4, same d = dw * xd, same fmaf into the
// same 8 lane accumulators in the same order) and the final hsum8 are unchanged -> bit-identical. Out-of-range blocks still stage
// 0.0f / 0 (h2f(0) == +0.0f). Activation ints are staged 2 per thread by all 256 threads (was 8 by threads 0-63; same LDS values) to save registers. Loads are unconditional from clamped (always valid) addresses and the out-of-range ones are replaced by 0 at the LDS write, so no divergent branch forces a wait on the in-flight prefetch. __launch_bounds__(256, 3) to keep k_mm_q8_0's 3 waves per SIMD.
static int G_Q8PF = 0;
__global__ __launch_bounds__(256, 3) void k_mm_q8_0_pf(const uint8_t *W, size_t rb, int N, int K, const uint16_t *yd, const int8_t *yq, int T, float *out) {
    const int n0 = blockIdx.x * 64, t0 = blockIdx.y * 16, tid = threadIdx.x, r = tid & 63, tg = tid >> 6, nb = K / 32;
    __shared__ int Wq[64][33]; __shared__ float Wd[64][4]; __shared__ int Xq[16][33]; __shared__ float Xd[16][4];
    float acc[4][8]; for (int j = 0; j < 4; j++) for (int l = 0; l < 8; l++) acc[j][l] = 0.0f;
    const int lr = tid >> 2, bq = tid & 3, n = n0 + lr, t = t0 + lr;   // weight staging: row lr, block bq; activation staging (tid < 64): token lr, block bq
    uint32_t pwd = 0, pxd = 0; bool wv = false, xv = false, dv = false; int pwq[8], pxq[2];
    const int xt = t0 + (tid >> 4), xb = (tid >> 2) & 3, xl = (tid & 3) * 2;   // activation ints: all 256 threads stage 2 ints each (token tid>>4, block xb, ints xl, xl+1)
#pragma unroll
    for (int l = 0; l < 8; l++) pwq[l] = 0;
    pxq[0] = pxq[1] = 0;
#define Q8PF_LOAD(B0) { const int b = (B0) + bq, bx = (B0) + xb; \
        wv = n < N && b < nb; xv = xt < T && bx < nb; dv = t < T && b < nb; \
        { const uint8_t *p = W + (size_t)min(n, N - 1) * rb + (size_t)min(b, nb - 1) * 34; pwd = rd16(p); const uint16_t *q16 = (const uint16_t *)(p + 2); \
          _Pragma("unroll") for (int l = 0; l < 8; l++) pwq[l] = (int)((uint32_t)q16[2 * l] | ((uint32_t)q16[2 * l + 1] << 16)); } \
        pxd = yd[(size_t)min(t, T - 1) * nb + min(b, nb - 1)]; \
        { const int *q = (const int *)(yq + ((size_t)min(xt, T - 1) * nb + min(bx, nb - 1)) * 32); pxq[0] = q[xl]; pxq[1] = q[xl + 1]; } }
#define Q8PF_STORE() { Wd[lr][bq] = wv ? h2f((uint16_t)pwd) : 0.0f; _Pragma("unroll") for (int l = 0; l < 8; l++) Wq[lr][bq * 8 + l] = wv ? pwq[l] : 0; \
        if (tid < 64) Xd[lr][bq] = dv ? h2f((uint16_t)pxd) : 0.0f; \
        Xq[tid >> 4][xb * 8 + xl] = xv ? pxq[0] : 0; Xq[tid >> 4][xb * 8 + xl + 1] = xv ? pxq[1] : 0; }
    Q8PF_LOAD(0); Q8PF_STORE(); __syncthreads();
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const bool more = b0 + 4 < nb;
        if (more) Q8PF_LOAD(b0 + 4);
        const int nbb = min(4, nb - b0);
        for (int bb = 0; bb < nbb; bb++) { const float dw = Wd[r][bb];
            for (int j = 0; j < 4; j++) { const int lt = tg * 4 + j; const float d = dw * Xd[lt][bb];
                for (int l = 0; l < 8; l++) { const int s = __builtin_amdgcn_sdot4(Wq[r][bb * 8 + l], Xq[lt][bb * 8 + l], 0, false); acc[j][l] = fmaf(d, (float)s, acc[j][l]); } } }
        __syncthreads();
        if (more) { Q8PF_STORE(); __syncthreads(); }
    }
#undef Q8PF_LOAD
#undef Q8PF_STORE
    if (n0 + r < N) for (int j = 0; j < 4; j++) { const int tt = t0 + tg * 4 + j; if (tt < T) out[(size_t)tt * N + n0 + r] = hsum8(acc[j]); }
}

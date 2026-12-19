// q8pf2.inc - speed session 81 (2026-12-17): dense Q8_0 batched prefill GEMM with 32-token tiles, env Q8PF=2 (glin_b, n > 1).
// k_mm_q8_0_pf (Q8PF=1): 64 rows x 16 tokens per block -> every weight row is read from L2/HBM once per 16 tokens.
// k_mm_q8_0_pf32: 64 rows x 32 tokens per block, 256 threads, thread = 1 row x 8 tokens (tokens tg*8 .. tg*8+7), 8 lane accumulators per
// token as before -> each weight row is read once per 32 tokens (half the weight traffic). Same next-chunk prefetch as Q8PF=1; activation
// ints staged 4 per thread (32 tokens x 4 blocks x 8 ints), activation scales by threads 0-127. Per output the math is unchanged: the same
// sdot4, the same d = dw * xd, the same fmaf into the same 8 lane accumulators in the same block order and the same hsum8 -> bit-identical.
// Used only when the 32-token grid still has >= 480 blocks (8 per CU): qkv_gate (3072), attn_q / hc up (2048), ssm_out / attn_output /
// shared down (512); attn_k / attn_v / shared gate+up (128), beta_alpha (16) and hc down (80) keep k_mm_q8_0_pf.
__global__ __launch_bounds__(256, 2) void k_mm_q8_0_pf32(const uint8_t *W, size_t rb, int N, int K, const uint16_t *yd, const int8_t *yq, int T, float *out) {
    const int n0 = blockIdx.x * 64, t0 = blockIdx.y * 32, tid = threadIdx.x, r = tid & 63, tg = tid >> 6, nb = K / 32;
    __shared__ int Wq[64][33]; __shared__ float Wd[64][4]; __shared__ int Xq[32][33]; __shared__ float Xd[32][4];
    float acc[8][8];
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
        for (int l = 0; l < 8; l++) acc[j][l] = 0.0f;
    const int lr = tid >> 2, bq = tid & 3, n = n0 + lr;                                      // weight staging: row lr, block bq
    const int dt = t0 + (tid >> 2);                                                          // activation scale staging (tid < 128): token tid>>2, block bq
    const int xt = t0 + (tid >> 3), xb = (tid >> 1) & 3, xl = (tid & 1) * 4;                 // activation ints: token tid>>3, block xb, ints xl..xl+3
    uint32_t pwd = 0, pxd = 0; bool wv = false, xv = false, dv = false; int pwq[8], pxq[4];
#pragma unroll
    for (int l = 0; l < 8; l++) pwq[l] = 0;
#pragma unroll
    for (int l = 0; l < 4; l++) pxq[l] = 0;
#define Q8P2_LOAD(B0) { const int b = (B0) + bq, bx = (B0) + xb; \
        wv = n < N && b < nb; xv = xt < T && bx < nb; dv = dt < T && b < nb; \
        { const uint8_t *p = W + (size_t)min(n, N - 1) * rb + (size_t)min(b, nb - 1) * 34; pwd = rd16(p); const uint16_t *q16 = (const uint16_t *)(p + 2); \
          _Pragma("unroll") for (int l = 0; l < 8; l++) pwq[l] = (int)((uint32_t)q16[2 * l] | ((uint32_t)q16[2 * l + 1] << 16)); } \
        if (tid < 128) pxd = yd[(size_t)min(dt, T - 1) * nb + min(b, nb - 1)]; \
        { const int *q = (const int *)(yq + ((size_t)min(xt, T - 1) * nb + min(bx, nb - 1)) * 32); _Pragma("unroll") for (int l = 0; l < 4; l++) pxq[l] = q[xl + l]; } }
#define Q8P2_STORE() { Wd[lr][bq] = wv ? h2f((uint16_t)pwd) : 0.0f; _Pragma("unroll") for (int l = 0; l < 8; l++) Wq[lr][bq * 8 + l] = wv ? pwq[l] : 0; \
        if (tid < 128) Xd[tid >> 2][bq] = dv ? h2f((uint16_t)pxd) : 0.0f; \
        _Pragma("unroll") for (int l = 0; l < 4; l++) Xq[tid >> 3][xb * 8 + xl + l] = xv ? pxq[l] : 0; }
    Q8P2_LOAD(0); Q8P2_STORE(); __syncthreads();
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const bool more = b0 + 4 < nb;
        if (more) Q8P2_LOAD(b0 + 4);
        const int nbb = min(4, nb - b0);
        for (int bb = 0; bb < nbb; bb++) { const float dw = Wd[r][bb];
#pragma unroll
            for (int j = 0; j < 8; j++) { const int lt = tg * 8 + j; const float d = dw * Xd[lt][bb];
#pragma unroll
                for (int l = 0; l < 8; l++) { const int s = __builtin_amdgcn_sdot4(Wq[r][bb * 8 + l], Xq[lt][bb * 8 + l], 0, false); acc[j][l] = fmaf(d, (float)s, acc[j][l]); } } }
        __syncthreads();
        if (more) { Q8P2_STORE(); __syncthreads(); }
    }
#undef Q8P2_LOAD
#undef Q8P2_STORE
    if (n0 + r < N) for (int j = 0; j < 8; j++) { const int tt = t0 + tg * 8 + j; if (tt < T) out[(size_t)tt * N + n0 + r] = hsum8(acc[j]); }
}

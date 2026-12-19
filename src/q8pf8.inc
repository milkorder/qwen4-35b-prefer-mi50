// q8pf8.inc - speed session 172 (2026-12-18): env Q8PF=8 (n > 4, glin_b, K % 128 == 0).
// Integer-collapsed sdot4 chain for dense Q8_0 prefill:
//   - Chains 8 x __builtin_amdgcn_sdot4 per 32-element Q8_0 block into one exact int32 sum (|s| <= 524,288 < 2^24),
//     followed by a single v_cvt_f32_i32 + v_fma_f32 per block (10 VALU ops vs 24 in pf3/pf5; eliminates hsum8).
//   - Frees 56 VGPRs/thread on 64x32 (acc[8] vs acc[8][8]) and 28 VGPRs/thread on 64x16 (acc[4] vs acc[4][8]),
//     unlocking high occupancy (0 spills) on the 64x32 tile (halving Q8_0 weight HBM reads vs 64x16).
//   - k_mm_q8_0_pf8 (64x32) used when grid >= 240 blocks; k_mm_q8_0_pf8_16 (64x16) fallback for smaller shapes.
//   - 0 B extra VRAM; preserves all tensor-split ranges; n <= 4 decode and Q8PF=7 fallback untouched.

__global__ __launch_bounds__(256, 4) void k_mm_q8_0_pf8(
        const uint8_t *__restrict__ W, size_t rb, int N, int K,
        const uint16_t *__restrict__ yd, const int8_t *__restrict__ yq, int T,
        float *__restrict__ out) {
    const int n0 = blockIdx.x * 64, t0 = blockIdx.y * 32, tid = threadIdx.x, r = tid & 63;
    const int tg = __builtin_amdgcn_readfirstlane(tid >> 6), nb = K / 32;
    __shared__ int Wq[64][36];
    __shared__ float Wd[64][4];
    __shared__ float Xd[32][4];
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j] = 0.0f;
    const int lr = tid >> 2, bq = tid & 3, n = n0 + lr, t = t0 + lr;
    uint32_t pwd = 0, pxd = 0; bool wv = false, dv = false; int pwq[8];
    const int8_t *xrow[8];
#pragma unroll
    for (int j = 0; j < 8; j++) xrow[j] = yq + (size_t)min(t0 + tg * 8 + j, T - 1) * nb * 32;
#pragma unroll
    for (int l = 0; l < 8; l++) pwq[l] = 0;
#define Q8PF8_LOAD(B0) { const int b = (B0) + bq; \
        wv = n < N && b < nb; dv = t < T && b < nb; \
        { const uint8_t *p = W + (size_t)min(n, N - 1) * rb + (size_t)min(b, nb - 1) * 34; pwd = rd16(p); const uint16_t *q16 = (const uint16_t *)(p + 2); \
          _Pragma("unroll") for (int l = 0; l < 8; l++) pwq[l] = (int)((uint32_t)q16[2 * l] | ((uint32_t)q16[2 * l + 1] << 16)); } \
        if (tid < 128) pxd = yd[(size_t)min(t, T - 1) * nb + min(b, nb - 1)]; }
#define Q8PF8_STORE() { Wd[lr][bq] = wv ? h2f((uint16_t)pwd) : 0.0f; \
        int4 *wd4 = (int4 *)&Wq[lr][bq * 8]; \
        wd4[0] = wv ? make_int4(pwq[0], pwq[1], pwq[2], pwq[3]) : make_int4(0, 0, 0, 0); \
        wd4[1] = wv ? make_int4(pwq[4], pwq[5], pwq[6], pwq[7]) : make_int4(0, 0, 0, 0); \
        if (tid < 128) Xd[lr][bq] = dv ? h2f((uint16_t)pxd) : 0.0f; }
    Q8PF8_LOAD(0); Q8PF8_STORE(); __syncthreads();
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const bool more = b0 + 4 < nb;
        if (more) Q8PF8_LOAD(b0 + 4);
#pragma unroll 1
        for (int bb = 0; bb < 4; bb++) {
            const float dw = Wd[r][bb];
            const int4 w0 = *(const int4 *)&Wq[r][bb * 8];
            const int4 w1 = *(const int4 *)&Wq[r][bb * 8 + 4];
            const int W0[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int lt = tg * 8 + j;
                const float d = dw * Xd[lt][bb];
                const int *xq = (const int *)(xrow[j] + (size_t)(b0 + bb) * 32);
                int s = 0;
#pragma unroll
                for (int l = 0; l < 8; l++) s = __builtin_amdgcn_sdot4(W0[l], xq[l], s, false);
                acc[j] = fmaf(d, (float)s, acc[j]);
            }
        }
        __syncthreads();
        if (more) { Q8PF8_STORE(); __syncthreads(); }
    }
#undef Q8PF8_LOAD
#undef Q8PF8_STORE
    if (n0 + r < N) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int tt = t0 + tg * 8 + j;
            if (tt < T) out[(size_t)tt * N + n0 + r] = acc[j];
        }
    }
}

__global__ __launch_bounds__(256, 4) void k_mm_q8_0_pf8_16(
        const uint8_t *__restrict__ W, size_t rb, int N, int K,
        const uint16_t *__restrict__ yd, const int8_t *__restrict__ yq, int T,
        float *__restrict__ out) {
    const int n0 = blockIdx.x * 64, t0 = blockIdx.y * 16, tid = threadIdx.x, r = tid & 63;
    const int tg = __builtin_amdgcn_readfirstlane(tid >> 6), nb = K / 32;
    __shared__ int Wq[64][36];
    __shared__ float Wd[64][4];
    __shared__ float Xd[16][4];
    float acc[4];
#pragma unroll
    for (int j = 0; j < 4; j++) acc[j] = 0.0f;
    const int lr = tid >> 2, bq = tid & 3, n = n0 + lr, t = t0 + lr;
    uint32_t pwd = 0, pxd = 0; bool wv = false, dv = false; int pwq[8];
    const int8_t *xrow[4];
#pragma unroll
    for (int j = 0; j < 4; j++) xrow[j] = yq + (size_t)min(t0 + tg * 4 + j, T - 1) * nb * 32;
#pragma unroll
    for (int l = 0; l < 8; l++) pwq[l] = 0;
#define Q8PF8_16_LOAD(B0) { const int b = (B0) + bq; \
        wv = n < N && b < nb; dv = t < T && b < nb; \
        { const uint8_t *p = W + (size_t)min(n, N - 1) * rb + (size_t)min(b, nb - 1) * 34; pwd = rd16(p); const uint16_t *q16 = (const uint16_t *)(p + 2); \
          _Pragma("unroll") for (int l = 0; l < 8; l++) pwq[l] = (int)((uint32_t)q16[2 * l] | ((uint32_t)q16[2 * l + 1] << 16)); } \
        if (tid < 64) pxd = yd[(size_t)min(t, T - 1) * nb + min(b, nb - 1)]; }
#define Q8PF8_16_STORE() { Wd[lr][bq] = wv ? h2f((uint16_t)pwd) : 0.0f; \
        int4 *wd4 = (int4 *)&Wq[lr][bq * 8]; \
        wd4[0] = wv ? make_int4(pwq[0], pwq[1], pwq[2], pwq[3]) : make_int4(0, 0, 0, 0); \
        wd4[1] = wv ? make_int4(pwq[4], pwq[5], pwq[6], pwq[7]) : make_int4(0, 0, 0, 0); \
        if (tid < 64) Xd[lr][bq] = dv ? h2f((uint16_t)pxd) : 0.0f; }
    Q8PF8_16_LOAD(0); Q8PF8_16_STORE(); __syncthreads();
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const bool more = b0 + 4 < nb;
        if (more) Q8PF8_16_LOAD(b0 + 4);
#pragma unroll 1
        for (int bb = 0; bb < 4; bb++) {
            const float dw = Wd[r][bb];
            const int4 w0 = *(const int4 *)&Wq[r][bb * 8];
            const int4 w1 = *(const int4 *)&Wq[r][bb * 8 + 4];
            const int W0[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int lt = tg * 4 + j;
                const float d = dw * Xd[lt][bb];
                const int *xq = (const int *)(xrow[j] + (size_t)(b0 + bb) * 32);
                int s = 0;
#pragma unroll
                for (int l = 0; l < 8; l++) s = __builtin_amdgcn_sdot4(W0[l], xq[l], s, false);
                acc[j] = fmaf(d, (float)s, acc[j]);
            }
        }
        __syncthreads();
        if (more) { Q8PF8_16_STORE(); __syncthreads(); }
    }
#undef Q8PF8_16_LOAD
#undef Q8PF8_16_STORE
    if (n0 + r < N) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int tt = t0 + tg * 4 + j;
            if (tt < T) out[(size_t)tt * N + n0 + r] = acc[j];
        }
    }
}

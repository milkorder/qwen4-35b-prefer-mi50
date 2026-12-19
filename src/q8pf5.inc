// q8pf5.inc - speed session 129 (2026-12-17): env Q8PF=5 (n > 1, glin_b, K % 128 == 0, grid >= 120 blocks).
// k_mm_q8_0_pf5 = k_mm_q8_0_pf3 (q8pf3.inc, S84) upgraded from 64x16 (4 tokens/wave) to 64x32 (8 tokens/wave) with wave-uniform s_load:
//  1) Halves HBM weight reads (16 T-tiles vs 32 at BATCH=512 -> ~230 GB less HBM traffic at 4k!), halves Wq LDS staging writes/reads
//     per token, and halves __syncthreads() barriers per token.
//  2) Pads Wq[64][33] -> Wq[64][36] (16-byte aligned, bank-conflict-free for ds_write_b128/ds_read_b128; total LDS 10,752 B):
//     2 x ds_write_b128 + 2 x ds_read_b128 per block instead of 4 x ds_write2_b32 + 4 x ds_read2_b32.
//  3) Keeps exact same sdot4(W, X) + d = dw * xd + fmaf into acc[j][0..7] in b = 0..nb-1 order + hsum8(acc[j]) -> 100% bit-identical.
// Host guard: ((N + 63) / 64) * ((n + 31) / 32) >= 120 (at least 2 blocks/CU across 60 CUs); smaller shapes fall back to k_mm_q8_0_pf3.
__global__ __launch_bounds__(256, 2) void k_mm_q8_0_pf5(
        const uint8_t *__restrict__ W, size_t rb, int N, int K,
        const uint16_t *__restrict__ yd, const int8_t *__restrict__ yq, int T,
        float *__restrict__ out) {
    const int n0 = blockIdx.x * 64, t0 = blockIdx.y * 32, tid = threadIdx.x, r = tid & 63;
    const int tg = __builtin_amdgcn_readfirstlane(tid >> 6), nb = K / 32;
    __shared__ int Wq[64][36];
    __shared__ float Wd[64][4];
    __shared__ float Xd[32][4];
    float acc[8][8];
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
        for (int l = 0; l < 8; l++) acc[j][l] = 0.0f;
    const int lr = tid >> 2, bq = tid & 3, n = n0 + lr, t = t0 + lr;
    uint32_t pwd = 0, pxd = 0; bool wv = false, dv = false; int pwq[8];
    const int8_t *xrow[8];
#pragma unroll
    for (int j = 0; j < 8; j++) xrow[j] = yq + (size_t)min(t0 + tg * 8 + j, T - 1) * nb * 32;
#pragma unroll
    for (int l = 0; l < 8; l++) pwq[l] = 0;
#define Q8PF5_LOAD(B0) { const int b = (B0) + bq; \
        wv = n < N && b < nb; dv = t < T && b < nb; \
        { const uint8_t *p = W + (size_t)min(n, N - 1) * rb + (size_t)min(b, nb - 1) * 34; pwd = rd16(p); const uint16_t *q16 = (const uint16_t *)(p + 2); \
          _Pragma("unroll") for (int l = 0; l < 8; l++) pwq[l] = (int)((uint32_t)q16[2 * l] | ((uint32_t)q16[2 * l + 1] << 16)); } \
        if (tid < 128) pxd = yd[(size_t)min(t, T - 1) * nb + min(b, nb - 1)]; }
#define Q8PF5_STORE() { Wd[lr][bq] = wv ? h2f((uint16_t)pwd) : 0.0f; \
        int4 *wd4 = (int4 *)&Wq[lr][bq * 8]; \
        wd4[0] = wv ? make_int4(pwq[0], pwq[1], pwq[2], pwq[3]) : make_int4(0, 0, 0, 0); \
        wd4[1] = wv ? make_int4(pwq[4], pwq[5], pwq[6], pwq[7]) : make_int4(0, 0, 0, 0); \
        if (tid < 128) Xd[lr][bq] = dv ? h2f((uint16_t)pxd) : 0.0f; }
    Q8PF5_LOAD(0); Q8PF5_STORE(); __syncthreads();
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const bool more = b0 + 4 < nb;
        if (more) Q8PF5_LOAD(b0 + 4);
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
#pragma unroll
                for (int l = 0; l < 8; l++) {
                    const int s = __builtin_amdgcn_sdot4(W0[l], xq[l], 0, false);
                    acc[j][l] = fmaf(d, (float)s, acc[j][l]);
                }
            }
        }
        __syncthreads();
        if (more) { Q8PF5_STORE(); __syncthreads(); }
    }
#undef Q8PF5_LOAD
#undef Q8PF5_STORE
    if (n0 + r < N) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int tt = t0 + tg * 8 + j;
            if (tt < T) out[(size_t)tt * N + n0 + r] = hsum8(acc[j]);
        }
    }
}

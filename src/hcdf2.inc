// hcdf2.inc - speed session 122 (2026-12-17): env HCDF=2. Small-N, large-K Q8_0 prefill GEMM (hc_down_mv: N=256/260, K=8192, T=512).
// k_mm_q8_0_pf3 (64x16) launches only 128 blocks (N=256) or 160 blocks (N=260, 18.75% tail waste) across 60 CUs and reads W 32 times.
// k_mm_q8_0_hcd2 uses 16 output rows x 32 tokens per 256-thread block (dim3((N+15)/16, (T+31)/32)):
//  - N=256 -> 256 blocks (4.27/CU, 0% tail waste), N=260 -> 272 blocks (4.53/CU, 4.4% tail waste), and 2x fewer HBM W reads (16 T-tiles).
//  - 4 K-blocks (128 K) per chunk staged cooperatively into 7,104 B LDS (Wq[16][33], Wd[16][4], Xq[32][33], Xd[32][4]) with 1-chunk
//    register prefetch (2 ints W + 1 int4 X per thread), 0 spills, high occupancy (4-5 waves/SIMD).
//  - Each thread computes 1 row (r = tid & 15) x 2 tokens (jt = tid >> 4) with exact same b = 0..nb-1 sdot4 + fmaf order and hsum8 -> bit-identical.
// Host guard: K % 128 == 0, N <= 320, K >= 4096.
__global__ __launch_bounds__(256, 4) void k_mm_q8_0_hcd2(
        const uint8_t *__restrict__ W, size_t rb, int N, int K,
        const uint16_t *__restrict__ yd, const int8_t *__restrict__ yq, int T,
        float *__restrict__ out) {
    const int n0 = blockIdx.x * 16, t0 = blockIdx.y * 32, tid = threadIdx.x, nb = K / 32;
    const int r = tid & 15, jt = tid >> 4;

    __shared__ int Wq[16][33];
    __shared__ float Wd[16][4];
    __shared__ int Xq[32][33];
    __shared__ float Xd[32][4];

    float acc[2][8];
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
        for (int l = 0; l < 8; l++) acc[j][l] = 0.0f;

    // Staging indices (256 threads):
    // W: 16 rows x 4 K-blocks = 64 Q8_0 blocks -> 4 threads/block (each loads 2 ints = 8 B; wq==0 loads d)
    const int wr = tid >> 4, wb = (tid >> 2) & 3, wq = tid & 3;
    const int wn = n0 + wr;
    const bool wv = wn < N;
    const uint8_t *wrow = W + (size_t)min(wn, N - 1) * rb;

    // X: 32 tokens x 4 K-blocks = 128 Q8_0 blocks -> 2 threads/block (each loads 1 int4 = 16 B; xh==0 loads d)
    const int xt = tid >> 3, xb = (tid >> 1) & 3, xh = tid & 1;
    const int xtok = t0 + xt;
    const bool xv = xtok < T;
    const int xtc = min(xtok, T - 1);
    const int8_t *xrow = yq + (size_t)xtc * nb * 32;
    const uint16_t *xdrow = yd + (size_t)xtc * nb;

    int pw0 = 0, pw1 = 0;
    uint16_t pwd = 0, pxd = 0;
    int4 px = {0, 0, 0, 0};

#define HCD2_LOAD(B0) { \
        const uint8_t *wp = wrow + (size_t)((B0) + wb) * 34; \
        if (wq == 0) pwd = rd16(wp); \
        const uint16_t *q16 = (const uint16_t *)(wp + 2 + wq * 8); \
        pw0 = (int)((uint32_t)q16[0] | ((uint32_t)q16[1] << 16)); \
        pw1 = (int)((uint32_t)q16[2] | ((uint32_t)q16[3] << 16)); \
        if (xh == 0) pxd = xdrow[(B0) + xb]; \
        px = *(const int4 *)(xrow + (size_t)((B0) + xb) * 32 + xh * 16); \
    }
#define HCD2_STORE() { \
        if (wq == 0) Wd[wr][wb] = wv ? h2f(pwd) : 0.0f; \
        Wq[wr][wb * 8 + wq * 2]     = wv ? pw0 : 0; \
        Wq[wr][wb * 8 + wq * 2 + 1] = wv ? pw1 : 0; \
        if (xh == 0) Xd[xt][xb] = xv ? h2f(pxd) : 0.0f; \
        Xq[xt][xb * 8 + xh * 4]     = xv ? px.x : 0; \
        Xq[xt][xb * 8 + xh * 4 + 1] = xv ? px.y : 0; \
        Xq[xt][xb * 8 + xh * 4 + 2] = xv ? px.z : 0; \
        Xq[xt][xb * 8 + xh * 4 + 3] = xv ? px.w : 0; \
    }

    HCD2_LOAD(0);
    HCD2_STORE();
    __syncthreads();

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const bool more = b0 + 4 < nb;
        if (more) HCD2_LOAD(b0 + 4);
#pragma unroll 1
        for (int bb = 0; bb < 4; bb++) {
            const float dw = Wd[r][bb];
            int wv8[8];
#pragma unroll
            for (int l = 0; l < 8; l++) wv8[l] = Wq[r][bb * 8 + l];
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int lt = jt * 2 + j;
                const float d = dw * Xd[lt][bb];
#pragma unroll
                for (int l = 0; l < 8; l++) {
                    const int s = __builtin_amdgcn_sdot4(wv8[l], Xq[lt][bb * 8 + l], 0, false);
                    acc[j][l] = fmaf(d, (float)s, acc[j][l]);
                }
            }
        }
        __syncthreads();
        if (more) { HCD2_STORE(); __syncthreads(); }
    }
#undef HCD2_LOAD
#undef HCD2_STORE

    if (n0 + r < N) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int tt = t0 + jt * 2 + j;
            if (tt < T) out[(size_t)tt * N + n0 + r] = hsum8(acc[j]);
        }
    }
}

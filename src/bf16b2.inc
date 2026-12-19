// bf16b2.inc - speed session 119 (2026-12-17): env BF16B=2. Tiled BF16 projections (PLE key 2048->8192, value 2048->2048,
// indexer q_proj 2048->512, k_proj 2048->128) with k_mm_bf16_t16 (16 output rows x 32 tokens per 256-thread block, KT = 64).
// Same pattern as F32B=2 (k_mm_f32_t16): coalesced uint2 (4 bf16) weight loads unpacked to float4 into WS[16][64] ONCE during staging,
// coalesced float4 X loads rounded via bf16r() ONCE during staging into XS[32][68] (stride 68 avoids 8-way bank conflicts),
// 1-tile ahead scalar-register prefetch (0 spills, 0 scratch), exact same lane-to-K fmaf order and __shfl_down hsum8 -> bit-identical.
// Total LDS = 12,800 B -> 4 blocks/CU. Host guard: N % 16 == 0, K % 64 == 0, K <= 2048.
__global__ __launch_bounds__(256, 4) void k_mm_bf16_t16(const uint16_t *__restrict__ W, int N, int K, const float *__restrict__ X, int T, float *__restrict__ out) {
    constexpr int KT = 64;
    const int n0 = blockIdx.x * 16, t0 = blockIdx.y * 32, tid = threadIdx.x, g = tid >> 3, l = tid & 7, t = t0 + g;
    __shared__ float WS[16][KT];
    __shared__ float XS[32][68];
    float a[16];
#pragma unroll
    for (int r = 0; r < 16; r++) a[r] = 0.0f;

    const int wr = tid >> 4, wc = (tid & 15) * 4;
    const int xr0 = tid >> 4, xr1 = xr0 + 16;
    const uint16_t *wp = W + (size_t)(n0 + wr) * K + wc;
    const float *xp0 = X + (size_t)min(t0 + xr0, T - 1) * K + wc;
    const float *xp1 = X + (size_t)min(t0 + xr1, T - 1) * K + wc;

    {
        const uint2 w2 = *(const uint2 *)(wp);
        const float4 x4a = *(const float4 *)(xp0);
        const float4 x4b = *(const float4 *)(xp1);
        *(float4 *)&WS[wr][wc] = make_float4(
            __uint_as_float((w2.x & 0xFFFFu) << 16), __uint_as_float(w2.x & 0xFFFF0000u),
            __uint_as_float((w2.y & 0xFFFFu) << 16), __uint_as_float(w2.y & 0xFFFF0000u));
        *(float4 *)&XS[xr0][wc] = make_float4(bf16r(x4a.x), bf16r(x4a.y), bf16r(x4a.z), bf16r(x4a.w));
        *(float4 *)&XS[xr1][wc] = make_float4(bf16r(x4b.x), bf16r(x4b.y), bf16r(x4b.z), bf16r(x4b.w));
    }
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += KT) {
        const bool more = (k0 + KT) < K;
        uint32_t wu0 = 0u, wu1 = 0u;
        float xa0 = 0.0f, xa1 = 0.0f, xa2 = 0.0f, xa3 = 0.0f;
        float xb0 = 0.0f, xb1 = 0.0f, xb2 = 0.0f, xb3 = 0.0f;
        if (more) {
            const uint2 w2   = *(const uint2  *)(wp  + k0 + KT);
            const float4 x4a = *(const float4 *)(xp0 + k0 + KT);
            const float4 x4b = *(const float4 *)(xp1 + k0 + KT);
            wu0 = w2.x; wu1 = w2.y;
            xa0 = x4a.x; xa1 = x4a.y; xa2 = x4a.z; xa3 = x4a.w;
            xb0 = x4b.x; xb1 = x4b.y; xb2 = x4b.z; xb3 = x4b.w;
        }
#pragma unroll 1
        for (int i = 0; i < KT; i += 8) {
            const float xv = XS[g][i + l];
#pragma unroll
            for (int r = 0; r < 16; r++) a[r] = fmaf(WS[r][i + l], xv, a[r]);
        }
        __syncthreads();
        if (more) {
            *(float4 *)&WS[wr][wc] = make_float4(
                __uint_as_float((wu0 & 0xFFFFu) << 16), __uint_as_float(wu0 & 0xFFFF0000u),
                __uint_as_float((wu1 & 0xFFFFu) << 16), __uint_as_float(wu1 & 0xFFFF0000u));
            *(float4 *)&XS[xr0][wc] = make_float4(bf16r(xa0), bf16r(xa1), bf16r(xa2), bf16r(xa3));
            *(float4 *)&XS[xr1][wc] = make_float4(bf16r(xb0), bf16r(xb1), bf16r(xb2), bf16r(xb3));
            __syncthreads();
        }
    }

#pragma unroll
    for (int r = 0; r < 16; r++) {
        float v = a[r];
        v = __shfl_down(v, 4) + v;
        v = v + __shfl_down(v, 2);
        v = v + __shfl_down(v, 1);
        if (l == 0 && t < T) out[(size_t)t * N + n0 + r] = v;
    }
}

// bf16b2.inc - speed session 167 (2026-12-18): env BF16SN=1 (default) / BF16SN=0 (old k_mm_bf16_t16). Small-n (n = 2..4, sn3 active)
// BF16 indexer projections in glin_bf16_aprep (indexer.k_proj 2048->128, indexer.q_proj 2048->512).
// k_mm_bf16_t16 at n = 3 launches N/16 blocks (8 for k_proj, 32 for q_proj) and uses 3 of its 32 token groups.
// k_mv_bf16_sn<T>: 1 output row per 256-thread block, grid dim3(N). All 256 threads stage the bf16 weight row (unpacked to float, uint2 loads)
// and the T activation rows (float4 loads, bf16r) into LDS once. Then thread group g = tid >> 3 < T handles token g with lanes l = tid & 7:
// a = fmaf(w, bf16r(x), a) over i = l, l+8, ... in order, then the same __shfl_down hsum8 tree as k_mm_bf16_t16 -> bit-identical.
// The other 224 threads only take part in staging. No barrier inside the math.
template <int T>
__global__ __launch_bounds__(256) void k_mv_bf16_sn(const uint16_t *__restrict__ W, int N, int K, const float *__restrict__ X, float *__restrict__ out) {
    const int row = blockIdx.x, tid = threadIdx.x, g = tid >> 3, l = tid & 7;
    __shared__ float WS[2048];
    __shared__ float XS[T][2048];
    {
        const uint2 *w2 = (const uint2 *)(W + (size_t)row * K);
        const int v0 = tid, v1 = tid + 256;   // K/4 = 512 uint2 per row (K = 2048)
        const uint2 a = w2[v0], b = w2[v1];
        *(float4 *)&WS[4 * v0] = make_float4(__uint_as_float((a.x & 0xFFFFu) << 16), __uint_as_float(a.x & 0xFFFF0000u),
                                            __uint_as_float((a.y & 0xFFFFu) << 16), __uint_as_float(a.y & 0xFFFF0000u));
        *(float4 *)&WS[4 * v1] = make_float4(__uint_as_float((b.x & 0xFFFFu) << 16), __uint_as_float(b.x & 0xFFFF0000u),
                                            __uint_as_float((b.y & 0xFFFFu) << 16), __uint_as_float(b.y & 0xFFFF0000u));
    }
#pragma unroll
    for (int j = 0; j < T; j++) {
        const float4 *x4 = (const float4 *)(X + (size_t)j * K);
        const int v0 = tid, v1 = tid + 256;
        const float4 a = x4[v0], b = x4[v1];
        *(float4 *)&XS[j][4 * v0] = make_float4(bf16r(a.x), bf16r(a.y), bf16r(a.z), bf16r(a.w));
        *(float4 *)&XS[j][4 * v1] = make_float4(bf16r(b.x), bf16r(b.y), bf16r(b.z), bf16r(b.w));
    }
    __syncthreads();
    if (g < T) {
        float a = 0.0f;
        for (int i = 0; i < K; i += 8) a = fmaf(WS[i + l], XS[g][i + l], a);
        a = __shfl_down(a, 4) + a;
        a = a + __shfl_down(a, 2);
        a = a + __shfl_down(a, 1);
        if (l == 0) out[(size_t)g * N + row] = a;
    }
}

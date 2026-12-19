// f32b2.inc - speed session 118 (2026-12-17): env F32B=2. Prefill F32 router logits (ffn_gate_inp, 2048 -> 256, 40 layers).
// k_mm_f32_t16: 16 output rows x 32 tokens per 256-thread block (was 4x32 in k_mm_f32_t4 -> 4x less X traffic), KT = 64 K-tiles.
// Both W (16x64) and X (32x64) are staged into LDS with coalesced float4 loads (1 float4 W + 2 float4 X per thread) and
// prefetched one K-tile ahead into scalar registers to overlap global loads with 128 FMAs/thread (0 spills, 0 scratch).
// XS has stride 68 (16-byte aligned for ds_write_b128, avoids 8-way bank conflict on XS[g][i+l]).
// Exact same thread-to-lane mapping (g = tid>>3, l = tid&7, i = l, l+8, ...) and exact same hsum8 add tree via __shfl_down
// (no S LDS needed; total LDS = 12,800 B -> 4 blocks/CU). Host guard: N % 16 == 0, K % 64 == 0, K <= 2048.
__global__ __launch_bounds__(256, 4) void k_mm_f32_t16(const float *__restrict__ W, int N, int K, const float *__restrict__ X, int T, float *__restrict__ out) {
    constexpr int KT = 64;
    const int n0 = blockIdx.x * 16, t0 = blockIdx.y * 32, tid = threadIdx.x, g = tid >> 3, l = tid & 7, t = t0 + g;
    __shared__ float WS[16][KT];
    __shared__ float XS[32][68];
    float a[16];
#pragma unroll
    for (int r = 0; r < 16; r++) a[r] = 0.0f;

    const int wr = tid >> 4, wc = (tid & 15) * 4;
    const int xr0 = tid >> 4, xr1 = xr0 + 16;
    const float *wp = W + (size_t)(n0 + wr) * K + wc;
    const float *xp0 = X + (size_t)min(t0 + xr0, T - 1) * K + wc;
    const float *xp1 = X + (size_t)min(t0 + xr1, T - 1) * K + wc;

    {
        const float4 w4 = *(const float4 *)(wp);
        const float4 x4a = *(const float4 *)(xp0);
        const float4 x4b = *(const float4 *)(xp1);
        *(float4 *)&WS[wr][wc] = w4;
        *(float4 *)&XS[xr0][wc] = x4a;
        *(float4 *)&XS[xr1][wc] = x4b;
    }
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += KT) {
        const bool more = (k0 + KT) < K;
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        float xa0 = 0.0f, xa1 = 0.0f, xa2 = 0.0f, xa3 = 0.0f;
        float xb0 = 0.0f, xb1 = 0.0f, xb2 = 0.0f, xb3 = 0.0f;
        if (more) {
            const float4 w4  = *(const float4 *)(wp  + k0 + KT);
            const float4 x4a = *(const float4 *)(xp0 + k0 + KT);
            const float4 x4b = *(const float4 *)(xp1 + k0 + KT);
            w0 = w4.x; w1 = w4.y; w2 = w4.z; w3 = w4.w;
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
            *(float4 *)&WS[wr][wc]  = make_float4(w0, w1, w2, w3);
            *(float4 *)&XS[xr0][wc] = make_float4(xa0, xa1, xa2, xa3);
            *(float4 *)&XS[xr1][wc] = make_float4(xb0, xb1, xb2, xb3);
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

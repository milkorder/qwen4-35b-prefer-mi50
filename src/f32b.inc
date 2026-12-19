// f32b.inc - speed session 90 (2026-12-17): env F32B=1. Prefill F32 router logits (ffn_gate_inp, 2048 -> 256, 40 layers) with k_mm_f32_t4
// instead of k_mm_f32_t (rtf.inc, session 24: one 256-thread block per (output row, 32 tokens); s87 trace 320 calls x 0.86 ms = 0.276 s at 4k).
// k_mm_f32_t4 = one block per (4 output rows, 32 tokens), so each x load (x[i + l]) is used for 4 rows -> X traffic / 4 (same idea as BF16B=1).
// Weights: 4 full F32 rows would be 32 KB LDS; instead the 4 rows are staged in LDS one K tile of KT = 512 floats at a time (WS[4][512] = 8 KB,
// + S[4][32][8] = 4 KB -> 12,288 B). Per output: lane l of token group g sums a = fmaf(w, x, a) over i = l, l+8, ... in the same order across the
// tiles, S[r][g][l] = a, lane 0 does the same hsum8 -> bit-identical. Host guard: N % 4 == 0, K % 512 == 0, K <= 2048.
static int G_F32B = 0;
__global__ __launch_bounds__(256) void k_mm_f32_t4(const float *W, int N, int K, const float *X, int T, float *out) {
    constexpr int KT = 512;
    const int n0 = blockIdx.x * 4, tid = threadIdx.x, g = tid >> 3, l = tid & 7, t = blockIdx.y * 32 + g;
    __shared__ float WS[4][KT]; __shared__ float S[4][32][8];
    float a[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const float *x = X + (size_t)t * K;
    for (int k0 = 0; k0 < K; k0 += KT) {
        __syncthreads();   // previous tile done (all threads)
#pragma unroll
        for (int r = 0; r < 4; r++) for (int i = tid; i < KT; i += 256) WS[r][i] = W[(size_t)(n0 + r) * K + k0 + i];
        __syncthreads();
        if (t < T) {
            for (int i = 0; i < KT; i += 8) { const float xv = x[k0 + i + l];
#pragma unroll
                for (int r = 0; r < 4; r++) a[r] = fmaf(WS[r][i + l], xv, a[r]); }
        }
    }
    if (t < T) {
#pragma unroll
        for (int r = 0; r < 4; r++) S[r][g][l] = a[r]; }
    __syncthreads();
    if (l == 0 && t < T) {
#pragma unroll
        for (int r = 0; r < 4; r++) out[(size_t)t * N + n0 + r] = hsum8(S[r][g]); }
}

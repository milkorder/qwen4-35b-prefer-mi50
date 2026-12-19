// bf16b.inc - speed session 89 (2026-12-17): env BF16B=1. Tiled BF16 projections (PLE key 2048 -> 8192 and value 2048 -> 2048 in blk.1,
// indexer q_proj 2048 -> 512 and k_proj 2048 -> 128 in the 10 attention layers) with k_mm_bf16_t4 instead of k_mm_bf16_t (plef.inc).
// k_mm_bf16_t = one block per (output ROW, 32 tokens): every block re-reads its 32 token rows of X (32 x 8 KB) from L2 for a single output
// row -> for ple_key (8192 rows x 16 token tiles) ~34 GB of L2 reads per 512-token chunk; s87 trace: 26.8 ms per call, k_mm_bf16_t 0.451 s total.
// k_mm_bf16_t4 = one block per (4 output rows, 32 tokens): each x load (bf16r(x[i + l])) is used for 4 rows whose bf16 weights sit in LDS
// -> X traffic / 4. Per output: lane l of token group g sums a = fmaf(w, bf16r(x), a) over i = l, l+8, ... in the same order, S[r][g][l] = a,
// lane 0 does the same hsum8 -> bit-identical. Host: N % 4 == 0, K % 8 == 0, K <= 2048 (all four shapes qualify).
static int G_BF16B = 0;
__global__ __launch_bounds__(256) void k_mm_bf16_t4(const uint16_t *W, int N, int K, const float *X, int T, float *out) {
    const int n0 = blockIdx.x * 4, tid = threadIdx.x, g = tid >> 3, l = tid & 7, t = blockIdx.y * 32 + g;
    __shared__ uint16_t WS[4][2048]; __shared__ float S[4][32][8];
    for (int v = tid; v < K / 2; v += 256) {   // 4 rows, one 32-bit word (2 bf16) per thread per step
#pragma unroll
        for (int r = 0; r < 4; r++) ((uint32_t *)WS[r])[v] = ((const uint32_t *)(W + (size_t)(n0 + r) * K))[v]; }
    __syncthreads();
    if (t < T) { const float *x = X + (size_t)t * K; float a[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int i = 0; i < K; i += 8) { const float xv = bf16r(x[i + l]);
#pragma unroll
            for (int r = 0; r < 4; r++) { const float w = __uint_as_float((unsigned)WS[r][i + l] << 16); a[r] = fmaf(w, xv, a[r]); } }
#pragma unroll
        for (int r = 0; r < 4; r++) S[r][g][l] = a[r]; }
    __syncthreads();
    if (l == 0 && t < T) {
#pragma unroll
        for (int r = 0; r < 4; r++) out[(size_t)t * N + n0 + r] = hsum8(S[r][g]); }
}
#include "bf16b2.inc"   // session 119

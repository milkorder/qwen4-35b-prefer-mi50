// q8f.inc - speed session 26 (2026-12-16): dense Q8_0 batched GEMM (hc down/up, mixer in/out projections, shared expert), env Q8F=1.
// k_mm_q8_0 grid = (row tiles, token tiles) with row tiles fastest: blocks running at the same time share the same 16 tokens but each reads a
// different 64-row weight tile, so every token tile re-reads the whole weight matrix from HBM (e.g. attn_qkv_gate 26.7 MB x 32 token tiles per chunk).
// k_mm_q8_0_s = the same kernel body with the grid swapped (token tiles fastest): neighbouring blocks share one 64-row weight tile (~140 KB at K=2048),
// which then comes from L2 for most of them. Per output: same loads, same sdot4 / fmaf order, same hsum8 -> bit-identical.
static int G_Q8F = 0;
__global__ __launch_bounds__(256) void k_mm_q8_0_s(const uint8_t *W, size_t rb, int N, int K, const uint16_t *yd, const int8_t *yq, int T, float *out) {
    const int n0 = blockIdx.y * 64, t0 = blockIdx.x * 16, tid = threadIdx.x, r = tid & 63, tg = tid >> 6, nb = K / 32;
    __shared__ int Wq[64][33]; __shared__ float Wd[64][4]; __shared__ int Xq[16][33]; __shared__ float Xd[16][4];
    float acc[4][8]; for (int j = 0; j < 4; j++) for (int l = 0; l < 8; l++) acc[j][l] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
        { const int lr = tid >> 2, bb = tid & 3, n = n0 + lr, b = b0 + bb;
          if (n < N && b < nb) { const uint8_t *p = W + (size_t)n * rb + (size_t)b * 34; Wd[lr][bb] = h2f(rd16(p)); const uint16_t *q16 = (const uint16_t *)(p + 2);
              for (int l = 0; l < 8; l++) Wq[lr][bb * 8 + l] = (int)((uint32_t)q16[2 * l] | ((uint32_t)q16[2 * l + 1] << 16)); }
          else { Wd[lr][bb] = 0.0f; for (int l = 0; l < 8; l++) Wq[lr][bb * 8 + l] = 0; } }
        if (tid < 64) { const int lt = tid >> 2, bb = tid & 3, t = t0 + lt, b = b0 + bb;
          if (t < T && b < nb) { Xd[lt][bb] = h2f(yd[(size_t)t * nb + b]); const int *q = (const int *)(yq + ((size_t)t * nb + b) * 32); for (int l = 0; l < 8; l++) Xq[lt][bb * 8 + l] = q[l]; }
          else { Xd[lt][bb] = 0.0f; for (int l = 0; l < 8; l++) Xq[lt][bb * 8 + l] = 0; } }
        __syncthreads();
        const int nbb = min(4, nb - b0);
        for (int bb = 0; bb < nbb; bb++) { const float dw = Wd[r][bb];
            for (int j = 0; j < 4; j++) { const int lt = tg * 4 + j; const float d = dw * Xd[lt][bb];
                for (int l = 0; l < 8; l++) { const int s = __builtin_amdgcn_sdot4(Wq[r][bb * 8 + l], Xq[lt][bb * 8 + l], 0, false); acc[j][l] = fmaf(d, (float)s, acc[j][l]); } } }
        __syncthreads();
    }
    const int n = n0 + r; if (n < N) for (int j = 0; j < 4; j++) { const int t = t0 + tg * 4 + j; if (t < T) out[(size_t)t * N + n] = hsum8(acc[j]); }
}

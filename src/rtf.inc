// rtf.inc - speed session 24 (2026-12-16): prefill F32 router logits (ffn_gate_inp, F32 2048 -> 256; the only 2-D F32 weight used by glin_b), env RTF=1.
// k_mm_f32 runs one 64-thread block per (output row, token) and only 8 of its threads work: lane l sums fmaf(w, x, a) over i = l, l+8, ..., then thread 0 does hsum8.
// k_mm_f32_t: one 256-thread block per (output row, 32 tokens); group g = 8 lanes computes token blockIdx.y*32+g with the same loop and the same hsum8,
// so bit-identical. The F32 weight row is read once per block into LDS (K <= 2048 floats = 8 KB).
static int G_RTF = 0;
__global__ __launch_bounds__(256) void k_mm_f32_t(const float *W, int N, int K, const float *X, int T, float *out) {
    const int n = blockIdx.x, tid = threadIdx.x, g = tid >> 3, l = tid & 7, t = blockIdx.y * 32 + g;
    __shared__ float WS[2048]; __shared__ float S[32][8];
    const float *wf = W + (size_t)n * K;
    for (int i = tid; i < K; i += 256) WS[i] = wf[i];
    __syncthreads();
    if (t < T) { const float *x = X + (size_t)t * K; float a = 0;
        for (int i = 0; i < K; i += 8) a = fmaf(WS[i + l], x[i + l], a);
        S[g][l] = a; }
    __syncthreads();
    if (l == 0 && t < T) out[(size_t)t * N + n] = hsum8(S[g]);
}

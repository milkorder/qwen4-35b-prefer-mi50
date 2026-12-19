// rtf1.inc - speed session 34 (2026-12-16): decode (n == 1) F32 matvec for the router logits (ffn_gate_inp, F32 2048 -> 256), env RTF1=1.
// glin -> k_mv_f: one 64-thread block per output row, only 8 lanes work; lane l runs a = fmaf(w[i+l], x[i+l], a) for i = 0, 8, ..., K-8,
// loading each weight / activation float from global memory inside the dependent fmaf chain (256 steps at K = 2048), then thread 0 does hsum8.
// k_mv_f_l: 256 threads = 4 waves = 4 rows per block. The block stages x (8 KB) and each wave its row (8 KB) in LDS with coalesced float4 loads,
// then lanes 0..7 of each wave run the SAME chain (same operands, same order) from LDS, and the same hsum8 -> bit-identical.
static int G_RTF1 = 0;
__global__ __launch_bounds__(256) void k_mv_f_l(const float *W, int N, int K, const float *x, float *out) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, tid = threadIdx.x; int n = blockIdx.x * 4 + wv; const bool ok = n < N; if (!ok) n = N - 1;
    __shared__ float4 XS4[512]; __shared__ float4 WS4[4][512]; __shared__ float S[4][8];
    const float4 *x4 = (const float4 *)x, *w4 = (const float4 *)(W + (size_t)n * K); const int K4 = K >> 2;
    for (int i = tid; i < K4; i += 256) XS4[i] = x4[i];
    for (int i = lane; i < K4; i += 64) WS4[wv][i] = w4[i];
    __syncthreads();
    const float *XS = (const float *)XS4, *WS = (const float *)WS4[wv];
    if (lane < 8) { float a = 0; for (int i = 0; i < K; i += 8) a = fmaf(WS[i + lane], XS[i + lane], a); S[wv][lane] = a; }
    __syncthreads();
    if (lane == 0 && ok) out[n] = hsum8(S[wv]);
}

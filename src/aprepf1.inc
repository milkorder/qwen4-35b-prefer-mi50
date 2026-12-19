// aprepf1.inc - speed session 35 (2026-12-16): decode (n == 1) BF16 matvecs in glin, env APREPF1=1.
// Users with K = 2048: attention prep's indexer.k_proj (2048 -> 128) and indexer.q_proj (2048 -> 512) in every attention layer
// (and any other decode BF16 glin with K = 2048, e.g. layer 1's PLE projections if their K is 2048).
// glin -> k_mv_f(bf = 1): one 64-thread block per row, 8 lanes work; lane l: a = fmaf(bf16(w[i+l]), bf16r(x[i+l]), a), i = 0, 8, ..., K-8,
// both loaded from global memory inside the 256-step dependent chain; thread 0 does hsum8.
// k_mv_bf16_l: 4 rows per 256-thread block; the row (uint16, 4 KB per wave) and bf16r(x) (8 KB per block) staged in LDS with 16-byte loads;
// lanes 0..7 run the same chain from LDS (same operands: bf16r is a pure per-element function), same hsum8 -> bit-identical.
static int G_APREPF1 = 0;
__global__ __launch_bounds__(256) void k_mv_bf16_l(const uint16_t *W, int N, int K, const float *x, float *out) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, tid = threadIdx.x; int n = blockIdx.x * 4 + wv; const bool ok = n < N; if (!ok) n = N - 1;
    __shared__ float XS[2048]; __shared__ uint4 WS4[4][256]; __shared__ float S[4][8];
    const float4 *x4 = (const float4 *)x; const uint4 *w4 = (const uint4 *)(W + (size_t)n * K);
    for (int i = tid; i < (K >> 2); i += 256) { const float4 v = x4[i]; XS[4 * i] = bf16r(v.x); XS[4 * i + 1] = bf16r(v.y); XS[4 * i + 2] = bf16r(v.z); XS[4 * i + 3] = bf16r(v.w); }
    for (int i = lane; i < (K >> 3); i += 64) WS4[wv][i] = w4[i];
    __syncthreads();
    const uint16_t *WS = (const uint16_t *)WS4[wv];
    if (lane < 8) { float a = 0; for (int i = 0; i < K; i += 8) { float w = __uint_as_float((unsigned)WS[i + lane] << 16); a = fmaf(w, XS[i + lane], a); } S[wv][lane] = a; }
    __syncthreads();
    if (lane == 0 && ok) out[n] = hsum8(S[wv]);
}

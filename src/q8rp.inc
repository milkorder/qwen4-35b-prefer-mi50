// q8rp.inc - speed session 41 (2026-12-16): load-time Q8_0 weight repack, env Q8RP=1 (read at the first getW).
// GGUF Q8_0 rows are 34-byte blocks (fp16 d + 32 int8 qs): the qs start 2-byte aligned, so every dword is two 16-bit loads.
// Q8RP=1: every Q8_0 tensor is repacked on the host before upload into two planes of the SAME total size (zero extra VRAM):
//   qs plane: N * K int8 (row n block b at n*K + b*32, 32-byte aligned), then d plane: N * K/32 fp16 (index n*nb + b).
// Every Q8_0 consumer then uses the plane kernels below (generated from k_mm_q8_0 / k_mv_q8_0f with only the weight loads changed;
// same bytes, same d values, same sdot4 / fmaf / hsum8 order -> bit-identical):
//   prefill glin_b -> k_mm_q8_0_rp (two 16-byte qs loads per block), decode glin / head / hc_fast1 hcf_mv -> k_mv_q8_0_rp (coalesced dword qs).
// Repacked tensors refuse slot / ids matvecs and the session-26/29/32/40 variants (Q8F, HCDF, MINF, MVQ8F) - they are never used with Q8RP.
static int G_Q8RP = -1;
static bool q8rp_on() { if (G_Q8RP < 0) G_Q8RP = getenv("Q8RP") ? atoi(getenv("Q8RP")) : 0; return G_Q8RP == 1; }
__global__ __launch_bounds__(256) void k_mm_q8_0_rp(const uint8_t *W, size_t rb, int N, int K, const uint16_t *yd, const int8_t *yq, int T, float *out) {
    const int n0 = blockIdx.x * 64, t0 = blockIdx.y * 16, tid = threadIdx.x, r = tid & 63, tg = tid >> 6, nb = K / 32;
    __shared__ int Wq[64][33]; __shared__ float Wd[64][4]; __shared__ int Xq[16][33]; __shared__ float Xd[16][4];
    float acc[4][8]; for (int j = 0; j < 4; j++) for (int l = 0; l < 8; l++) acc[j][l] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
        { const int lr = tid >> 2, bb = tid & 3, n = n0 + lr, b = b0 + bb;
          if (n < N && b < nb) { Wd[lr][bb] = h2f(((const uint16_t *)(W + (size_t)N * K))[(size_t)n * nb + b]);   // Q8RP: d plane after the qs plane
              const uint4 *q4 = (const uint4 *)(W + (size_t)n * K + (size_t)b * 32); const uint4 qa = q4[0], qc = q4[1];   // Q8RP: 32-byte aligned qs, two 16-byte loads
              Wq[lr][bb * 8 + 0] = (int)qa.x; Wq[lr][bb * 8 + 1] = (int)qa.y; Wq[lr][bb * 8 + 2] = (int)qa.z; Wq[lr][bb * 8 + 3] = (int)qa.w;
              Wq[lr][bb * 8 + 4] = (int)qc.x; Wq[lr][bb * 8 + 5] = (int)qc.y; Wq[lr][bb * 8 + 6] = (int)qc.z; Wq[lr][bb * 8 + 7] = (int)qc.w; }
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
__global__ __launch_bounds__(256) void k_mv_q8_0_rp(const uint8_t *W, size_t rb, size_t estride, int N, int K, const uint16_t *yd, const int8_t *yq, int xs, const int *ids, float *out) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, s = blockIdx.y; int n = blockIdx.x * 4 + wv; const bool ok = n < N; if (!ok) n = N - 1;
    const int *qr = (const int *)(W + (size_t)n * K); const uint16_t *dr = (const uint16_t *)(W + (size_t)N * K) + (size_t)n * (K / 32);   // Q8RP planes (no slots / ids)
    yd += (size_t)s * (xs / 32); yq += (size_t)s * xs; const int nb = K / 32;
    __shared__ int S[4][64 * 8]; __shared__ float D[4][64]; __shared__ float A[4][8];   // chunks of 64 blocks keep LDS at ~9 KB per block (occupancy)
    float acc = 0;
    for (int b0 = 0; b0 < nb; b0 += 64) { const int cb = min(64, nb - b0);
        for (int t = lane; t < cb * 8; t += 64) { const int b = b0 + (t >> 3), l = t & 7;
            S[wv][t] = __builtin_amdgcn_sdot4(qr[b * 8 + l], *(const int *)(yq + b * 32 + 4 * l), 0, false); }
        if (lane < cb) D[wv][lane] = h2f(dr[b0 + lane]) * h2f(yd[b0 + lane]);
        __syncthreads();
        if (lane < 8) for (int b = 0; b < cb; b++) acc = fmaf(D[wv][b], (float)S[wv][b * 8 + lane], acc);
        __syncthreads(); }
    if (lane < 8) A[wv][lane] = acc;
    __syncthreads();
    if (lane == 0 && ok) out[(size_t)s * N + n] = hsum8(A[wv]);
}

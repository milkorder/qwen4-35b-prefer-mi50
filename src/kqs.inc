// kqs.inc - speed session 95 (2026-12-17): env KQS=1 (needs ATTSF=3 path conditions). Prefill KQ scores only for KEPT keys.
// k_att_scores_q4 (attsf3.inc, S80) computes the 256-dim dot product for EVERY key c < N of every token, but the only prefill reader of SV
// (k_att_chunk_s / k_att_chunk_g) loads sv[] only where keep[c] != 0 (keep = recent tail + selected 4-cell pools, written by k_topk_fb before
// this kernel). At 4k, tokens past ~2k context keep about 2k cells, so roughly a quarter of the dot products are never read.
// k_att_scores_k4: one block per (256-key range, 4-head group, token). The range's kept keys are compacted with __ballot + popcount (ascending c);
// then groups of 64 kept keys run k_att_scores_q4's exact per-key body (4 lanes per key, same Q in LDS, same fmaf chain, same 2 shuffle adds,
// same rr / scale / + 0.0f) -> every kept score is bit-identical; non-kept SV entries are not written (never read).
// Lanes past the last kept key compute on a valid kept row and store nothing (shuffles need all 4 lanes). Grid (ceil(N / 256), A_NH / 4, tb).
static int G_KQS = 0;
__global__ __launch_bounds__(256) void k_att_scores_k4(const float *QN, const uint16_t *kc, int pos0, int h0, float kq_scale, float *SV, size_t svs, const uint8_t *KEEP, int keeps) {
    const int t = blockIdx.z, N = pos0 + t + 1, cb = blockIdx.x * 256; if (cb >= N) return;
    const int tid = threadIdx.x, j = tid & 3, hl0 = blockIdx.y * 4, hd0 = h0 + hl0, kvh = hd0 / 8, lane = tid & 63, w = tid >> 6;
    __shared__ float Q[4 * 256]; __shared__ int KC[256]; __shared__ int WN[4];
    const float *q = QN + (size_t)t * 4096 + (size_t)hd0 * 256;
    for (int i = tid; i < 4 * 256; i += 256) Q[i] = q[i];
    const int cm = cb + tid; const bool kp = cm < N && KEEP[(size_t)t * keeps + cm];
    const unsigned long long bm = __ballot(kp); const int pre = __popcll(bm & ((1ull << lane) - 1ull));
    if (lane == 0) WN[w] = __popcll(bm);
    __syncthreads();
    int base = 0, nk = 0;
#pragma unroll
    for (int ww = 0; ww < 4; ww++) { const int cn = WN[ww]; if (ww < w) base += cn; nk += cn; }
    if (kp) KC[base + pre] = cm;
    __syncthreads();
    if (nk == 0) return;
    float *svt = SV + (size_t)t * svs;
    for (int g = 0; g < nk; g += 64) {
        const int ki = g + (tid >> 2); const bool valid = ki < nk; const int c = KC[valid ? ki : nk - 1];
        const uint16_t *kr = kc + (size_t)c * 512 + kvh * 256 + 8 * j;
        float a[4][8];
#pragma unroll
        for (int hh = 0; hh < 4; hh++)
#pragma unroll
            for (int l = 0; l < 8; l++) a[hh][l] = 0.f;
#pragma unroll 2
        for (int b = 0; b < 256; b += 32) { const uint4 kv = *(const uint4 *)(kr + b);
#pragma unroll
            for (int l = 0; l < 8; l++) { const float kf = h2f(u4h(kv, l));
#pragma unroll
                for (int hh = 0; hh < 4; hh++) a[hh][l] = fmaf(kf, Q[hh * 256 + b + 8 * j + l], a[hh][l]); } }
        float acc[4][8];
#pragma unroll
        for (int hh = 0; hh < 4; hh++)
#pragma unroll
            for (int l = 0; l < 8; l++) { const float p = a[hh][l] + __shfl_xor(a[hh][l], 1, 64); acc[hh][l] = p + __shfl_xor(p, 2, 64); }
        if (valid) {
#pragma unroll
            for (int hh = 0; hh < 4; hh++) {
                if (hh != j) continue;
                float rr[4];
#pragma unroll
                for (int jj = 0; jj < 4; jj++) rr[jj] = acc[hh][jj] + acc[hh][4 + jj];
                rr[0] += rr[2]; rr[1] += rr[3];
                float s = (rr[0] + rr[1]) * kq_scale; s += 0.0f; svt[(size_t)(hl0 + hh) * N + c] = s;
            }
        }
    }
}

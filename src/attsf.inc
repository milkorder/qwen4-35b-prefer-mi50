// attsf.inc - 2026-12-16 session 19: faster prefill attention score kernels, env ATTSF (n > 1 only): 1 = 4 heads per thread in KQ scores, 2 = 2 heads.
// Old k_att_scores_b: one thread per (head, cell); each thread reads its 512-byte K row one half at a time and its query from global memory,
// and the same K row is read again by each of the 8 heads that share the KV head. Old k_idx_score_b: one thread per pooled key, reading the
// 128-half key 4 times (once per indexer head) one half at a time, query from global memory.
// New: query vectors staged in LDS (broadcast reads); K / pooled-key rows read with 16-byte loads; KQ: one thread computes HP heads of the
// same KV head for its cell (K read once for HP heads); index: the key is loaded once into registers and used for all 4 heads.
// Bit-exact: per output the same 32 fmaf chains (same operands, same order) and the same final reduction as k_att_scores_b / vdot_f32h.
// Head range A_H0 / A_NH kept (needs A_H0 and A_NH divisible by HP, otherwise the old kernel runs).
static int G_ATTSF = 0;
__device__ __forceinline__ uint16_t u4h(const uint4 &v, int l) { const uint32_t w = l < 2 ? v.x : l < 4 ? v.y : l < 6 ? v.z : v.w; return (uint16_t)((l & 1) ? (w >> 16) : (w & 0xFFFFu)); }
template <int HP>
__global__ __launch_bounds__(256) void k_att_scores_t(const float *QN, const uint16_t *kc, int pos0, int h0, float kq_scale, float *SV, size_t svs) {
    const int t = blockIdx.z, N = pos0 + t + 1; if (blockIdx.x * 256 >= N) return;
    const int c = blockIdx.x * 256 + threadIdx.x, hl0 = blockIdx.y * HP, hd0 = h0 + hl0, kvh = hd0 / 8;
    __shared__ float Q[HP * 256];
    const float *q = QN + (size_t)t * 4096 + (size_t)hd0 * 256;
    for (int i = threadIdx.x; i < HP * 256; i += 256) Q[i] = q[i];
    __syncthreads();
    if (c >= N) return;
    const uint16_t *kr = kc + (size_t)c * 512 + kvh * 256;
    float a[HP][4][8];
#pragma unroll
    for (int hh = 0; hh < HP; hh++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int l = 0; l < 8; l++) a[hh][j][l] = 0.f;
    for (int b = 0; b < 256; b += 32) {
#pragma unroll
        for (int j = 0; j < 4; j++) { const uint4 kv = *(const uint4 *)(kr + b + 8 * j);
#pragma unroll
            for (int l = 0; l < 8; l++) { const float kf = h2f(u4h(kv, l));
#pragma unroll
                for (int hh = 0; hh < HP; hh++) a[hh][j][l] = fmaf(kf, Q[hh * 256 + b + 8 * j + l], a[hh][j][l]); } } }
#pragma unroll
    for (int hh = 0; hh < HP; hh++) {
        float acc[8];
#pragma unroll
        for (int l = 0; l < 8; l++) acc[l] = (a[hh][0][l] + a[hh][1][l]) + (a[hh][2][l] + a[hh][3][l]);
        float rr[4];
#pragma unroll
        for (int j = 0; j < 4; j++) rr[j] = acc[j] + acc[4 + j];
        rr[0] += rr[2]; rr[1] += rr[3];
        float s = (rr[0] + rr[1]) * kq_scale; s += 0.0f; SV[(size_t)t * svs + (size_t)(hl0 + hh) * N + c] = s;
    }
}
__global__ __launch_bounds__(256) void k_idx_score_t(const float *IQ, const uint16_t *ipk, int pos0, float wgt, float *SC, size_t scs, int mut) {
    const int t = blockIdx.y; const APar a = apar(pos0 + t, mut); if (blockIdx.x * 256 >= a.npp) return;
    const int pp = blockIdx.x * 256 + threadIdx.x;
    __shared__ float Q[512]; const float *iq = IQ + (size_t)t * 512;
    for (int i = threadIdx.x; i < 512; i += 256) Q[i] = iq[i];
    __syncthreads();
    if (pp >= a.npp) return; float *score = SC + (size_t)t * scs;
    if (pp >= a.n_pool) { score[pp] = -INFINITY; return; }
    const uint4 *kr4 = (const uint4 *)(ipk + (size_t)pp * 128);
    uint4 K[16];
#pragma unroll
    for (int i = 0; i < 16; i++) K[i] = kr4[i];
    float s = 0.0f;
    for (int h = 0; h < 4; h++) {
        float sa[4][8];
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int l = 0; l < 8; l++) sa[j][l] = 0.f;
#pragma unroll
        for (int i = 0; i < 128; i += 32)
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
                for (int l = 0; l < 8; l++) { const int e = i + j * 8 + l; sa[j][l] = fmaf(Q[h * 128 + e], h2f(u4h(K[e >> 3], e & 7)), sa[j][l]); }
#pragma unroll
        for (int l = 0; l < 8; l++) { sa[0][l] += sa[2][l]; sa[1][l] += sa[3][l]; }
#pragma unroll
        for (int l = 0; l < 8; l++) sa[0][l] += sa[1][l];
        float t0[4];
#pragma unroll
        for (int j = 0; j < 4; j++) t0[j] = sa[0][j] + sa[0][4 + j];
        const float qk = (t0[0] + t0[1]) + (t0[2] + t0[3]);
        const float rl = mut == 5 ? qk : (qk > 0.0f ? qk : 0.0f); s = fmaf(rl, wgt, s);
    }
    score[pp] = s + 0.0f;
}

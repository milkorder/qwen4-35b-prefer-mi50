// idxf.inc - speed session 21 (2026-12-16): QSA index scores in batched prefill, env IDXF=1 (0 = ATTSF / old kernels).
// k_idx_score_t (ATTSF=1) uses 256 VGPRs (occupancy 1) and converts every f16 key value once per index head (4 x 128 cvts per key).
// k_idx_score_f: heads in two passes of 2; per 32-value block the key is converted once per pass (2 x instead of 4 x), j/l chains and the
// final reduction are the same expressions in the same order as vdot_f32h / k_idx_score_t; s = fmaf(rl, wgt, s) over heads 0..3 in order.
// h-pair loop kept rolled and __launch_bounds__(256, 2) -> <= 128 VGPRs (2 waves / SIMD).
static int G_IDXF = 0;
__global__ __launch_bounds__(256, 2) void k_idx_score_f(const float *IQ, const uint16_t *ipk, int pos0, float wgt, float *SC, size_t scs, int mut) {
    const int t = blockIdx.y; const APar a = apar(pos0 + t, mut); if (blockIdx.x * 256 >= a.npp) return;
    const int pp = blockIdx.x * 256 + threadIdx.x;
    __shared__ float Q[512]; const float *iq = IQ + (size_t)t * 512;
    for (int i = threadIdx.x; i < 512; i += 256) Q[i] = iq[i];
    __syncthreads();
    if (pp >= a.npp) return; float *score = SC + (size_t)t * scs;
    if (pp >= a.n_pool) { score[pp] = -INFINITY; return; }
    const uint4 *kr4 = (const uint4 *)(ipk + (size_t)pp * 128);
    float s = 0.0f;
#pragma unroll 1
    for (int hp = 0; hp < 4; hp += 2) {
        float sa[2][4][8];
#pragma unroll
        for (int hh = 0; hh < 2; hh++)
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
                for (int l = 0; l < 8; l++) sa[hh][j][l] = 0.f;
#pragma unroll 1
        for (int i = 0; i < 128; i += 32) {   // rolled: unrolled, the hoisted loads spilled 107 registers
            float kf[32];
#pragma unroll
            for (int j = 0; j < 4; j++) { const uint4 kv = kr4[(i >> 3) + j];
#pragma unroll
                for (int l = 0; l < 8; l++) kf[j * 8 + l] = h2f(u4h(kv, l)); }
#pragma unroll
            for (int hh = 0; hh < 2; hh++)
#pragma unroll
                for (int j = 0; j < 4; j++)
#pragma unroll
                    for (int l = 0; l < 8; l++) sa[hh][j][l] = fmaf(Q[(hp + hh) * 128 + i + j * 8 + l], kf[j * 8 + l], sa[hh][j][l]);
        }
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
#pragma unroll
            for (int l = 0; l < 8; l++) { sa[hh][0][l] += sa[hh][2][l]; sa[hh][1][l] += sa[hh][3][l]; }
#pragma unroll
            for (int l = 0; l < 8; l++) sa[hh][0][l] += sa[hh][1][l];
            float t0[4];
#pragma unroll
            for (int j = 0; j < 4; j++) t0[j] = sa[hh][0][j] + sa[hh][0][4 + j];
            const float qk = (t0[0] + t0[1]) + (t0[2] + t0[3]);
            const float rl = mut == 5 ? qk : (qk > 0.0f ? qk : 0.0f); s = fmaf(rl, wgt, s);
        }
    }
    score[pp] = s + 0.0f;
}

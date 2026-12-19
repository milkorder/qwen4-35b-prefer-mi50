// kqs2.inc - speed session 124 (2026-12-17): env KQS=2 (needs ATTSF=3 path conditions, A_H0 % 8 == 0, A_NH % 8 == 0).
// k_att_scores_k8 = k_att_scores_k4 (kqs.inc, S95) upgraded from 4 heads/block to all 8 query heads that share each KV head
// (kvh = hd0 / 8), cutting kc (K-cache) and KEEP global/L2 reads in HALF (50% less memory traffic).
//  - Q[8 * 256] (8,192 B) + KC[256] (1,024 B) + WN[4] (16 B) = 9,232 B LDS (7 blocks/CU).
//  - Exact same 4-lanes/key layout, uint4 K loads, fmaf chain (b = 0..255 step 32), 2 xor shuffles, rr reduction, kq_scale, +0.0f.
//  - Reduces & stores one head hh at a time (in-place, no acc[8][8] array) to minimize VGPR pressure (0 spills).
//  - Grid (ceil(Nmax / 256), A_NH / 8, tb). Honours A_H0 / A_NH -> bit-identical to k_att_scores_k4.
__global__ __launch_bounds__(256, 2) void k_att_scores_k8(
        const float *__restrict__ QN, const uint16_t *__restrict__ kc, int pos0, int h0,
        float kq_scale, float *__restrict__ SV, size_t svs, const uint8_t *__restrict__ KEEP, int keeps) {
    const int t = blockIdx.z, N = pos0 + t + 1, cb = blockIdx.x * 256;
    if (cb >= N) return;
    const int tid = threadIdx.x, j = tid & 3, hl0 = blockIdx.y * 8, hd0 = h0 + hl0, kvh = hd0 / 8, lane = tid & 63, w = tid >> 6;
    __shared__ float Q[8 * 256];
    __shared__ int KC[256];
    __shared__ int WN[4];

    const float *__restrict__ q = QN + (size_t)t * 4096 + (size_t)hd0 * 256;
#pragma unroll
    for (int i = 0; i < 8; i++) Q[i * 256 + tid] = q[i * 256 + tid];

    const int cm = cb + tid;
    const bool kp = cm < N && KEEP[(size_t)t * keeps + cm];
    const unsigned long long bm = __ballot(kp);
    const int pre = __popcll(bm & ((1ull << lane) - 1ull));
    if (lane == 0) WN[w] = __popcll(bm);
    __syncthreads();

    int base = 0, nk = 0;
#pragma unroll
    for (int ww = 0; ww < 4; ww++) { const int cn = WN[ww]; if (ww < w) base += cn; nk += cn; }
    if (kp) KC[base + pre] = cm;
    __syncthreads();
    if (nk == 0) return;

    float *__restrict__ svt = SV + (size_t)t * svs;
    for (int g = 0; g < nk; g += 64) {
        const int ki = g + (tid >> 2);
        const bool valid = ki < nk;
        const int c = KC[valid ? ki : nk - 1];
        const uint16_t *__restrict__ kr = kc + (size_t)c * 512 + kvh * 256 + 8 * j;

        float a[8][8];
#pragma unroll
        for (int hh = 0; hh < 8; hh++)
#pragma unroll
            for (int l = 0; l < 8; l++) a[hh][l] = 0.f;

#pragma unroll 1
        for (int b = 0; b < 256; b += 32) {
            const uint4 kv = *(const uint4 *)(kr + b);
#pragma unroll
            for (int l = 0; l < 8; l++) {
                const float kf = h2f(u4h(kv, l));
#pragma unroll
                for (int hh = 0; hh < 8; hh++) a[hh][l] = fmaf(kf, Q[hh * 256 + b + 8 * j + l], a[hh][l]);
            }
        }

        // Reduce and store one head at a time (in-place -> no acc[8][8] VGPR bloat)
#pragma unroll
        for (int hh = 0; hh < 8; hh++) {
            float acc[8];
#pragma unroll
            for (int l = 0; l < 8; l++) {
                const float p = a[hh][l] + __shfl_xor(a[hh][l], 1, 64);
                acc[l] = p + __shfl_xor(p, 2, 64);
            }
            if (valid && (hh & 3) == j) {
                float rr[4];
#pragma unroll
                for (int jj = 0; jj < 4; jj++) rr[jj] = acc[jj] + acc[4 + jj];
                rr[0] += rr[2]; rr[1] += rr[3];
                float s = (rr[0] + rr[1]) * kq_scale; s += 0.0f;
                svt[(size_t)(hl0 + hh) * N + c] = s;
            }
        }
    }
}

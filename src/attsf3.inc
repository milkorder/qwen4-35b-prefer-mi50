// attsf3.inc - speed session 80 (2026-12-17): prefill KQ scores with 4 threads per key, env ATTSF=3 (n > 1 only).
// k_att_scores_t<4> (attsf.inc): thread = 1 key x 4 heads, 128 float accumulators a[hh][j][l] (j = which 8-dim slice of each 32-dim step)
// -> 253 VGPRs, 1 wave per SIMD. k_att_scores_q4: 64 keys x 4 lanes per block (lane j = tid & 3 owns a[hh][j][0..7] for the 4 heads:
// 32 accumulators), each lane loads only its 16-byte slice b + 8j of every 32-dim step, same Q values, same fmaf chain per accumulator
// (b = 0, 32, ..., 224 in order). Then acc[l] = (a0 + a1) + (a2 + a3) with two __shfl_xor steps (xor 1: a0+a1 / a2+a3; xor 2: the sum of the
// two pairs; float + is commutative, so a1 + a0 == a0 + a1 bit for bit), and lane j finishes head j with the same rr / scale / + 0.0f code
// -> every score is bit-identical. Out-of-range keys (c >= N) compute on a clamped row and store nothing (shuffles need all 4 lanes).
// Grid (ceil(N / 64), A_NH / 4, tb); needs A_H0 % 4 == 0 and A_NH % 4 == 0 (same as ATTSF=1).
__global__ __launch_bounds__(256) void k_att_scores_q4(const float *QN, const uint16_t *kc, int pos0, int h0, float kq_scale, float *SV, size_t svs) {
    const int t = blockIdx.z, N = pos0 + t + 1; if (blockIdx.x * 64 >= N) return;
    const int j = threadIdx.x & 3, c = blockIdx.x * 64 + (threadIdx.x >> 2), hl0 = blockIdx.y * 4, hd0 = h0 + hl0, kvh = hd0 / 8;
    __shared__ float Q[4 * 256];
    const float *q = QN + (size_t)t * 4096 + (size_t)hd0 * 256;
    for (int i = threadIdx.x; i < 4 * 256; i += 256) Q[i] = q[i];
    __syncthreads();
    const uint16_t *kr = kc + (size_t)min(c, N - 1) * 512 + kvh * 256 + 8 * j;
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
    if (c >= N) return;
#pragma unroll
    for (int hh = 0; hh < 4; hh++) {
        if (hh != j) continue;
        float rr[4];
#pragma unroll
        for (int jj = 0; jj < 4; jj++) rr[jj] = acc[hh][jj] + acc[hh][4 + jj];
        rr[0] += rr[2]; rr[1] += rr[3];
        float s = (rr[0] + rr[1]) * kq_scale; s += 0.0f; SV[(size_t)t * svs + (size_t)(hl0 + hh) * N + c] = s;
    }
}

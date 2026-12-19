// mvf.inc - 2026-12-16 session 13: faster single-token matvecs, env MVF (bit mask): 1 = Q6_K (lm head, K == 2048), 2 = Q8_0 (dense projections, hc mixes, shared expert).
// Why the old kernels are slow: one 64-thread block per output row, byte-at-a-time loads and branchy per-element 6-bit unpacking (q6k: 32 elements x ~4 byte loads
// per thread, LDS atomics), and the final float chain reading scales from global memory one by one.
// Bit-exactness: integer partial sums are exact whatever the order (sdot4 = the same 4 products summed in int32; per-superblock int sums cannot overflow int32);
// every float operation (d products, the fmaf chains in block order, hsum8) is the same expression in the same order as k_mv_q8_0 / k_mv_q6k.
// Layout: 4 rows per 256-thread block (one wavefront per row), dword-sized loads (2-byte aligned rows -> two 16-bit loads), d products staged in LDS.
static int G_MVF = 0;
__device__ __forceinline__ uint32_t ld4a2(const uint8_t *p) { const uint16_t *q = (const uint16_t *)p; return (uint32_t)q[0] | ((uint32_t)q[1] << 16); }
__global__ __launch_bounds__(256) void k_mv_q8_0f(const uint8_t *W, size_t rb, size_t estride, int N, int K, const uint16_t *yd, const int8_t *yq, int xs, const int *ids, float *out) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, s = blockIdx.y; int n = blockIdx.x * 4 + wv; const bool ok = n < N; if (!ok) n = N - 1;
    int e = ids ? ids[s] : 0; const uint8_t *row = W + (size_t)e * estride + (size_t)n * rb;
    yd += (size_t)s * (xs / 32); yq += (size_t)s * xs; const int nb = K / 32;
    __shared__ int S[4][64 * 8]; __shared__ float D[4][64]; __shared__ float A[4][8];   // chunks of 64 blocks keep LDS at ~9 KB per block (occupancy)
    float acc = 0;
    for (int b0 = 0; b0 < nb; b0 += 64) { const int cb = min(64, nb - b0);
        for (int t = lane; t < cb * 8; t += 64) { const int b = b0 + (t >> 3), l = t & 7;
            S[wv][t] = __builtin_amdgcn_sdot4((int)ld4a2(row + b * 34 + 2 + 4 * l), *(const int *)(yq + b * 32 + 4 * l), 0, false); }
        if (lane < cb) D[wv][lane] = h2f(rd16(row + (b0 + lane) * 34)) * h2f(yd[b0 + lane]);
        __syncthreads();
        if (lane < 8) for (int b = 0; b < cb; b++) acc = fmaf(D[wv][b], (float)S[wv][b * 8 + lane], acc);
        __syncthreads(); }
    if (lane < 8) A[wv][lane] = acc;
    __syncthreads();
    if (lane == 0 && ok) out[(size_t)s * N + n] = hsum8(A[wv]);
}
__global__ __launch_bounds__(256) void k_mv_q6kf(const uint8_t *W, size_t rb, size_t estride, int N, int K, const float *yd, const int8_t *yq, int xs, const int *ids, float *out) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, s = blockIdx.y; int n = blockIdx.x * 4 + wv; const bool ok = n < N; if (!ok) n = N - 1;
    int e = ids ? ids[s] : 0; const uint8_t *row = W + (size_t)e * estride + (size_t)n * rb;
    yd += (size_t)s * (xs / 256); yq += (size_t)s * xs;   // K == 2048: 8 superblocks, 16 tasks of 16 elements each
    int v[2];
    for (int k = 0; k < 2; k++) { const int t = lane + 64 * k, i = t >> 4, sub = t & 15, h = sub >> 3, l0 = 4 * (sub & 7);
        const uint8_t *xb = row + i * 210; const uint8_t *QL = xb + 64 * h, *QH = xb + 128 + 32 * h; const int8_t *SC = (const int8_t *)(xb + 192) + 8 * h;
        const uint32_t qa = ld4a2(QL + l0), qb = ld4a2(QL + 32 + l0), qh = ld4a2(QH + l0);
        uint32_t q[4]; q[0] = (qa & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4); q[1] = (qb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4);
        q[2] = ((qa >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4); q[3] = ((qb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);
        const int8_t *q8 = yq + i * 256 + 128 * h + l0; const int is = l0 >> 4; int acc = 0;
        for (int qu = 0; qu < 4; qu++) { const int x = *(const int *)(q8 + 32 * qu);
            acc += (int)SC[is + 2 * qu] * (__builtin_amdgcn_sdot4((int)q[qu], x, 0, false) - 32 * __builtin_amdgcn_sdot4(0x01010101, x, 0, false)); }
        v[k] = acc; }
    for (int m = 1; m < 16; m <<= 1) { v[0] += __shfl_xor(v[0], m); v[1] += __shfl_xor(v[1], m); }
    int IS[8]; for (int i = 0; i < 4; i++) { IS[i] = __shfl(v[0], 16 * i); IS[4 + i] = __shfl(v[1], 16 * i); }
    if (lane == 0 && ok) { float acc = 0; for (int i = 0; i < 8; i++) acc = fmaf(yd[i] * h2f(rd16(row + i * 210 + 208)), (float)IS[i], acc); out[(size_t)s * N + n] = acc; }
}

// headw.inc - speed session 98 (2026-12-17): env HEADW=1. Decode Q6_K matvec with K = 2048 (the LM head output.weight, 248k rows x 1,680 B
// = 417 MB per token; PROF ~0.96 ms/token ~ 430 GB/s) with each wave's whole weight row loaded as 16-byte vectors into LDS.
// k_mv_q6kf (mvf.inc) reads the row in place: per lane 6 dword loads at 2-byte-aligned offsets (superblocks are 210 B), 8 int8 scale loads,
// 8 activation dword loads, and lane 0 issues 8 more 2-byte loads for the superblock d values AFTER the shuffle reduction.
// k_mv_q6kw: the row (n * 1680 B, 16-byte aligned when W is) is copied with 105 dwordx4 loads per wave (2 per lane) into LDS, the block's
// 2 KB q8_K activation with one 8-byte load per thread; then every lane runs k_mv_q6kf's exact integer expression on LDS bytes (same q unpack,
// same sdot4 terms, same SC * (dot - 32 * dot1) adds in the same qu order, same 16-lane shuffle sum), and lane 0 the same fmaf chain
// acc = fmaf(yd[i] * h2f(d_i), (float)IS[i], acc) for i = 0..7 -> bit-identical. Grid (ceil(N / 4), nslot) as k_mv_q6kf; host checks 16-byte alignment.
static int G_HEADW = 0;
__device__ __forceinline__ uint32_t lds_u32a2(const uint8_t *p) { const uint16_t *h = (const uint16_t *)p; return (uint32_t)h[0] | ((uint32_t)h[1] << 16); }
__global__ __launch_bounds__(256) void k_mv_q6kw(const uint8_t *W, size_t rb, size_t estride, int N, int K, const float *yd, const int8_t *yq, int xs, const int *ids, float *out) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, s = blockIdx.y; int n = blockIdx.x * 4 + wv; const bool ok = n < N; if (!ok) n = N - 1;
    int e = ids ? ids[s] : 0; const uint8_t *row = W + (size_t)e * estride + (size_t)n * rb;
    yd += (size_t)s * (xs / 256); yq += (size_t)s * xs;
    __shared__ uint4 RW[4][106]; __shared__ uint2 XL[256];
    { const uint4 *r4 = (const uint4 *)row; RW[wv][lane] = r4[lane]; if (lane < 41) RW[wv][64 + lane] = r4[64 + lane];
      XL[threadIdx.x] = ((const uint2 *)yq)[threadIdx.x]; }
    __syncthreads();
    const uint8_t *rl = (const uint8_t *)&RW[wv][0]; const int8_t *xl = (const int8_t *)&XL[0];
    int v[2];
    for (int k = 0; k < 2; k++) { const int t = lane + 64 * k, i = t >> 4, sub = t & 15, h = sub >> 3, l0 = 4 * (sub & 7);
        const uint8_t *xb = rl + i * 210; const uint8_t *QL = xb + 64 * h, *QH = xb + 128 + 32 * h; const int8_t *SC = (const int8_t *)(xb + 192) + 8 * h;
        const uint32_t qa = lds_u32a2(QL + l0), qb = lds_u32a2(QL + 32 + l0), qh = lds_u32a2(QH + l0);
        uint32_t q[4]; q[0] = (qa & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4); q[1] = (qb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4);
        q[2] = ((qa >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4); q[3] = ((qb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);
        const int8_t *q8 = xl + i * 256 + 128 * h + l0; const int is = l0 >> 4; int acc = 0;
        for (int qu = 0; qu < 4; qu++) { const int x = *(const int *)(q8 + 32 * qu);
            acc += (int)SC[is + 2 * qu] * (__builtin_amdgcn_sdot4((int)q[qu], x, 0, false) - 32 * __builtin_amdgcn_sdot4(0x01010101, x, 0, false)); }
        v[k] = acc; }
    for (int m = 1; m < 16; m <<= 1) { v[0] += __shfl_xor(v[0], m); v[1] += __shfl_xor(v[1], m); }
    int IS[8]; for (int i = 0; i < 4; i++) { IS[i] = __shfl(v[0], 16 * i); IS[4 + i] = __shfl(v[1], 16 * i); }
    if (lane == 0 && ok) { float acc = 0; for (int i = 0; i < 8; i++) acc = fmaf(yd[i] * h2f(*(const uint16_t *)(rl + i * 210 + 208)), (float)IS[i], acc); out[(size_t)s * N + n] = acc; }
}

// ---- speed session 100 (2026-12-17): env HEADW=2. k_mv_q6kb = k_mv_q6kf (mvf.inc) with the 6-bit offset taken from the q8_K block sums
// (ACT_BS, written by k_quant_q8_K as the exact int sum of the same 16 int8 values) instead of a second sdot4 per word. Per superblock i,
// k_mv_q6kf's IS_i = sum over its 16 lanes of sum_qu sc_g * (sdot4(q, x) - 32 * sdot4(0x01010101, x)); the 16 lanes x 4 words cover each
// 16-value scale group g exactly once, so IS_i = sum_lanes sum_qu sc_g * sdot4(q, x) - 32 * sum_g sc_g * bs_g. Lane sub (0..15) of the
// superblock subtracts 32 * sc_sub * bs_sub. Integer + and * are exact and associative (|IS| far below 2^31), so every IS_i is the same
// integer -> same (float)IS_i, same fmaf chain by lane 0 -> bit-identical. No LDS; same grid, same direct global loads (+1 int8 + 1 int16).
__global__ __launch_bounds__(256) void k_mv_q6kb(const uint8_t *W, size_t rb, size_t estride, int N, int K, const float *yd, const int8_t *yq, const int16_t *ybs, int xs, const int *ids, float *out) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, s = blockIdx.y; int n = blockIdx.x * 4 + wv; const bool ok = n < N; if (!ok) n = N - 1;
    int e = ids ? ids[s] : 0; const uint8_t *row = W + (size_t)e * estride + (size_t)n * rb;
    yd += (size_t)s * (xs / 256); yq += (size_t)s * xs; ybs += (size_t)s * (xs / 16);
    int v[2];
    for (int k = 0; k < 2; k++) { const int t = lane + 64 * k, i = t >> 4, sub = t & 15, h = sub >> 3, l0 = 4 * (sub & 7);
        const uint8_t *xb = row + i * 210; const uint8_t *QL = xb + 64 * h, *QH = xb + 128 + 32 * h; const int8_t *SC = (const int8_t *)(xb + 192) + 8 * h;
        const uint32_t qa = ld4a2(QL + l0), qb = ld4a2(QL + 32 + l0), qh = ld4a2(QH + l0);
        uint32_t q[4]; q[0] = (qa & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4); q[1] = (qb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4);
        q[2] = ((qa >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4); q[3] = ((qb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);
        const int8_t *q8 = yq + i * 256 + 128 * h + l0; const int is = l0 >> 4; int acc = 0;
        for (int qu = 0; qu < 4; qu++) { const int x = *(const int *)(q8 + 32 * qu);
            acc += (int)SC[is + 2 * qu] * __builtin_amdgcn_sdot4((int)q[qu], x, 0, false); }
        acc -= 32 * ((int)((const int8_t *)(xb + 192))[sub] * (int)ybs[i * 16 + sub]);
        v[k] = acc; }
    for (int m = 1; m < 16; m <<= 1) { v[0] += __shfl_xor(v[0], m); v[1] += __shfl_xor(v[1], m); }
    int IS[8]; for (int i = 0; i < 4; i++) { IS[i] = __shfl(v[0], 16 * i); IS[4 + i] = __shfl(v[1], 16 * i); }
    if (lane == 0 && ok) { float acc = 0; for (int i = 0; i < 8; i++) acc = fmaf(yd[i] * h2f(rd16(row + i * 210 + 208)), (float)IS[i], acc); out[(size_t)s * N + n] = acc; }
}

// mvq8f.inc - speed session 40 (2026-12-16): decode (n == 1) Q8_0 matvec, env MVQ8F (1 = glin decode Q8_0 matvecs; 2 = also hc down/up in hc_fast1).
// k_mv_q8_0f (mvf.inc, MVF & 2): one wave per row, 4 rows per block; all 64 lanes compute the per-block sdot4 into LDS, 1 barrier, then only lanes
// 0..7 run the 8 fmaf chains reading LDS (64 serial steps at K = 2048), another barrier per 64-block chunk; 9.3 KB LDS -> occupancy 7.
// k_mv_q8_0g: same grid (one wave per row, 4 rows per block - no fewer blocks, unlike session 32's 8 rows per wave), no LDS, no barriers.
// Per group of 8 blocks: lane (bs = lane >> 3, l = lane & 7) computes s = sdot4(weight dword l of block g*8+bs, activation dword l) and
// D = h2f(weight d) * h2f(act d) (same expressions); lanes 0..7 then take block j = 0..7 of the group in order via __shfl and run
// acc = fmaf(D_j, (float)s_j, acc) - the same chain l, same block order; final hsum8 over the 8 chains -> bit-identical. Needs K % 256 == 0.
static int G_MVQ8F = 0;
__global__ __launch_bounds__(256) void k_mv_q8_0g(const uint8_t *W, size_t rb, int N, int K, const uint16_t *yd, const int8_t *yq, float *out) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, bs = lane >> 3, l = lane & 7;
    int n = blockIdx.x * 4 + wv; const bool ok = n < N; if (!ok) n = N - 1;
    const uint8_t *row = W + (size_t)n * rb; const int ng = K >> 8;
    float acc = 0;
#pragma unroll 4
    for (int g = 0; g < ng; g++) { const int b = g * 8 + bs;
        const int s = __builtin_amdgcn_sdot4((int)ld4a2(row + b * 34 + 2 + 4 * l), *(const int *)(yq + b * 32 + 4 * l), 0, false);
        const float D = h2f(rd16(row + b * 34)) * h2f(yd[b]);
#pragma unroll
        for (int j = 0; j < 8; j++) { const float Dj = __shfl(D, 8 * j); const int sj = __shfl(s, 8 * j + l); acc = fmaf(Dj, (float)sj, acc); } }
    float A[8];
#pragma unroll
    for (int k = 0; k < 8; k++) A[k] = __shfl(acc, k);
    if (lane == 0 && ok) out[n] = hsum8(A);
}

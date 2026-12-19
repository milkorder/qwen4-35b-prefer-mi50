// sdu.inc - speed session 113 (2026-12-17): env SDU=1. Decode Q8_0 matvec k_mv_q8_0f for K == 512 (ffn_down_shexp, 512 -> 2048, inside the
// shexp_gate_up_swiglu_down lap). MVU=1 (session 101) only covers K % 2048 == 0.
// k_mv_q8_0f with nb = 16: cb = 16, the inner loop "for (t = lane; t < 128; t += 64)" runs 2 iterations per lane, and because cb is a runtime
// value the compiler does not unroll it: each iteration loads 1 weight dword + 1 activation dword, waits (s_waitcnt vmcnt(0)), does the sdot4 and
// the LDS write -> 2 serial memory round trips per lane.
// k_mv_q8_0f_sd: same grid (ceil(N/4), nslot), 1 row per wave, same LDS layout; the 2 iterations are unrolled with both weight dwords and both
// activation dwords plus the scale loads issued before any sdot4. Same sdot4 operands -> same S[] values, same D = h2f(wd) * h2f(xd), same lanes
// 0..7 fmaf chain over b = 0..15 in order, same hsum8 -> bit-identical.
static int G_SDU = 0;
__global__ __launch_bounds__(256) void k_mv_q8_0f_sd(const uint8_t *W, size_t rb, size_t estride, int N, int K, const uint16_t *yd, const int8_t *yq, int xs, const int *ids, float *out) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, s = blockIdx.y; int n = blockIdx.x * 4 + wv; const bool ok = n < N; if (!ok) n = N - 1;
    int e = ids ? ids[s] : 0; const uint8_t *row = W + (size_t)e * estride + (size_t)n * rb;
    yd += (size_t)s * (xs / 32); yq += (size_t)s * xs;
    __shared__ int S[4][64 * 8]; __shared__ float D[4][64]; __shared__ float A[4][8];
    int qv[2], xv[2];
    #pragma unroll
    for (int k = 0; k < 2; k++) { const int t = lane + 64 * k, b = t >> 3, l = t & 7;
        qv[k] = (int)ld4a2(row + b * 34 + 2 + 4 * l); xv[k] = *(const int *)(yq + b * 32 + 4 * l); }
    const uint16_t wd = rd16(row + lane * 34), xd = yd[lane];
    #pragma unroll
    for (int k = 0; k < 2; k++) S[wv][lane + 64 * k] = __builtin_amdgcn_sdot4(qv[k], xv[k], 0, false);
    if (lane < 16) D[wv][lane] = h2f(wd) * h2f(xd);
    __syncthreads();
    float acc = 0;
    if (lane < 8) for (int b = 0; b < 16; b++) acc = fmaf(D[wv][b], (float)S[wv][b * 8 + lane], acc);
    __syncthreads();
    if (lane < 8) A[wv][lane] = acc;
    __syncthreads();
    if (lane == 0 && ok) out[(size_t)s * N + n] = hsum8(A[wv]);
}

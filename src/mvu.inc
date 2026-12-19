// mvu.inc - speed session 101 (2026-12-17): env MVU=1. Decode Q8_0 matvec k_mv_q8_0f (mvf.inc, MVF=3) for K % 2048 == 0 (gdn_out ssm_out
// and attn_output, 4096 -> 2048, the decode "mixer_out_proj" lap; ~214 GB/s in S42/S55).
// k_mv_q8_0f's ISA: the sdot loop (t = lane, lane + 64, ... < 512 per 64-block chunk) is NOT unrolled because cb is a runtime value: each
// iteration issues 2 global dword loads, waits for them, does 1 sdot4 and 1 ds_write -> 8 serial memory round trips per lane per chunk.
// k_mv_q8_0u: same grid (ceil(N/4), nslot), 1 row per wave, same 64-block chunks (cb == 64 always since nb % 64 == 0), but the 8 iterations are
// unrolled with all 16 loads (8 weight words + 8 activation words) plus the 2 scale loads issued before any sdot4. Same S[] values (same sdot4
// operands), same D = h2f(wd) * h2f(xd), same lanes 0..7 fmaf chain over b in order, same hsum8 -> bit-identical. Same LDS layout (9,344 B).
static int G_MVU = 0;
__global__ __launch_bounds__(256) void k_mv_q8_0u(const uint8_t *W, size_t rb, size_t estride, int N, int K, const uint16_t *yd, const int8_t *yq, int xs, const int *ids, float *out) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, s = blockIdx.y; int n = blockIdx.x * 4 + wv; const bool ok = n < N; if (!ok) n = N - 1;
    int e = ids ? ids[s] : 0; const uint8_t *row = W + (size_t)e * estride + (size_t)n * rb;
    yd += (size_t)s * (xs / 32); yq += (size_t)s * xs; const int nb = K / 32;
    __shared__ int S[4][64 * 8]; __shared__ float D[4][64]; __shared__ float A[4][8];
    float acc = 0;
    for (int b0 = 0; b0 < nb; b0 += 64) {
        int qv[8], xv[8];
#pragma unroll
        for (int k = 0; k < 8; k++) { const int t = lane + 64 * k, b = b0 + (t >> 3), l = t & 7;
            qv[k] = (int)ld4a2(row + b * 34 + 2 + 4 * l); xv[k] = *(const int *)(yq + b * 32 + 4 * l); }
        const uint16_t wd = rd16(row + (b0 + lane) * 34), xd = yd[b0 + lane];
#pragma unroll
        for (int k = 0; k < 8; k++) S[wv][lane + 64 * k] = __builtin_amdgcn_sdot4(qv[k], xv[k], 0, false);
        D[wv][lane] = h2f(wd) * h2f(xd);
        __syncthreads();
        if (lane < 8) for (int b = 0; b < 64; b++) acc = fmaf(D[wv][b], (float)S[wv][b * 8 + lane], acc);
        __syncthreads(); }
    if (lane < 8) A[wv][lane] = acc;
    __syncthreads();
    if (lane == 0 && ok) out[(size_t)s * N + n] = hsum8(A[wv]);
}

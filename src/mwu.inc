// mwu.inc - speed session 102 (2026-12-17): env MWU=1. Decode Q8_0 matvec k_mv_q8_0_mw (hcdw.inc, HCDW=2; hc down 8192 -> 260, beta_alpha,
// attn_k / attn_v 2048 -> 512 / 64) with the chain phase unrolled. k_mv_q8_0_mw's ISA: lanes 0..7 run acc = fmaf(D[b], (float)S[b*9 + t], acc)
// over b = 0..nb-1 as a NOT unrolled loop (nb is a runtime value): each step issues 2 LDS reads, waits for them, then 1 fmac -> nb serial LDS
// round trips (256 for hc down). k_mv_q8_0_mwu: same grid (N blocks x 256), same global phase (thread t < nb: 8 sdot4 + D into LDS, row pad 9),
// same barrier; the chain reads 8 blocks' D and S values first, then runs the same 8 fmaf in b order (nb % 8 == 0, host-checked) -> same
// operands, same order, same hsum8 -> bit-identical. The global loads of the first phase are already unrolled (8 dwords + 2 ushorts per thread).
static int G_MWU = 0;
__global__ __launch_bounds__(256) void k_mv_q8_0_mwu(const uint8_t *W, size_t rb, int K, const uint16_t *yd, const int8_t *yq, float *out) {
    const int n = blockIdx.x, t = threadIdx.x, nb = K >> 5;
    __shared__ int S[256 * 9]; __shared__ float D[256]; __shared__ float A[8];
    const uint8_t *row = W + (size_t)n * rb;
    if (t < nb) { const uint8_t *p = row + (size_t)t * 34; const int *x = (const int *)(yq + (size_t)t * 32);
#pragma unroll
        for (int l = 0; l < 8; l++) S[t * 9 + l] = __builtin_amdgcn_sdot4((int)ld4a2(p + 2 + 4 * l), x[l], 0, false);
        D[t] = h2f(rd16(p)) * h2f(yd[t]); }
    __syncthreads();
    if (t < 8) { float acc = 0;
        for (int b0 = 0; b0 < nb; b0 += 8) { float dv[8]; int sv[8];
#pragma unroll
            for (int j = 0; j < 8; j++) { dv[j] = D[b0 + j]; sv[j] = S[(b0 + j) * 9 + t]; }
#pragma unroll
            for (int j = 0; j < 8; j++) acc = fmaf(dv[j], (float)sv[j], acc); }
        A[t] = acc; }
    __syncthreads();
    if (t == 0) out[n] = hsum8(A);
}

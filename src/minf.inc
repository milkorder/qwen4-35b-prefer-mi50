// minf.inc - speed session 32 (2026-12-16): decode (n == 1) dense Q8_0 matvecs in glin (mixer_in qkv_gate / beta_alpha / attn q,k,v,
// mixer_out ssm_out / attn_output, shared expert gate/up/down), env MINF=1.
// k_mv_q8_0f (mvf.inc): one wave per output row; all 64 lanes compute the per-block integer dots into LDS, then only 8 lanes run the
// 8 per-lane fmaf chains over the blocks (64 serial steps at K = 2048, reading LDS), with 2 barriers per 64-block chunk.
// k_mv_q8_0r8: one wave = 8 rows x 8 chain lanes. Lane (row r, chain l) runs chain l of row r itself: for every block b in order,
// s = sdot4(weight bytes 4l..4l+3, activation bytes 4l..4l+3), D = h2f(weight d) * h2f(act d), acc = fmaf(D, (float)s, acc) - the same
// expression in the same block order as k_mv_q8_0f; the 8 chain results go through the same hsum8. No LDS, no barriers -> bit-identical.
static int G_MINF = 0, G_CUR_N = 0;   // G_CUR_N = tokens of the current layer_span call (1 = decode)
__global__ __launch_bounds__(256) void k_mv_q8_0r8(const uint8_t *W, size_t rb, int N, int K, const uint16_t *yd, const int8_t *yq, float *out) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, rr = lane >> 3, l = lane & 7;
    int n = (blockIdx.x * 4 + wv) * 8 + rr; const bool ok = n < N; if (!ok) n = N - 1;
    const uint8_t *row = W + (size_t)n * rb; const int nb = K / 32;
    float acc = 0;
#pragma unroll 8
    for (int b = 0; b < nb; b++) {
        const int s = __builtin_amdgcn_sdot4((int)ld4a2(row + b * 34 + 2 + 4 * l), *(const int *)(yq + b * 32 + 4 * l), 0, false);
        const float D = h2f(rd16(row + b * 34)) * h2f(yd[b]);
        acc = fmaf(D, (float)s, acc);
    }
    float A[8]; for (int k = 0; k < 8; k++) A[k] = __shfl(acc, rr * 8 + k);
    if (l == 0 && ok) out[n] = hsum8(A);
}

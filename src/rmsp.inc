// rmsp.inc - speed session 114 (2026-12-17): env RMSP=1. Decode hc rms + Q8_0 quant (hc_attn_rms / hc_ffn_rms), starting from k_hcf_rmsq_u (rmsu.inc, session 103).
// CHANGES THE ADDITION ORDER of the sum of squares (was: thread 0 serial double sum i = 0..2047). Not bit-identical by design; quality judged by perplexity/KL.
// k_hcf_rmsq_p: same 8 hoisted x loads and 8 norm-weight loads, same X[] in LDS.
// Sum: each thread adds (double)(xv[k]*xv[k]) for its 8 elements k = 0..7 into a double; 6-step __shfl_down (32,16,8,4,2,1) double warp reduction over 64 lanes;
// lane 0 of each wave writes its wave total to WS[wave]; barrier; thread 0: s = ((WS[0] + WS[1]) + WS[2]) + WS[3]; same mean = (float)(s / 2048.0),
// same sc = __fdiv_rn(1, sqrtf(mean + eps)); same scale pass and quantize/store code.
static int G_RMSP = 0;
__global__ __launch_bounds__(256) void k_hcf_rmsq_p(const float *x, const float *w, float *y, uint16_t *qd, int8_t *qq, float eps) {
    const int b = blockIdx.x, tid = threadIdx.x; const float *xr = x + (size_t)b * 2048, *wr = w + (size_t)b * 2048; float *yr = y + (size_t)b * 2048;
    __shared__ float X[2048]; __shared__ float sc; __shared__ double WS[4];
    float xv[8], wv[8];
#pragma unroll
    for (int k = 0; k < 8; k++) { xv[k] = xr[tid + 256 * k]; wv[k] = wr[tid + 256 * k]; }
#pragma unroll
    for (int k = 0; k < 8; k++) X[tid + 256 * k] = xv[k];
    double ps = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) ps += (double)(xv[k] * xv[k]);
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) ps += __shfl_down(ps, off, 64);
    if ((tid & 63) == 0) WS[tid >> 6] = ps;
    __syncthreads();
    if (tid == 0) { double s = ((WS[0] + WS[1]) + WS[2]) + WS[3]; float mean = (float)(s / (double)2048); sc = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads(); const float scale = sc;
#pragma unroll
    for (int k = 0; k < 8; k++) { const int i = tid + 256 * k; float v = (xv[k] * scale) * wv[k]; yr[i] = v; X[i] = v; }
    __syncthreads();
    if (tid < 64) { const int bb = b * 64 + tid; const float *xb = X + tid * 32; float mx = 0; for (int i = 0; i < 32; i++) mx = fmaxf(mx, fabsf(xb[i]));
        qd[bb] = f2h(__fdiv_rn(mx, 127.f)); float id = mx != 0.0f ? __fdiv_rn(127.f, mx) : 0.0f;
        for (int i = 0; i < 32; i++) qq[(size_t)bb * 32 + i] = (int8_t)rintf(xb[i] * id); }
}

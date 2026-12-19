// rmsu.inc - speed session 103 (2026-12-17): env RMSU=1. Decode hc rms + Q8_0 quant (hc_attn_rms / hc_ffn_rms, k_hcf_rmsq in hcf.inc;
// PROF=2 ~52 us per call, 80 calls per token). k_hcf_rmsq's ISA: (1) "X[i] = xr[i]" runs as load -> wait -> LDS write, 8 serial global round trips
// per thread; (2) thread 0's 2048-step double add chain (already LDS, 16x unrolled, ds_read_b128 batched; unchanged here); (3) the scale pass
// "v = (X[i] * scale) * wr[i]" loads the norm weight AFTER the sum, again load -> wait -> use, 8 more serial round trips.
// k_hcf_rmsq_u: each thread issues its 8 x loads and 8 norm-weight loads together before the first barrier (weights stay in registers while
// thread 0 sums, so their latency hides behind the chain). Same X[] in LDS, same serial sum (same code: i = 0..2047, double, same order),
// same scale = __fdiv_rn(1, sqrtf(mean + eps)), same v = (x * scale) * w with the same x and w floats, same y / X writes, same quant code
// -> bit-identical. Grid 4 x 256 as before.
static int G_RMSU = 0;
__global__ __launch_bounds__(256) void k_hcf_rmsq_u(const float *x, const float *w, float *y, uint16_t *qd, int8_t *qq, float eps) {
    const int b = blockIdx.x, tid = threadIdx.x; const float *xr = x + (size_t)b * 2048, *wr = w + (size_t)b * 2048; float *yr = y + (size_t)b * 2048;
    __shared__ float X[2048]; __shared__ float sc;
    float xv[8], wv[8];
#pragma unroll
    for (int k = 0; k < 8; k++) { xv[k] = xr[tid + 256 * k]; wv[k] = wr[tid + 256 * k]; }
#pragma unroll
    for (int k = 0; k < 8; k++) X[tid + 256 * k] = xv[k];
    __syncthreads();
    if (tid == 0) { double s = 0; for (int i = 0; i < 2048; i++) s += (double)(X[i] * X[i]); float mean = (float)(s / (double)2048); sc = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads(); const float scale = sc;
#pragma unroll
    for (int k = 0; k < 8; k++) { const int i = tid + 256 * k; float v = (xv[k] * scale) * wv[k]; yr[i] = v; X[i] = v; }
    __syncthreads();
    if (tid < 64) { const int bb = b * 64 + tid; const float *xb = X + tid * 32; float mx = 0; for (int i = 0; i < 32; i++) mx = fmaxf(mx, fabsf(xb[i]));
        qd[bb] = f2h(__fdiv_rn(mx, 127.f)); float id = mx != 0.0f ? __fdiv_rn(127.f, mx) : 0.0f;
        for (int i = 0; i < 32; i++) qq[(size_t)bb * 32 + i] = (int8_t)rintf(xb[i] * id); }
}

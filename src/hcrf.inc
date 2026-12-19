// hcrf.inc - speed session 30 (2026-12-16): prefill hc RMSNorm (k_rms2_b), env HCRF=1 (prefill n > 1 only).
// k_rms2_b: thread 0 sums 2048 squares in double, reading each float from global memory one scalar load at a time; the other 255 threads wait.
// k_rms2_b_l: all 256 threads copy the 2048 floats into LDS first (coalesced), then thread 0 runs the SAME serial double sum in the SAME order
// from LDS, same mean / sqrt / reciprocal, and the normalise pass reads the staged values. Same ops, same order -> bit-identical.
// Decode (n == 1) already does this staging since session 16 (k_hcf_rmsq, HCF=1), so decode is not touched.
static int G_HCRF = 0;
__global__ void k_rms2_b_l(const float *x, int xs, const float *w, int ws, float *y, int ys, int n, float eps, float post, int haspost, int per) {
    const int stm = blockIdx.x % per;
    const float *xr = x + (size_t)blockIdx.x * xs; float *yr = y + (size_t)blockIdx.x * ys; const float *wr = w ? w + (size_t)stm * ws : nullptr;
    __shared__ float X[2048]; __shared__ float sc;
    for (int i = threadIdx.x; i < n; i += blockDim.x) X[i] = xr[i];
    __syncthreads();
    if (threadIdx.x == 0) { double s = 0; for (int i = 0; i < n; i++) s += (double)(X[i] * X[i]); float mean = (float)(s / (double)n); sc = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads(); float scale = sc;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = wr ? (X[i] * scale) * wr[i] : X[i] * scale; if (haspost) v *= post; yr[i] = v; }
}

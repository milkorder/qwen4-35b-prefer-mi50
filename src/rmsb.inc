// rmsb.inc - speed session 92 (2026-12-17): env RMSB=1. Prefill hc RMSNorm (k_rms2_b_l, hcrf.inc) with k_rms2_b_m: 16 rows per 256-thread block
// instead of one block per row, so that 16 lanes each run one row's serial double sum (the old kernel: thread 0 alone runs 2048 dependent
// double adds while 255 threads wait; s87 trace 0.235 s, 640 calls at 4k, ~0.37 ms each).
// Per row the math is unchanged: s = 0; s += (double)(x[i] * x[i]) for i = 0..2047 in that order (same float product, same conversion, same
// double adds), mean = (float)(s / (double)2048), scale = __fdiv_rn(1.0f, sqrtf(mean + eps)), y = (x * scale) * w[stream]  (haspost = 0 at the
// only call site) -> bit-identical. X is staged in LDS in K tiles of 128 floats: XT[16][129] (stride 129 = odd, no bank conflicts when the 16
// summing lanes read the same i of their own row). Grid (4 * n + 15) / 16.
static int G_RMSB = 0;
__global__ __launch_bounds__(256) void k_rms2_b_m(const float *x, int xs, const float *w, int ws, float *y, int ys, int n, float eps, int per, int nrows) {
    const int r0 = blockIdx.x * 16, tid = threadIdx.x;
    __shared__ float XT[16][129]; __shared__ float SC[16];
    const bool summer = tid < 16; const int row = r0 + tid; double s = 0;
    for (int k0 = 0; k0 < n; k0 += 128) {
        __syncthreads();
        for (int q = tid; q < 16 * 128; q += 256) { const int rr = q >> 7, ii = q & 127; const int rw = r0 + rr; XT[rr][ii] = rw < nrows ? x[(size_t)rw * xs + k0 + ii] : 0.0f; }
        __syncthreads();
        if (summer && row < nrows) { const int cnt = min(128, n - k0);
            for (int i = 0; i < cnt; i++) { const float v = XT[tid][i]; s += (double)(v * v); } }
    }
    if (summer && row < nrows) { const float mean = (float)(s / (double)n); SC[tid] = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads();
    for (int q = tid; q < 16 * n; q += 256) { const int rr = q / n, ii = q % n; const int row = r0 + rr;
        if (row < nrows) { const float scale = SC[rr]; const float *wr = w ? w + (size_t)(row % per) * ws : nullptr;
            const float v = wr ? (x[(size_t)row * xs + ii] * scale) * wr[ii] : x[(size_t)row * xs + ii] * scale; y[(size_t)row * ys + ii] = v; } }
}

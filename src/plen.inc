// plen.inc - speed session 63 (2026-12-17): decode PLE (layer 1 ple_tok) serial double sums staged in LDS, env PLEN=1.
// ple_tok runs 4 single-thread serial double sums over 2048 values per stream: k_rms2 x3 (ple_norm_key, ple_norm_query, ple_norm_conv;
// 4 blocks, thread 0 does s += (double)(x[i] * x[i]) for i = 0..2047 reading GLOBAL memory each step) and k_ple_gate (ONE block, threads 0..3
// each do sd += (double)(kn[i] * qn[i]) over 2048 values from global). k_rms2s / k_ple_gate_s: 4 blocks x 256 threads; all threads compute
// the per-element float products (same expression: x * x, kn * qn) into LDS, then thread 0 runs the same double additions in the same
// order from LDS; the scale / gate epilogue and the elementwise outputs are the same expressions -> bit-identical.
static int G_PLEN = 0;
__global__ __launch_bounds__(256) void k_rms2s(const float *x, const float *w, float *y, float eps) {
    __shared__ float P[2048]; __shared__ float sc;
    const int b = blockIdx.x, t = threadIdx.x; const float *xr = x + (size_t)b * 2048, *wr = w + (size_t)b * 2048; float *yr = y + (size_t)b * 2048;
    for (int i = t; i < 2048; i += 256) { const float v = xr[i]; P[i] = v * v; }
    __syncthreads();
    if (t == 0) { double s = 0; for (int i = 0; i < 2048; i++) s += (double)P[i]; float mean = (float)(s / (double)2048); sc = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads(); const float scale = sc;
    for (int i = t; i < 2048; i += 256) yr[i] = (xr[i] * scale) * wr[i];
}
__global__ __launch_bounds__(256) void k_ple_gate_s(const float *kn, const float *qn, float *gate, float invsq) {
    __shared__ float P[2048];
    const int s = blockIdx.x, t = threadIdx.x;
    for (int i = t; i < 2048; i += 256) P[i] = kn[s * 2048 + i] * qn[s * 2048 + i];
    __syncthreads();
    if (t == 0) { double sd = 0; for (int i = 0; i < 2048; i++) sd += (double)P[i];
        float sv = (float)sd * invsq; float a = fabsf(sv); a = (a < 1e-6f) ? 1e-6f : a; float mag = sqrtf(a); float sg = sv > 0 ? 1.0f : (sv < 0 ? -1.0f : 0.0f); gate[s] = sigm(sg * mag); }
}

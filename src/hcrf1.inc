// hcrf1.inc - speed session 43 (2026-12-16): decode hc RMSNorm + Q8_0 quantise (k_hcf_rmsq, hc_fast1), env HCRF1=1.
// k_hcf_rmsq (one 256-thread block per stream, 4 blocks): X staged in LDS; thread 0 runs s += (double)(X[i] * X[i]) for i = 0..2047 (LDS read,
// float multiply, convert, double add per step); then normalise; then only 64 threads quantise, each walking its 32 elements serially twice.
// k_hcf_rmsq_f, same grid / outputs:
//  1. all 256 threads write SQ[i] = (double)(X[i] * X[i]) (the same float product and the same conversion) into LDS (16 KB);
//     thread 0 then does ONLY the 2048 double adds, in the same order i = 0..2047, reading 16 values ahead of the add chain.
//  2. same mean / sqrtf / __fdiv_rn scale, same v = (X[i] * scale) * w[i] written to y.
//  3. quantise one element per thread (8 passes of 8 groups): |x| max by a 32-lane xor-shuffle fmaxf tree, then fmaxf(0, m) (= the serial
//     fmaxf loop from 0, see q8qf.inc), same d = f2h(mx / 127), same id, same (int8_t)rintf(x * id) -> bit-identical.
static int G_HCRF1 = 0;
__global__ __launch_bounds__(256) void k_hcf_rmsq_f(const float *x, const float *w, float *y, uint16_t *qd, int8_t *qq, float eps) {
    const int b = blockIdx.x, tid = threadIdx.x; const float *xr = x + (size_t)b * 2048, *wr = w + (size_t)b * 2048; float *yr = y + (size_t)b * 2048;
    __shared__ float X[2048]; __shared__ double SQ[2048]; __shared__ float sc;
    for (int i = tid; i < 2048; i += 256) { const float v = xr[i]; X[i] = v; SQ[i] = (double)(v * v); }
    __syncthreads();
    if (tid == 0) { double s = 0;
        for (int i = 0; i < 2048; i += 16) { double v[16];
#pragma unroll
            for (int k = 0; k < 16; k++) v[k] = SQ[i + k];
#pragma unroll
            for (int k = 0; k < 16; k++) s += v[k]; }
        float mean = (float)(s / (double)2048); sc = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads(); const float scale = sc;
    for (int i = tid; i < 2048; i += 256) { float v = (X[i] * scale) * wr[i]; yr[i] = v; X[i] = v; }
    __syncthreads();
    for (int i = tid; i < 2048; i += 256) {   // group g = i >> 5 (32 consecutive lanes of one wave), block index b * 64 + g
        const float v = X[i]; float m = fabsf(v);
        for (int o = 1; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor(m, o));
        const float mx = fmaxf(0.0f, m); const int bb = b * 64 + (i >> 5);
        if ((i & 31) == 0) qd[bb] = f2h(__fdiv_rn(mx, 127.f));
        const float id = mx != 0.0f ? __fdiv_rn(127.f, mx) : 0.0f;
        qq[(size_t)b * 2048 + i] = (int8_t)rintf(v * id); }
}

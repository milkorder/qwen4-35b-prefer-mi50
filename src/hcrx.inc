// hcrx.inc - speed session 64 (2026-12-17): decode hc RMSNorm (k_hcf_rmsq) with the serial double sum computed in segments, env HCRX=1.
// The old sum is s = 0; for i in 0..2047: s = fl(s + t_i), t_i = (double)(x_i * x_i) >= 0, one dependent v_add_f64 after another (~2048 adds
// on one lane; LDS staging did not help, S43). Exact segmented form (gives the SAME double for every input, proven below, tested on 800k
// random vectors and 3.6k real residual vectors from runs/s2-exact2/base with 0 mismatches, tests/hcrx_sim*.cpp):
//  thread 0 does the first S0 adds serially (HCRX_S0, default 128). Then, while the running sum s stays inside one binade [2^(e-1), 2^e),
//  every result is on the grid g = 2^(e-53): with s = m*g and u = t/g = q + f (q integer, 0 <= f < 1), round-to-nearest-even gives
//  m + q (f < 1/2) or m + q + 1 (f > 1/2); only f == 1/2 (a tie) depends on s. So for the elements after s, inc_i = q_i + (f_i > 1/2) are
//  independent; a block-wide saturating integer prefix sum finds the first element j where the sum would leave the binade
//  (m0 + prefix >= 2^53), or that is a tie, or that is >= 2^e itself. Everything before j is exact integer arithmetic: s = (m0 + E_j) * g
//  (exactly the value the serial loop holds before element j), then element j is added with a real double add: s = fl(s + t_j).
//  Repeat from j + 1 (real residuals: ~6 rounds instead of ~1900 dependent adds). Normalise + quantise unchanged (k_hcf_rmsq's code).
static int G_HCRX = 0, G_HCRX_S0 = 128;
__device__ __forceinline__ long long hcrx_sat(long long a, long long b) { const long long c = a + b; return c > (1LL << 53) ? (1LL << 53) : c; }
__global__ __launch_bounds__(256) void k_hcf_rmsq_x(const float *x, const float *w, float *y, uint16_t *qd, int8_t *qq, float eps, int s0) {
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 63, wv = tid >> 6; const float *xr = x + (size_t)b * 2048, *wr = w + (size_t)b * 2048; float *yr = y + (size_t)b * 2048;
    __shared__ float X[2048]; __shared__ double T[2048]; __shared__ float sc; __shared__ long long WT[4]; __shared__ double SS; __shared__ int IDX, JM[2];
    for (int i = tid; i < 2048; i += 256) { const float v = xr[i]; X[i] = v; T[i] = (double)(v * v); }
    if (tid == 0) { JM[0] = 0x7fffffff; JM[1] = 0x7fffffff; }
    __syncthreads();
    if (tid == 0) { double s = 0; for (int i = 0; i < s0; i++) s += T[i]; SS = s; IDX = s0; }
    double t[8];
#pragma unroll
    for (int k = 0; k < 8; k++) t[k] = T[tid * 8 + k];
    __syncthreads();
    const long long LIM = 1LL << 53;
    for (int r = 0; ; r++) {
        const int idx = IDX; const double s = SS;
        if (idx >= 2048) break;
        if (s == 0.0) { __syncthreads(); if (tid == 0) { double a = s; for (int i = idx; i < 2048; i++) a += T[i]; SS = a; } __syncthreads(); break; }
        int e; frexp(s, &e); const double up = ldexp(1.0, 53 - e), g = ldexp(1.0, e - 53); const long long m0 = (long long)(s * up);
        long long inc[8]; bool stp[8]; long long loc = 0;
#pragma unroll
        for (int k = 0; k < 8; k++) { const int i = tid * 8 + k; inc[k] = 0; stp[k] = false;
            if (i >= idx) { const double u = t[k] * up;
                if (u >= 9007199254740992.0) { stp[k] = true; inc[k] = LIM; } else { const double fq = floor(u), fr = u - fq; inc[k] = (long long)fq + (fr > 0.5 ? 1 : 0); stp[k] = (fr == 0.5); } }
            loc = hcrx_sat(loc, inc[k]); }
        long long v = loc;
        for (int o = 1; o < 64; o <<= 1) { const long long n2 = __shfl_up(v, o, 64); if (lane >= o) v = hcrx_sat(v, n2); }
        if (lane == 63) WT[wv] = v;
        long long ex = __shfl_up(v, 1, 64); if (lane == 0) ex = 0;
        __syncthreads();
        long long off = 0; for (int q = 0; q < wv; q++) off = hcrx_sat(off, WT[q]);
        long long run = hcrx_sat(off, ex); int cand = 0x7fffffff; long long Ec = 0; double tc = 0;
#pragma unroll
        for (int k = 0; k < 8; k++) { const int i = tid * 8 + k;
            if (cand == 0x7fffffff && i >= idx && (stp[k] || hcrx_sat(run, inc[k]) >= LIM - m0)) { cand = i; Ec = run; tc = t[k]; }
            run = hcrx_sat(run, inc[k]); }
        if (cand != 0x7fffffff) atomicMin(&JM[r & 1], cand);
        __syncthreads();
        const int j = JM[r & 1];
        if (j == 0x7fffffff) { if (tid == 255) { SS = (double)(m0 + run) * g; IDX = 2048; } }
        else if (cand == j) { const double sb = (double)(m0 + Ec) * g; SS = sb + tc; IDX = j + 1; }
        if (tid == 0) JM[(r + 1) & 1] = 0x7fffffff;
        __syncthreads();
    }
    if (tid == 0) { const double s = SS; float mean = (float)(s / (double)2048); sc = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads(); const float scale = sc;
    for (int i = tid; i < 2048; i += 256) { float v = (X[i] * scale) * wr[i]; yr[i] = v; X[i] = v; }
    __syncthreads();
    if (tid < 64) { const int bb = b * 64 + tid; const float *xb = X + tid * 32; float mx = 0; for (int i = 0; i < 32; i++) mx = fmaxf(mx, fabsf(xb[i]));
        qd[bb] = f2h(__fdiv_rn(mx, 127.f)); float id = mx != 0.0f ? __fdiv_rn(127.f, mx) : 0.0f;
        for (int i = 0; i < 32; i++) qq[(size_t)bb * 32 + i] = (int8_t)rintf(xb[i] * id); }
}

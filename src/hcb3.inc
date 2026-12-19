// hcb3.inc - speed session 130 (2026-12-17): env HCB=3 (non-bit-exact prefill under llama.cpp PPL/KL floor).
// k_hc_rmsq_bp = k_hc_rmsq_b (hcb2.inc, S125) with parallel float64 tree-sum across all 256 threads (same pattern as RMSP=1 on decode):
//  - Replaces tid==0's serial 2,048-element FP64 sum loop (and 512 ds_read_b128) with per-thread 8-element FP64 sum from staged float4 regs,
//    6-step __shfl_down(ps, off, 64) wave reduction, WS[4] tree sum ((WS[0]+WS[1])+WS[2])+WS[3] on tid==0, and one fewer __syncthreads().
//  - Keeps exact same fused B_xn + BA_D0/BA_Q Q8_0 quant pass (saves 640 launches + 10.2 GB B_xn reads at 4k).
__global__ __launch_bounds__(256, 4) void k_hc_rmsq_bp(
        const float *__restrict__ x, const float *__restrict__ w,
        float *__restrict__ y, uint16_t *__restrict__ qd, int8_t *__restrict__ qq, float eps) {
    const int b = blockIdx.x, stm = b & 3, tid = threadIdx.x;
    const float *__restrict__ xr = x + (size_t)b * 2048;
    const float *__restrict__ wr = w + (size_t)stm * 2048;
    float *__restrict__ yr = y + (size_t)b * 2048;

    __shared__ float X[2048];
    __shared__ double WS[4];
    __shared__ float sc;

    // Coalesced float4 staging: 512 float4s across 256 threads (2 float4/thread) + in-register FP64 sum of squares
    const float4 *xr4 = (const float4 *)xr;
    float4 *X4 = (float4 *)X;
    const float4 a = xr4[tid];
    const float4 c = xr4[tid + 256];
    X4[tid]       = a;
    X4[tid + 256] = c;

    double ps = (double)(a.x * a.x) + (double)(a.y * a.y) + (double)(a.z * a.z) + (double)(a.w * a.w)
              + (double)(c.x * c.x) + (double)(c.y * c.y) + (double)(c.z * c.z) + (double)(c.w * c.w);
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) ps += __shfl_down(ps, off, 64);
    if ((tid & 63) == 0) WS[tid >> 6] = ps;
    __syncthreads();

    if (tid == 0) {
        const double s = ((WS[0] + WS[1]) + WS[2]) + WS[3];
        const float mean = (float)(s / 2048.0);
        sc = __fdiv_rn(1.0f, sqrtf(mean + eps));
    }
    __syncthreads();
    const float scale = sc;

    // 8 x 32-lane sub-warps process 64 blocks of 32 floats (8 blocks/sub-warp), writing B_xn + BA_D0 + BA_Q in one pass
    const int lane = tid & 31, sw = tid >> 5;
    const int qbase = b * 64;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const int blk = sw + k * 8;
        const int idx = blk * 32 + lane;
        const float v = (X[idx] * scale) * wr[idx];
        yr[idx] = v;
        float m = fabsf(v);
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor(m, o));
        const float mx = fmaxf(0.0f, m);
        const int qb = qbase + blk;
        if (lane == 0) qd[qb] = f2h(__fdiv_rn(mx, 127.f));
        const float id = mx != 0.0f ? __fdiv_rn(127.f, mx) : 0.0f;
        qq[(size_t)qb * 32 + lane] = (int8_t)rintf(v * id);
    }
}

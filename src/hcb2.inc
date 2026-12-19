// hcb2.inc - speed session 125 (2026-12-17): env HCB=2. Fused prefill hc_rms + Q8_0 quantization for hc_down_mv.
// k_hc_rmsq_b fuses k_rms2_b_l (hcrf.inc) + k_quant_q8_0_p (q8qf.inc) for hc_mix_b (n > 1, K = 8192 = 4 streams x 2048):
//  1) Eliminates the separate k_quant_q8_0_p launch (640 launches at 4k) and its full 10.2 GB HBM re-read of B_xn.
//  2) Vectorizes R -> X[2048] LDS staging (float4) and tid==0's FP64 sum loop (float4 ds_read_b128, unroll 4),
//     preserving the EXACT serial 0..2047 double addition order (bit-identical scale).
//  3) All 256 threads (8 x 32-lane sub-warps) compute y = (X[idx]*scale)*wr[idx], write B_xn[idx], run the exact same
//     32-lane __shfl_xor fmaxf reduction + f2h(__fdiv_rn(mx, 127.f)) + rintf(v * id) as k_quant_q8_0_p -> bit-identical BA_D0/BA_Q.
__global__ __launch_bounds__(256, 4) void k_hc_rmsq_b(
        const float *__restrict__ x, const float *__restrict__ w,
        float *__restrict__ y, uint16_t *__restrict__ qd, int8_t *__restrict__ qq, float eps) {
    const int b = blockIdx.x, stm = b & 3, tid = threadIdx.x;
    const float *__restrict__ xr = x + (size_t)b * 2048;
    const float *__restrict__ wr = w + (size_t)stm * 2048;
    float *__restrict__ yr = y + (size_t)b * 2048;

    __shared__ float X[2048];
    __shared__ float sc;

    // Coalesced float4 staging: 512 float4s across 256 threads (2 float4/thread)
    const float4 *xr4 = (const float4 *)xr;
    float4 *X4 = (float4 *)X;
    X4[tid]       = xr4[tid];
    X4[tid + 256] = xr4[tid + 256];
    __syncthreads();

    // Exact serial 0..2047 FP64 sum on tid==0 using vectorized ds_read_b128 (4x fewer LDS ops, exact same add order)
    if (tid == 0) {
        double s = 0.0;
#pragma unroll 4
        for (int i = 0; i < 512; i++) {
            const float4 v = X4[i];
            s += (double)(v.x * v.x);
            s += (double)(v.y * v.y);
            s += (double)(v.z * v.z);
            s += (double)(v.w * v.w);
        }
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

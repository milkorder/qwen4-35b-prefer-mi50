// moutq.inc - speed session 126 (2026-12-17): env MOUTF=2 (includes MOUTF=1).
// Fuses prefill Q8_0 quantization into both mixer_out_proj producers (k_gdn_gnorm_bq for 30 GDN layers, k_gate_mul_q for 10 Attn layers),
// eliminating BOTH the FP32 writes to B_gfo / B_agated (sole consumer is glin_b ssm_out / attn_output) AND the separate k_quant_q8_0_p
// launches + FP32 re-reads (5.12 GB HBM traffic + 320 launches eliminated at 4k).
// Uses exact same FP math as k_gdn_gnorm_b / k_gate_mul and exact same 32-lane __shfl_xor fmaxf + f2h(__fdiv_rn(mx, 127.f)) + rintf(v * id)
// as k_quant_q8_0_p -> 100% bit-identical. Guarded on full head ranges (G_H0==0 && G_NH==32, A_H0==0 && A_NH==16) so tensor splits still work.
__global__ __launch_bounds__(128) void k_gdn_gnorm_bq(
        const float *__restrict__ attn, const float *__restrict__ nw, const float *__restrict__ qkvz,
        uint16_t *__restrict__ qd, int8_t *__restrict__ qq, float eps, int mut, int h0) {
    const int hd = h0 + blockIdx.x;
    const size_t t = blockIdx.y;
    const int j = threadIdx.x;
    const float *__restrict__ x = attn + t * 4096 + hd * 128;
    __shared__ float sc;
    if (j == 0) {
        double s = 0;
        for (int i = 0; i < 128; i++) s += (double)(x[i] * x[i]);
        float mean = (float)(s / 128.0);
        sc = __fdiv_rn(1.0f, sqrtf(mean + eps));
    }
    __syncthreads();
    const int zh = mut == 3 ? (hd + 1) % 32 : hd;
    const float tt = (x[j] * sc) * nw[j];
    const float v = tt * sigm(qkvz[t * 12288 + 8192 + zh * 128 + j]);
    float m = fabsf(v);
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor(m, o));
    const float mx = fmaxf(0.0f, m);
    const size_t qb = t * 128 + (size_t)hd * 4 + (j >> 5);
    if ((j & 31) == 0) qd[qb] = f2h(__fdiv_rn(mx, 127.f));
    const float id = mx != 0.0f ? __fdiv_rn(127.f, mx) : 0.0f;
    qq[t * 4096 + (size_t)hd * 128 + j] = (int8_t)rintf(v * id);
}

__global__ __launch_bounds__(256) void k_gate_mul_q(
        const float *__restrict__ x, const float *__restrict__ g,
        uint16_t *__restrict__ qd, int8_t *__restrict__ qq, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float v = x[i] * sigm(g[i]);
    float m = fabsf(v);
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor(m, o));
    const float mx = fmaxf(0.0f, m);
    if ((threadIdx.x & 31) == 0) qd[i >> 5] = f2h(__fdiv_rn(mx, 127.f));
    const float id = mx != 0.0f ? __fdiv_rn(127.f, mx) : 0.0f;
    qq[i] = (int8_t)rintf(v * id);
}

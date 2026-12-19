// hcmq.inc - speed session 54 (2026-12-17): decode hc attention mix + Q8_0 quantise of B_mixed1 in one kernel, env HCMQ=1.
// hc_fast1 ends with k_hc_mix (mixed = 0.25 * sum_s xn * sigm(gate)); the very next decode glin (attn_qkv_gate on GDN layers,
// attn_q on attention layers) then launches k_quant_q8_0_p on the same 2048 floats. k_hc_mix_q computes the same mixed value
// (same expression, same order) and quantises it in registers exactly like k_quant_q8_0_p (32-lane xor-shuffle fmaxf max, fmaxf(0, m),
// f2h(mx / 127), rintf(v * 127 / mx)), writing ACT_D0 / ACT_Q, then marks the Q8QD cache (session 39) so glin skips its quantisation.
// Only for the attention mix (Bm == B_mixed1): after the ffn mix the experts overwrite ACT_Q before the shared expert uses mixed2.
static int G_HCMQ = 0;
__global__ __launch_bounds__(256) void k_hc_mix_q(const float *xn, const float *gate, float *mixed, uint16_t *d, int8_t *q) {
    const int i = blockIdx.x * 256 + threadIdx.x;   // grid 8 x 256 = 2048 exactly
    float sum = 0.0f;
    for (int s = 0; s < 4; s++) sum = sum + xn[s * 2048 + i] * sigm(gate[s * 2048 + i]);
    const float v = 0.25f * sum; mixed[i] = v;
    float m = fabsf(v);
    for (int o = 1; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor(m, o));
    const float mx = fmaxf(0.0f, m);
    if ((threadIdx.x & 31) == 0) d[i >> 5] = f2h(__fdiv_rn(mx, 127.f));
    const float id = mx != 0.0f ? __fdiv_rn(127.f, mx) : 0.0f;
    q[i] = (int8_t)rintf(v * id);
}

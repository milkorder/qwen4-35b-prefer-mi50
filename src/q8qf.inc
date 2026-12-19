// q8qf.inc - speed session 38 (2026-12-16): decode (n == 1) Q8_0 activation quantisation in glin, env Q8QF=1.
// Users: every decode Q8_0 glin = mixer_in (GDN attn_qkv_gate + ssm_beta_alpha, attention attn_q/k/v), mixer_out (ssm_out / attn_output),
// shared expert gate/up/down. (Decode hc down/up already quantise inside k_hcf_rmsq / k_hcf_postq, not touched.)
// k_quant_q8_0: one thread per 32-element group, 64-thread blocks -> K = 2048 is ONE block of 64 threads on the whole card; each thread
// reads its 32 floats serially twice (stride-128-byte loads) and writes 32 single bytes.
// k_quant_q8_0_p: one thread per element (256-thread blocks = 8 groups); max over |x| by a 32-lane xor-shuffle fmaxf tree, then fmaxf(0, m).
// Serial: mx = fmaxf(mx, fabsf(x[i])) from 0 = max of the non-NaN |x| and 0 (fmaxf drops a NaN operand) - the tree gives the same value
// (max is order-free; an all-NaN group gives NaN -> fmaxf(0, NaN) = 0 as serial). d = f2h(mx / 127), id = mx != 0 ? 127 / mx : 0 (same
// __fdiv_rn), q = (int8_t)rintf(x * id) per element (same expression) -> bit-identical.
// PROFQ=1 (with PROF=1): decode Q8_0 glin adds two laps: "pre_glin_other" (kernels since the previous lap) and "q8_0_quant"; the matvec
// stays in the enclosing part (so with PROFQ=1, mixer_in_proj = matvecs only).
static int G_Q8QF = 0, G_PROFQ = 0;
static void pp_q8lap(int w);   // defined after pp_lap
__global__ __launch_bounds__(256) void k_quant_q8_0_p(const float *x, int nblk, uint16_t *d, int8_t *q) {
    const int i = blockIdx.x * 256 + threadIdx.x, b = i >> 5; if (b >= nblk) return;   // whole 32-lane groups exit together
    const float v = x[i]; float m = fabsf(v);
    for (int o = 1; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor(m, o));
    const float mx = fmaxf(0.0f, m);
    if ((threadIdx.x & 31) == 0) d[b] = f2h(__fdiv_rn(mx, 127.f));
    const float id = mx != 0.0f ? __fdiv_rn(127.f, mx) : 0.0f;
    q[i] = (int8_t)rintf(v * id);
}

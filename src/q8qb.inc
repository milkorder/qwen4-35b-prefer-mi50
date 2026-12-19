// q8qb.inc - speed session 87 (2026-12-17): env Q8QB=1. Prefill (glin_b, n > 1) Q8_0 activation quantisation with k_quant_q8_0_p (q8qf.inc,
// session 38: one thread per element, 32-lane xor-shuffle fmaxf max, fmaxf(0, m), same __fdiv_rn scale / inverse, same rintf(x * id) ->
// bit-identical to k_quant_q8_0, already proven for decode) instead of k_quant_q8_0 (one thread per 32-float block: 64 serial strided
// 4-byte loads and 32 single-byte stores per thread, 64-thread blocks). rocprofv3 kernel trace of a 4k prefill (session 87): k_quant_q8_0
// = 0.620 s of 6.90 s; the hc down input (512 x 8192 per chunk, 640 calls) alone 0.395 s at 617 us per call (~27 GB/s).
static int G_Q8QB = 0;

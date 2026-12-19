// q8kb.inc - speed session 88 (2026-12-17): env Q8KB=1. Batched (prefill, grp.inc) Q8_K activation quantisation with k_quant_q8_K_p instead of
// k_quant_q8_K (kern_base.inc: one thread per 256-float block, 64-thread blocks, 3 serial passes over 1 KB per thread). rocprofv3 trace (s87):
// k_quant_q8_K 0.205 s in a 4k prefill. Decode call sites (expf.inc, q35e.hip glin) are NOT changed.
// k_quant_q8_K_p: one 64-lane wave per 256-float block (256-thread blocks = 4 quant blocks), lane L owns elements 4L..4L+3 (one float4 load).
//  - max: the serial loop keeps the FIRST element with the strictly largest |x| (if (ax > amax) with amax starting at 0; NaN and 0 never win).
//    Each lane scans its 4 elements in index order with the same strict >, then a 64-lane xor-shuffle reduction picks the larger |x|, and on
//    equal |x| the lower element index -> the same element, so the same mx (sign included). amax == 0 -> the same all-zero output.
//  - iscale = __fdiv_rn(-127.f, mx), q = (int8_t)min(127, mut == 2 ? (int)(iscale * x) : nearest_int(iscale * x)), d = __fdiv_rn(1.0f, iscale): same expressions.
//  - bsums: each lane adds its 4 q (int), then xor-shuffle 1, 2 inside each group of 4 lanes (16 elements): integer addition -> same int16.
// -> bit-identical outputs (d, q, bs).
static int G_Q8KB = 0;
__global__ __launch_bounds__(256) void k_quant_q8_K_p(const float *x, int nblk, float *d, int8_t *q, int16_t *bs, int mut) {
    const int lane = threadIdx.x & 63, b = blockIdx.x * 4 + (threadIdx.x >> 6); if (b >= nblk) return;   // whole waves exit together
    const float4 v4 = *(const float4 *)(x + (size_t)b * 256 + 4 * lane);
    const float v[4] = { v4.x, v4.y, v4.z, v4.w };
    float amax = 0.0f, mx = 0.0f; int idx = 0x7fffffff;
#pragma unroll
    for (int k = 0; k < 4; k++) { const float ax = fabsf(v[k]); if (ax > amax) { amax = ax; mx = v[k]; idx = 4 * lane + k; } }
#pragma unroll
    for (int o = 1; o < 64; o <<= 1) {
        const float oa = __shfl_xor(amax, o), om = __shfl_xor(mx, o); const int oi = __shfl_xor(idx, o);
        if (oa > amax || (oa == amax && oi < idx)) { amax = oa; mx = om; idx = oi; } }
    int8_t *qb = q + (size_t)b * 256;
    if (amax == 0.0f) { *(int *)(qb + 4 * lane) = 0; if ((lane & 3) == 0) bs[(size_t)b * 16 + (lane >> 2)] = 0; if (lane == 0) d[b] = 0; return; }
    const float iscale = __fdiv_rn(-127.f, mx);
    int qq[4], s = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) { const int iv = mut == 2 ? (int)(iscale * v[k]) : nearest_int(iscale * v[k]); qq[k] = (int)(int8_t)min(127, iv); s += qq[k]; }
    *(uint32_t *)(qb + 4 * lane) = (uint32_t)(uint8_t)qq[0] | ((uint32_t)(uint8_t)qq[1] << 8) | ((uint32_t)(uint8_t)qq[2] << 16) | ((uint32_t)(uint8_t)qq[3] << 24);
    s += __shfl_xor(s, 1); s += __shfl_xor(s, 2);
    if ((lane & 3) == 0) bs[(size_t)b * 16 + (lane >> 2)] = (int16_t)s;
    if (lane == 0) d[b] = __fdiv_rn(1.0f, iscale);
}

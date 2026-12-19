// expf2.inc - speed session 31 (2026-12-16): single-token routed experts (decode, experts_fast1), env EXPF2=1 (n == 1 only, MUT 0 only).
// experts_fast1 quantises the expert activations twice per layer with k_quant_q8_K launched as ONE 64-thread block: one thread per 256-element
// superblock walks its 256 floats serially 3 times (abs-max, quantise with byte stores, 16 block sums) -> 8 / 16 busy threads on the whole card.
// k_e_quant8k: one 256-thread block per superblock, one element per thread. Same result bit for bit:
//  - abs-max: the serial loop keeps the FIRST index j with fabsf(x[j]) > running max (start 0; NaN / 0 never chosen). Parallel: candidate
//    (|x|, j) if |x| > 0 else (0, sentinel); reduce keeping the larger |x|, ties -> smaller j. mx = x[j*]. Same mx, same amax == 0 test.
//  - iscale = __fdiv_rn(-127, mx); q = (int8_t)min(127, nearest_int(iscale * x)) per element (same expression); d = __fdiv_rn(1, iscale).
//  - 16-element block sums are integer sums (exact in any order), stored as int16 as before.
// The second quantisation also folds in k_swiglu (fuse = 1): v = silu_s(g) * u, the same expression (MUT 0), still written to B_fsw.
// Expert range G_E0/G_NE is untouched (the expert kernels are unchanged).
static int G_EXPF2 = 0;
__global__ __launch_bounds__(256) void k_e_quant8k(const float *x, const float *g, const float *u, float *ysw, int fuse, float *d, int8_t *q, int16_t *bs) {
    const int b = blockIdx.x, t = threadIdx.x, idx = b * 256 + t, lane = t & 63, wv = t >> 6;
    float v; if (fuse) { v = silu_s(g[idx]) * u[idx]; ysw[idx] = v; } else v = x[idx];
    const float ax = fabsf(v); float ca = ax > 0.0f ? ax : 0.0f; int ci = ax > 0.0f ? t : 1 << 20;
    for (int m = 1; m < 64; m <<= 1) { const float oa = __shfl_xor(ca, m); const int oi = __shfl_xor(ci, m); if (oa > ca || (oa == ca && oi < ci)) { ca = oa; ci = oi; } }
    __shared__ float SA[4]; __shared__ int SI[4]; __shared__ float SV[256];
    SV[t] = v; if (lane == 0) { SA[wv] = ca; SI[wv] = ci; }
    __syncthreads();
    float ba = SA[0]; int bi = SI[0]; for (int k = 1; k < 4; k++) if (SA[k] > ba || (SA[k] == ba && SI[k] < bi)) { ba = SA[k]; bi = SI[k]; }
    int8_t *qb = q + (size_t)b * 256;
    if (!(ba > 0.0f)) { qb[t] = 0; if (t < 16) bs[b * 16 + t] = 0; if (t == 0) d[b] = 0; return; }   // serial: amax == 0
    const float mx = SV[bi]; const float iscale = __fdiv_rn(-127.f, mx);
    const int qi = min(127, nearest_int(iscale * v)); const int8_t qq = (int8_t)qi; qb[t] = qq;
    int s = (int)qq; for (int m = 1; m < 16; m <<= 1) s += __shfl_xor(s, m);
    if ((t & 15) == 0) bs[b * 16 + (t >> 4)] = (int16_t)s;
    if (t == 0) d[b] = __fdiv_rn(1.0f, iscale);
}

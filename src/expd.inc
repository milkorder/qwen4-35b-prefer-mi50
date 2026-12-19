// expd.inc - speed session 105 (2026-12-17): env EXPD=1. Decode routed-expert DOWN (dec_exp_down lap, 0.92 ms/token) with all global loads first.
// - Q5_K down layers (16): k_e_q45k<2, 1> (expf.inc) loads the scale bytes with global_load_ubyte + waits (2 serial rounds), the q8_K block sums
//   (dwordx2) + wait, and in the float phase "s_load yd[ii] -> wait; global_load_ushort d / dmin -> wait -> fmac" for its 2 superblocks.
//   EXPD=1 runs k_e_q45k3<2, 1> (expf5.inc, S104) instead: same grid (2048 / 16, 8, 1), 4 rows per wave; its integer phase is k_e_q45k2's
//   (S59: the Q5_K min-term sum (p0 + p1) + (p2 + p3) formed by 2 xor shuffles, exact integer = the same value k_e_q45k<2,1> builds) and the
//   float phase is identical -> bit-identical.
// - Q6_K down layers (24): k_e_q6k2 loads the two superblock d halves and yd[0..1] only after the shuffle reduction (lane t == 0: one more
//   serial round trip per wave). k_e_q6k3 loads them up front into registers; everything else is k_e_q6k2's code -> bit-identical.
// Expert range e0 / ne unchanged.
static int G_EXPD = 0;
__global__ __launch_bounds__(256) void k_e_q6k3(const uint8_t *W, size_t rb, size_t estride, int N, const float *yd, const int8_t *yq, int xs, const int *ids, float *out, int e0, int ne) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, g = lane >> 5, t = lane & 31, s = blockIdx.y;
    const int n = (blockIdx.x * 4 + wv) * 2 + g;
    const int e = ids[s];
    if (e < e0 || e >= e0 + ne) { if (t == 0) out[(size_t)s * N + n] = 0.f; return; }
    const uint8_t *row = W + (size_t)e * estride + (size_t)n * rb;
    yd += (size_t)s * (xs / 256); yq += (size_t)s * xs;
    const uint16_t d0 = rd16(row + 208), d1 = rd16(row + 210 + 208); const float y0 = yd[0], y1 = yd[1]; uint32_t d0x; float y0x, y1x;
    const int i = t >> 4, sub = t & 15, h = sub >> 3, l0 = 4 * (sub & 7);
    const uint8_t *xb = row + i * 210; const uint8_t *QL = xb + 64 * h, *QH = xb + 128 + 32 * h; const int8_t *SC = (const int8_t *)(xb + 192) + 8 * h;
    const uint32_t qa = ld4a2(QL + l0), qb = ld4a2(QL + 32 + l0), qh = ld4a2(QH + l0);
    uint32_t q[4]; q[0] = (qa & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4); q[1] = (qb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4);
    q[2] = ((qa >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4); q[3] = ((qb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);
    const int8_t *q8 = yq + i * 256 + 128 * h + l0; const int is = l0 >> 4; int v = 0;
    for (int qu = 0; qu < 4; qu++) { const int x = *(const int *)(q8 + 32 * qu);
        v += (int)SC[is + 2 * qu] * (__builtin_amdgcn_sdot4((int)q[qu], x, 0, false) - 32 * __builtin_amdgcn_sdot4(0x01010101, x, 0, false)); }
    { uint32_t dd = (uint32_t)d0 | ((uint32_t)d1 << 16); float yy0 = y0, yy1 = y1; asm volatile("" : "+v"(dd), "+v"(yy0), "+v"(yy1)); d0x = dd; y0x = yy0; y1x = yy1; }   // keep the d / yd loads with the others (no code)
    for (int m = 1; m < 16; m <<= 1) v += __shfl_xor(v, m);
    const int I0 = __shfl(v, g * 32), I1 = __shfl(v, g * 32 + 16);
    if (t == 0) { float acc = 0; acc = fmaf(y0x * h2f((uint16_t)(d0x & 0xFFFFu)), (float)I0, acc); acc = fmaf(y1x * h2f((uint16_t)(d0x >> 16)), (float)I1, acc); out[(size_t)s * N + n] = acc; }
}

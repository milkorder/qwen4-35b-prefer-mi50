// expf5.inc - speed session 104 (2026-12-17): env EXPF5=1. Decode routed-expert gate+up k_e_q45k3<8, Q5> = k_e_q45k2 (expf4.inc, S59) with every
// global load issued before the integer and float phases. k_e_q45k2's ISA: after the 14 weight/activation dword loads, the scale bytes come as
// global_load_ubyte with waits (2 serial rounds), the q8_K block sums (dwordx2) another wait, and the float phase loops over the 8 superblocks
// with "s_load yd[ii] -> wait; global_load_ushort d / dmin -> wait -> fmac" = 8 more serial round trips per wave (~11 in total).
// k_e_q45k3: the 12 scale bytes are read as 3 dwords (xb + 4 is 4-byte aligned: rb = 8 * 144 / 176) and unpacked into the same byte array;
// the 2 block-sum pairs are loaded unconditionally (valid address) and used only where l < 4 as before; the 8 superblock d / dmin halves this
// lane needs (offset 0 for lanes 0..7, 2 for the rest) and the 8 yd values are loaded into registers up front. Same integer expressions,
// same shuffles, same d = yd * h2f(..) / dmin = -yd * h2f(..), same fmaf order, same final sums -> bit-identical. Expert range e0 / ne kept.
static int G_EXPF5 = 0;
template <int NB, int Q5>
__global__ __launch_bounds__(256) void k_e_q45k3(const uint8_t *W0, const uint8_t *W1, size_t rb, size_t estride, int N, const float *yd, const int8_t *yq, const int16_t *ybs, int xs,
                                                const int *ids, float *out0, float *out1, int e0, int ne) {
    constexpr int T = NB * 8, RPW = 64 / T, BPB = Q5 ? 176 : 144;
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, g = lane / T, ll = lane % T, s = blockIdx.y;
    const int n = (blockIdx.x * 4 + wv) * RPW + g;
    const uint8_t *W = blockIdx.z ? W1 : W0; float *out = blockIdx.z ? out1 : out0;
    const int e = ids[s];
    if (e < e0 || e >= e0 + ne) { if (ll == 0) out[(size_t)s * N + n] = 0.f; return; }
    const uint8_t *row = W + (size_t)e * estride + (size_t)n * rb;
    yd += (size_t)s * (xs / 256); yq += (size_t)s * xs; ybs += (size_t)s * (xs / 16);
    const int i = ll >> 3, l = ll & 7; const uint8_t *xb = row + i * BPB; const uint8_t *qs = xb + (Q5 ? 48 : 16), *qh = xb + 16; const int8_t *q8 = yq + i * 256;
    // ---- all loads first
    const uint32_t qhw = Q5 ? *(const uint32_t *)(qh + 4 * l) : 0u;
    uint32_t wq[4]; int xl[4], xh[4];
#pragma unroll
    for (int j = 0; j < 4; j++) { wq[j] = *(const uint32_t *)(qs + j * 32 + 4 * l); xl[j] = *(const int *)(q8 + j * 64 + 4 * l); xh[j] = *(const int *)(q8 + j * 64 + 32 + 4 * l); }
    const uint32_t s0w = *(const uint32_t *)(xb + 4), s1w = *(const uint32_t *)(xb + 8), s2w = *(const uint32_t *)(xb + 12);
    const int mq = l & 3; const int bsa = ybs[i * 16 + 4 * mq], bsb = ybs[i * 16 + 4 * mq + 1], bsc = ybs[i * 16 + 4 * mq + 2], bsd = ybs[i * 16 + 4 * mq + 3];
    const int doff = ll < 8 ? 0 : 2; uint16_t dh[NB]; float yv[NB];
#pragma unroll
    for (int ii = 0; ii < NB; ii++) { dh[ii] = rd16(row + ii * BPB + doff); yv[ii] = yd[ii]; }
    uint8_t sb[12];
#pragma unroll
    for (int k = 0; k < 4; k++) { sb[k] = (uint8_t)(s0w >> (8 * k)); sb[4 + k] = (uint8_t)(s1w >> (8 * k)); sb[8 + k] = (uint8_t)(s2w >> (8 * k)); }
    // ---- integer phase (k_e_q45k2's expressions)
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const uint32_t w = wq[j];
        uint32_t lo4 = w & 0x0F0F0F0Fu, hi4 = (w >> 4) & 0x0F0F0F0Fu;
        if (Q5) { lo4 |= ((qhw >> (2 * j)) & 0x01010101u) << 4; hi4 |= ((qhw >> (2 * j + 1)) & 0x01010101u) << 4; }
        const int lo = __builtin_amdgcn_sdot4((int)lo4, xl[j], 0, false);
        const int hi = __builtin_amdgcn_sdot4((int)hi4, xh[j], 0, false);
        int sc0, mn0, sc1, mn1; scale_min_k4(sb, 2 * j, sc0, mn0); scale_min_k4(sb, 2 * j + 1, sc1, mn1);
        sumi += sc0 * lo + sc1 * hi;
    }
    int pr = 0;
    if (l < 4) { int m = l, sa, ma, sbb, mb; scale_min_k4(sb, 2 * m, sa, ma); scale_min_k4(sb, 2 * m + 1, sbb, mb);
        int t0 = bsa + bsb, t1 = bsc + bsd; pr = ma * t0 + mb * t1; }
    int pq = pr;
    if (Q5) { pq = pq + __shfl_xor(pq, 1); pq = pq + __shfl_xor(pq, 2); }
    float acc = 0.f;
#pragma unroll
    for (int ii = 0; ii < NB; ii++) {
        const int base = g * T + ii * 8;
        const int si = __shfl(sumi, base + l), pm = __shfl(pq, base + (Q5 ? 0 : (ll & 3)));
        if (ll < 8) { float d = yv[ii] * h2f(dh[ii]); acc = fmaf(d, (float)si, acc); }
        else if (!Q5 && ll < 12) { float dmin = -yv[ii] * h2f(dh[ii]); acc = fmaf(dmin, (float)pm, acc); }
        else if (Q5 && ll == 8) { float dmin = -yv[ii] * h2f(dh[ii]); acc = fmaf(dmin, (float)pm, acc); }
    }
    float A[8]; for (int k = 0; k < 8; k++) A[k] = __shfl(acc, g * T + k);
    const float m0 = __shfl(acc, g * T + 8), m1 = __shfl(acc, g * T + 9), m2 = __shfl(acc, g * T + 10), m3 = __shfl(acc, g * T + 11);
    if (ll == 0) { float r; if (!Q5) { float a0 = m0 + m2, a1 = m1 + m3; r = hsum8(A) + (a0 + a1); } else r = hsum8(A) + m0; out[(size_t)s * N + n] = r; }
}

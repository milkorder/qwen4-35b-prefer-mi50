// expf4.inc - speed session 59 (2026-12-17): decode routed-expert gate+up (k_e_q45k<8, Q5>) with fewer cross-lane shuffles, env EXPF4=1.
// Inspection: gate+up already one launch for both matrices and all 8 slots (grid 128 x 8 x 2, 1 row per wave, 8 superblocks x 8 lanes),
// 30/31 VGPR (8 waves/SIMD), no LDS, no spills; swiglu + q8_K for down already fused (k_e_quant8k, S31). ISA per kernel: 52 / 49 ds_bpermute,
// ~15 global_load_dword, 9 / 16 global_load_ushort, 8 v_dot4. The float phase did 5 shuffles per superblock (sumi + p0..p3) = 40 per wave.
// k_e_q45k2: identical except the float phase: one shuffle of sumi and one of the min-product term per superblock. Q4_K: lanes 8..11 read pr
// from lane base + (ll & 3) (= p0..p3, the same value they picked before). Q5_K: (p0 + p1) + (p2 + p3) is summed in the source group first
// by two xor-shuffles (integer, exact in any order; the same int as before), lane 8 reads it from lane base. Every float op is unchanged
// (same fmaf chains per lane over superblocks in order, same final shuffles, hsum8 and adds) -> bit-identical.
static int G_EXPF4 = 0;
template <int NB, int Q5>
__global__ __launch_bounds__(256) void k_e_q45k2(const uint8_t *W0, const uint8_t *W1, size_t rb, size_t estride, int N, const float *yd, const int8_t *yq, const int16_t *ybs, int xs,
                                                const int *ids, float *out0, float *out1, int e0, int ne) {
    constexpr int T = NB * 8, RPW = 64 / T, BPB = Q5 ? 176 : 144;
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, g = lane / T, ll = lane % T, s = blockIdx.y;
    const int n = (blockIdx.x * 4 + wv) * RPW + g;   // host checks N % (4 * RPW) == 0
    const uint8_t *W = blockIdx.z ? W1 : W0; float *out = blockIdx.z ? out1 : out0;
    const int e = ids[s];
    if (e < e0 || e >= e0 + ne) { if (ll == 0) out[(size_t)s * N + n] = 0.f; return; }   // uniform per block
    const uint8_t *row = W + (size_t)e * estride + (size_t)n * rb;
    yd += (size_t)s * (xs / 256); yq += (size_t)s * xs; ybs += (size_t)s * (xs / 16);
    const int i = ll >> 3, l = ll & 7; const uint8_t *xb = row + i * BPB; const uint8_t *qs = xb + (Q5 ? 48 : 16), *qh = xb + 16; const int8_t *q8 = yq + i * 256;
    int sumi = 0; const uint32_t qhw = Q5 ? *(const uint32_t *)(qh + 4 * l) : 0u;
    for (int j = 0; j < 4; j++) {
        const uint32_t w = *(const uint32_t *)(qs + j * 32 + 4 * l);
        uint32_t lo4 = w & 0x0F0F0F0Fu, hi4 = (w >> 4) & 0x0F0F0F0Fu;
        if (Q5) { lo4 |= ((qhw >> (2 * j)) & 0x01010101u) << 4; hi4 |= ((qhw >> (2 * j + 1)) & 0x01010101u) << 4; }
        const int lo = __builtin_amdgcn_sdot4((int)lo4, *(const int *)(q8 + j * 64 + 4 * l), 0, false);
        const int hi = __builtin_amdgcn_sdot4((int)hi4, *(const int *)(q8 + j * 64 + 32 + 4 * l), 0, false);
        int sc0, mn0, sc1, mn1; scale_min_k4(xb + 4, 2 * j, sc0, mn0); scale_min_k4(xb + 4, 2 * j + 1, sc1, mn1);
        sumi += sc0 * lo + sc1 * hi;
    }
    int pr = 0;
    if (l < 4) { int m = l, sa, ma, sb, mb; scale_min_k4(xb + 4, 2 * m, sa, ma); scale_min_k4(xb + 4, 2 * m + 1, sb, mb);
        int s0 = ybs[i * 16 + 4 * m] + ybs[i * 16 + 4 * m + 1], s1 = ybs[i * 16 + 4 * m + 2] + ybs[i * 16 + 4 * m + 3]; pr = ma * s0 + mb * s1; }
    int pq = pr;   // Q5: lane l == 0 of each superblock gets (p0 + p1) + (p2 + p3) (exact integer; lanes l >= 4 hold pr = 0)
    if (Q5) { pq = pq + __shfl_xor(pq, 1); pq = pq + __shfl_xor(pq, 2); }
    float acc = 0.f;
#pragma unroll
    for (int ii = 0; ii < NB; ii++) {
        const int base = g * T + ii * 8;
        const int si = __shfl(sumi, base + l), pm = __shfl(pq, base + (Q5 ? 0 : (ll & 3)));   // 2 shuffles per superblock (was 5)
        if (ll < 8) { float d = yd[ii] * h2f(rd16(row + ii * BPB)); acc = fmaf(d, (float)si, acc); }
        else if (!Q5 && ll < 12) { float dmin = -yd[ii] * h2f(rd16(row + ii * BPB + 2)); acc = fmaf(dmin, (float)pm, acc); }
        else if (Q5 && ll == 8) { float dmin = -yd[ii] * h2f(rd16(row + ii * BPB + 2)); acc = fmaf(dmin, (float)pm, acc); }
    }
    float A[8]; for (int k = 0; k < 8; k++) A[k] = __shfl(acc, g * T + k);
    const float m0 = __shfl(acc, g * T + 8), m1 = __shfl(acc, g * T + 9), m2 = __shfl(acc, g * T + 10), m3 = __shfl(acc, g * T + 11);
    if (ll == 0) { float r; if (!Q5) { float a0 = m0 + m2, a1 = m1 + m3; r = hsum8(A) + (a0 + a1); } else r = hsum8(A) + m0; out[(size_t)s * N + n] = r; }
}

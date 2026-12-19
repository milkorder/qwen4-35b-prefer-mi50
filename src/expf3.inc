// expf3.inc - speed session 49 (2026-12-17): decode routed expert gate+up (experts_fast1), env EXPF3 (1 = 2 rows per wave, 2 = 4 rows per wave).
// k_e_q45k<8, Q5> (expf.inc): one 64-lane wave per output row (lane = superblock i = lane >> 3, sub-lane l = lane & 7), 4 rows per block,
// grid (128, 8 slots, 2 = gate/up). Per row: integer sumi per lane (sdot4, exact), integer min-sum pr on lanes l < 4, then lanes 0..7 run
// 8 fmaf chains over the superblocks ii = 0..7 (acc = fmaf(yd[ii] * d_ii, (float)si, acc)), lanes 8..11 (Q4_K) the 4 dmin chains /
// lane 8 (Q5_K) one dmin chain, then hsum8 + the final adds on lane 0.
// k_e_q45k_r<Q5, R>: one wave computes R consecutive rows. The activation words (8 dwords per lane) and the block sums are loaded once and
// reused for the R rows; phase 1 computes sumi[r] / pr[r] for all R rows (all weight loads issued together), phase 2 runs, per row, the
// SAME shuffle + fmaf chain code with the same lanes and the same order, and lane 0 writes the row. Per-row arithmetic is unchanged.
// Expert range [G_E0, G_E0 + G_NE) honoured exactly as before (rows of out-of-range slots are written 0). N % (4 * R) == 0 (N = 512).
static int G_EXPF3 = 0;
template <int Q5, int R>
__global__ __launch_bounds__(256) void k_e_q45k_r(const uint8_t *W0, const uint8_t *W1, size_t rb, size_t estride, int N, const float *yd, const int8_t *yq, const int16_t *ybs, int xs,
                                                  const int *ids, float *out0, float *out1, int e0, int ne) {
    constexpr int BPB = Q5 ? 176 : 144;
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, s = blockIdx.y;
    const int n0 = (blockIdx.x * 4 + wv) * R;
    const uint8_t *W = blockIdx.z ? W1 : W0; float *out = blockIdx.z ? out1 : out0;
    const int e = ids[s];
    if (e < e0 || e >= e0 + ne) { if (lane < R) out[(size_t)s * N + n0 + lane] = 0.f; return; }   // uniform per block
    yd += (size_t)s * (xs / 256); yq += (size_t)s * xs; ybs += (size_t)s * (xs / 16);
    const int i = lane >> 3, l = lane & 7; const int8_t *q8 = yq + i * 256;
    int xlo[4], xhi[4];
    for (int j = 0; j < 4; j++) { xlo[j] = *(const int *)(q8 + j * 64 + 4 * l); xhi[j] = *(const int *)(q8 + j * 64 + 32 + 4 * l); }
    int s0 = 0, s1 = 0; if (l < 4) { const int m = l; s0 = ybs[i * 16 + 4 * m] + ybs[i * 16 + 4 * m + 1]; s1 = ybs[i * 16 + 4 * m + 2] + ybs[i * 16 + 4 * m + 3]; }
    int sumi[R], pr[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        const uint8_t *row = W + (size_t)e * estride + (size_t)(n0 + r) * rb;
        const uint8_t *xb = row + i * BPB; const uint8_t *qs = xb + (Q5 ? 48 : 16), *qh = xb + 16;
        int sm = 0; const uint32_t qhw = Q5 ? *(const uint32_t *)(qh + 4 * l) : 0u;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint32_t w = *(const uint32_t *)(qs + j * 32 + 4 * l);
            uint32_t lo4 = w & 0x0F0F0F0Fu, hi4 = (w >> 4) & 0x0F0F0F0Fu;
            if (Q5) { lo4 |= ((qhw >> (2 * j)) & 0x01010101u) << 4; hi4 |= ((qhw >> (2 * j + 1)) & 0x01010101u) << 4; }
            const int lo = __builtin_amdgcn_sdot4((int)lo4, xlo[j], 0, false);
            const int hi = __builtin_amdgcn_sdot4((int)hi4, xhi[j], 0, false);
            int sc0, mn0, sc1, mn1; scale_min_k4(xb + 4, 2 * j, sc0, mn0); scale_min_k4(xb + 4, 2 * j + 1, sc1, mn1);
            sm += sc0 * lo + sc1 * hi;
        }
        sumi[r] = sm;
        int p = 0;
        if (l < 4) { int m = l, sa, ma, sb, mb; scale_min_k4(xb + 4, 2 * m, sa, ma); scale_min_k4(xb + 4, 2 * m + 1, sb, mb); p = ma * s0 + mb * s1; }
        pr[r] = p;
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        const uint8_t *row = W + (size_t)e * estride + (size_t)(n0 + r) * rb;
        float acc = 0.f;
        for (int ii = 0; ii < 8; ii++) {
            const int base = ii * 8;
            const int si = __shfl(sumi[r], base + l), p0 = __shfl(pr[r], base), p1 = __shfl(pr[r], base + 1), p2 = __shfl(pr[r], base + 2), p3 = __shfl(pr[r], base + 3);
            if (lane < 8) { float d = yd[ii] * h2f(rd16(row + ii * BPB)); acc = fmaf(d, (float)si, acc); }
            else if (!Q5 && lane < 12) { const int m = lane - 8; const int pm = m == 0 ? p0 : m == 1 ? p1 : m == 2 ? p2 : p3;
                float dmin = -yd[ii] * h2f(rd16(row + ii * BPB + 2)); acc = fmaf(dmin, (float)pm, acc); }
            else if (Q5 && lane == 8) { float dmin = -yd[ii] * h2f(rd16(row + ii * BPB + 2)); int hs = (p0 + p1) + (p2 + p3); acc = fmaf(dmin, (float)hs, acc); }
        }
        float A[8]; for (int k = 0; k < 8; k++) A[k] = __shfl(acc, k);
        const float m0 = __shfl(acc, 8), m1 = __shfl(acc, 9), m2 = __shfl(acc, 10), m3 = __shfl(acc, 11);
        if (lane == 0) { float rr; if (!Q5) { float a0 = m0 + m2, a1 = m1 + m3; rr = hsum8(A) + (a0 + a1); } else rr = hsum8(A) + m0; out[(size_t)s * N + n0 + r] = rr; }
    }
}
// returns true when it launched (decode gate+up, K = 2048, N = 512)
static bool expf3_gu(int tg, DW &wg, DW &wu, size_t esg) {
    if (G_EXPF3 != 1 && G_EXPF3 != 2) return false;
    if (G_EXPF3 == 1) { if (tg == 12) hipLaunchKernelGGL((k_e_q45k_r<0, 2>), dim3(512 / 8, 8, 2), dim3(256), 0, 0, wg.d, wu.d, wg.rb, esg, 512, ACT_DK, ACT_Q, ACT_BS, 0, B_ftk, B_fg, B_fu, G_E0, G_NE);
                        else          hipLaunchKernelGGL((k_e_q45k_r<1, 2>), dim3(512 / 8, 8, 2), dim3(256), 0, 0, wg.d, wu.d, wg.rb, esg, 512, ACT_DK, ACT_Q, ACT_BS, 0, B_ftk, B_fg, B_fu, G_E0, G_NE); }
    else              { if (tg == 12) hipLaunchKernelGGL((k_e_q45k_r<0, 4>), dim3(512 / 16, 8, 2), dim3(256), 0, 0, wg.d, wu.d, wg.rb, esg, 512, ACT_DK, ACT_Q, ACT_BS, 0, B_ftk, B_fg, B_fu, G_E0, G_NE);
                        else          hipLaunchKernelGGL((k_e_q45k_r<1, 4>), dim3(512 / 16, 8, 2), dim3(256), 0, 0, wg.d, wu.d, wg.rb, esg, 512, ACT_DK, ACT_Q, ACT_BS, 0, B_ftk, B_fg, B_fu, G_E0, G_NE); }
    return true;
}

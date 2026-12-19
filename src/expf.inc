// expf.inc - 2026-12-16 session 14: GPU-resident single-token routed experts, env EXPF=1, used only when n == 1 (decode).
// Before: decode ran experts_grouped (prefill tiles) with a device->host copy of the top-8 ids and 5 host->device copies per layer.
// Now: the kernels read the 8 expert ids (B_ftk) on the card; no copies, no host syncs. Expert range [G_E0, G_E0+G_NE) (tensor-split rule):
// slots whose expert is outside the range write 0 to their down rows, the same as experts_grouped's partial sums.
// GGUF types (read from the file headers 2026-12-16): gate/up Q4_K in layers 0-23, Q5_K in 24-40; down Q5_K in 0-15 (+40), Q6_K in 16-39.
// Bit-exactness: same activation quantisation (q8_K, mut 0) as glin / experts_grouped; integer sums exact (sdot4); every float op is the same
// expression in the same order as k_mv_q45k / k_mv_q6k (= what grp.inc reproduces): per-lane fmaf chains over superblocks, min chains, hsum8 and final adds.
static int G_EXPF = 0;
template <int NB, int Q5>
__global__ __launch_bounds__(256) void k_e_q45k(const uint8_t *W0, const uint8_t *W1, size_t rb, size_t estride, int N, const float *yd, const int8_t *yq, const int16_t *ybs, int xs,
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
    float acc = 0.f;
    for (int ii = 0; ii < NB; ii++) {
        const int base = g * T + ii * 8;
        const int si = __shfl(sumi, base + l), p0 = __shfl(pr, base), p1 = __shfl(pr, base + 1), p2 = __shfl(pr, base + 2), p3 = __shfl(pr, base + 3);
        if (ll < 8) { float d = yd[ii] * h2f(rd16(row + ii * BPB)); acc = fmaf(d, (float)si, acc); }
        else if (!Q5 && ll < 12) { const int m = ll - 8; const int pm = m == 0 ? p0 : m == 1 ? p1 : m == 2 ? p2 : p3;
            float dmin = -yd[ii] * h2f(rd16(row + ii * BPB + 2)); acc = fmaf(dmin, (float)pm, acc); }
        else if (Q5 && ll == 8) { float dmin = -yd[ii] * h2f(rd16(row + ii * BPB + 2)); int hs = (p0 + p1) + (p2 + p3); acc = fmaf(dmin, (float)hs, acc); }
    }
    float A[8]; for (int k = 0; k < 8; k++) A[k] = __shfl(acc, g * T + k);
    const float m0 = __shfl(acc, g * T + 8), m1 = __shfl(acc, g * T + 9), m2 = __shfl(acc, g * T + 10), m3 = __shfl(acc, g * T + 11);
    if (ll == 0) { float r; if (!Q5) { float a0 = m0 + m2, a1 = m1 + m3; r = hsum8(A) + (a0 + a1); } else r = hsum8(A) + m0; out[(size_t)s * N + n] = r; }
}
// Q6_K down, K = 512 (2 superblocks): 2 rows per wavefront, 16 lanes per superblock as k_mv_q6kf.
__global__ __launch_bounds__(256) void k_e_q6k2(const uint8_t *W, size_t rb, size_t estride, int N, const float *yd, const int8_t *yq, int xs, const int *ids, float *out, int e0, int ne) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, g = lane >> 5, t = lane & 31, s = blockIdx.y;
    const int n = (blockIdx.x * 4 + wv) * 2 + g;
    const int e = ids[s];
    if (e < e0 || e >= e0 + ne) { if (t == 0) out[(size_t)s * N + n] = 0.f; return; }
    const uint8_t *row = W + (size_t)e * estride + (size_t)n * rb;
    yd += (size_t)s * (xs / 256); yq += (size_t)s * xs;
    const int i = t >> 4, sub = t & 15, h = sub >> 3, l0 = 4 * (sub & 7);
    const uint8_t *xb = row + i * 210; const uint8_t *QL = xb + 64 * h, *QH = xb + 128 + 32 * h; const int8_t *SC = (const int8_t *)(xb + 192) + 8 * h;
    const uint32_t qa = ld4a2(QL + l0), qb = ld4a2(QL + 32 + l0), qh = ld4a2(QH + l0);
    uint32_t q[4]; q[0] = (qa & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4); q[1] = (qb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4);
    q[2] = ((qa >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4); q[3] = ((qb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);
    const int8_t *q8 = yq + i * 256 + 128 * h + l0; const int is = l0 >> 4; int v = 0;
    for (int qu = 0; qu < 4; qu++) { const int x = *(const int *)(q8 + 32 * qu);
        v += (int)SC[is + 2 * qu] * (__builtin_amdgcn_sdot4((int)q[qu], x, 0, false) - 32 * __builtin_amdgcn_sdot4(0x01010101, x, 0, false)); }
    for (int m = 1; m < 16; m <<= 1) v += __shfl_xor(v, m);
    const int I0 = __shfl(v, g * 32), I1 = __shfl(v, g * 32 + 16);
    if (t == 0) { float acc = 0; acc = fmaf(yd[0] * h2f(rd16(row + 208)), (float)I0, acc); acc = fmaf(yd[1] * h2f(rd16(row + 210 + 208)), (float)I1, acc); out[(size_t)s * N + n] = acc; }
}
static bool experts_fast1(const std::string &p) { q8qd_clear();
    if (G_MUT) return false;
    DW &wg = getW(p + "ffn_gate_exps.weight"), &wu = getW(p + "ffn_up_exps.weight"), &wd = getW(p + "ffn_down_exps.weight");
    const int tg = wg.t->type, td = wd.t->type;
    if (wu.t->type != tg || (tg != 12 && tg != 13) || wg.K != 2048 || wg.N != 512 || wu.K != 2048 || wu.N != 512 || wg.rb != wu.rb || wd.K != 512 || wd.N != 2048 || (td != 13 && td != 14)) return false;
    if (G_EXPF2 == 1) hipLaunchKernelGGL(k_e_quant8k, dim3(8), dim3(256), 0, 0, B_mixed2, (const float *)nullptr, (const float *)nullptr, (float *)nullptr, 0, ACT_DK, ACT_Q, ACT_BS); else   // session 31
    hipLaunchKernelGGL(k_quant_q8_K, dim3(1), dim3(64), 0, 0, B_mixed2, 8, ACT_DK, ACT_Q, ACT_BS, 0);
    pp_lap(PP_E1Q);   // session 31 sub-laps (PROF only)
    const size_t esg = (size_t)wg.N * wg.rb;
    if (G_EXPF5 == 1 && tg == 12) hipLaunchKernelGGL((k_e_q45k3<8, 0>), dim3(512 / 4, 8, 2), dim3(256), 0, 0, wg.d, wu.d, wg.rb, esg, 512, ACT_DK, ACT_Q, ACT_BS, 0, B_ftk, B_fg, B_fu, G_E0, G_NE); else   // session 104
    if (G_EXPF5 == 1) hipLaunchKernelGGL((k_e_q45k3<8, 1>), dim3(512 / 4, 8, 2), dim3(256), 0, 0, wg.d, wu.d, wg.rb, esg, 512, ACT_DK, ACT_Q, ACT_BS, 0, B_ftk, B_fg, B_fu, G_E0, G_NE); else
    if (G_EXPF4 == 1 && tg == 12) hipLaunchKernelGGL((k_e_q45k2<8, 0>), dim3(512 / 4, 8, 2), dim3(256), 0, 0, wg.d, wu.d, wg.rb, esg, 512, ACT_DK, ACT_Q, ACT_BS, 0, B_ftk, B_fg, B_fu, G_E0, G_NE); else   // session 59
    if (G_EXPF4 == 1) hipLaunchKernelGGL((k_e_q45k2<8, 1>), dim3(512 / 4, 8, 2), dim3(256), 0, 0, wg.d, wu.d, wg.rb, esg, 512, ACT_DK, ACT_Q, ACT_BS, 0, B_ftk, B_fg, B_fu, G_E0, G_NE); else
    if (expf3_gu(tg, wg, wu, esg)) {} else   // session 49
    if (tg == 12) hipLaunchKernelGGL((k_e_q45k<8, 0>), dim3(512 / 4, 8, 2), dim3(256), 0, 0, wg.d, wu.d, wg.rb, esg, 512, ACT_DK, ACT_Q, ACT_BS, 0, B_ftk, B_fg, B_fu, G_E0, G_NE);
    else          hipLaunchKernelGGL((k_e_q45k<8, 1>), dim3(512 / 4, 8, 2), dim3(256), 0, 0, wg.d, wu.d, wg.rb, esg, 512, ACT_DK, ACT_Q, ACT_BS, 0, B_ftk, B_fg, B_fu, G_E0, G_NE);
    pp_lap(PP_E1GU);
    if (G_EXPF2 == 1) hipLaunchKernelGGL(k_e_quant8k, dim3(16), dim3(256), 0, 0, (const float *)nullptr, B_fg, B_fu, B_fsw, 1, ACT_DK, ACT_Q, ACT_BS); else { // session 31: swiglu folded in
    hipLaunchKernelGGL(k_swiglu, dim3(16), dim3(256), 0, 0, B_fg, B_fu, B_fsw, 4096, G_MUT);
    hipLaunchKernelGGL(k_quant_q8_K, dim3(1), dim3(64), 0, 0, B_fsw, 16, ACT_DK, ACT_Q, ACT_BS, 0); }
    pp_lap(PP_E1SQ);
    const size_t esd = (size_t)wd.N * wd.rb;
    if (G_EXPD == 1 && td == 13) hipLaunchKernelGGL((k_e_q45k3<2, 1>), dim3(2048 / 16, 8, 1), dim3(256), 0, 0, wd.d, wd.d, wd.rb, esd, 2048, ACT_DK, ACT_Q, ACT_BS, 512, B_ftk, B_fdn, B_fdn, G_E0, G_NE); else   // session 105
    if (G_EXPD == 1) hipLaunchKernelGGL(k_e_q6k3, dim3(2048 / 8, 8), dim3(256), 0, 0, wd.d, wd.rb, esd, 2048, ACT_DK, ACT_Q, 512, B_ftk, B_fdn, G_E0, G_NE); else
    if (td == 13) hipLaunchKernelGGL((k_e_q45k<2, 1>), dim3(2048 / 16, 8, 1), dim3(256), 0, 0, wd.d, wd.d, wd.rb, esd, 2048, ACT_DK, ACT_Q, ACT_BS, 512, B_ftk, B_fdn, B_fdn, G_E0, G_NE);
    else          hipLaunchKernelGGL(k_e_q6k2, dim3(2048 / 8, 8), dim3(256), 0, 0, wd.d, wd.rb, esd, 2048, ACT_DK, ACT_Q, 512, B_ftk, B_fdn, G_E0, G_NE);
    pp_lap(PP_E1DN);
    hipLaunchKernelGGL(k_moe_sum, dim3(8), dim3(256), 0, 0, B_fdn, B_fwn, B_fmoe);
    CK(hipGetLastError());
    return true;
}

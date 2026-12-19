// grpf6.inc - speed session 82 (2026-12-17): grouped routed-expert gate + up + SwiGLU in one kernel, env GRPF=6 (prefill experts_grouped).
// GRPF=5 ran k_mmg_q45k_u twice (gate -> B_fg, up -> B_fu, each staging the same 16-pair activations) and then k_swiglu_mb (B_fg, B_fu -> B_fsw).
// k_mmg_q45k_gu: block = 32 gate rows (block rows 0-31) + the same 32 up rows (block rows 32-63) x 16 pairs; grid (nt, N / 32) = the same
// block count as the two launches. Activations staged once per block. Each row's math is k_mmg_q45k_u's (same unpack, same sums, same fmaf,
// same final adds -> the same gate / up floats). Lane r and r + 32 of a wave hold gate / up of the same row and pairs; __shfl_xor(., 32)
// brings up to the gate lane, which writes the k_swiglu_mb expression (mut == 9 ? silu_s(u) * g : silu_s(g) * u) to B_fsw at the same index.
// B_fg / B_fu are not written (nothing else reads them in prefill). B_fsw of pairs owned by other cards (tensor split) is not written; those
// rows are never read by this card's down tiles (they were garbage-in/garbage-out before too). Needs same type/shape for gate and up, N % 32 == 0.
// exp_down_mm (Q5_K) keeps GRPF=5's k_mmg_q45k_u.
template <int Q5, int MUT1>
__global__ __launch_bounds__(256, 2) void k_mmg_q45k_gu(const uint8_t *Wg, const uint8_t *Wu, size_t rb, size_t estride, int N, int K, const float *yd, const int8_t *yq, const int16_t *ybs, int xs,
        const int *te, const int *tp, const int *tn, const int *pa, const int *po, float *outsw, int mut) {
    constexpr int BPB = Q5 ? 176 : 144, QSO = Q5 ? 48 : 16;
    const int tile = blockIdx.x, n0 = blockIdx.y * 32, tid = threadIdx.x, r = tid & 63, tg = tid >> 6, e = te[tile], p0 = tp[tile], np = tn[tile];
    const int nb = K / 256;
    __shared__ uint32_t UW[64][65];    // row r: [j*16 + l] = LO word l of pair j, [j*16 + 8 + l] = HI word l of pair j (stride 65: no bank conflicts on the row reads)
    __shared__ uint32_t SCW[64][5];    // row r, word m: bytes sc(2m), mn(2m), sc(2m+1), mn(2m+1)
    __shared__ float2 WDM[64];         // row r: (d, dmin)
    __shared__ int XQ[16][64]; __shared__ int XB[16][16]; __shared__ float XD[16];
    float A[4][8], AM[4][4], SM[4];
#pragma unroll
    for (int j = 0; j < 4; j++) { SM[j] = 0.0f;
#pragma unroll
        for (int l = 0; l < 8; l++) A[j][l] = 0.0f;
#pragma unroll
        for (int m = 0; m < 4; m++) AM[j][m] = 0.0f; }
    const int xlp = tid >> 4, xw = tid & 15; const bool xok = xlp < np; const size_t xrow = xok ? (size_t)pa[p0 + xlp] : 0;
    const int slr = tid >> 2, sq = tid & 3, sn = n0 + (slr & 31); const bool sok = sn < N;   // staging: row slr (0-31 gate, 32-63 up), pair sq
    const uint8_t *wbase = (slr < 32 ? Wg : Wu) + (size_t)e * estride;
    for (int i = 0; i < nb; i++) {
        { const uint8_t *rp = wbase + (size_t)(sok ? sn : 0) * rb + (size_t)i * BPB;
          uint4 qa = make_uint4(0u, 0u, 0u, 0u), qb = qa, ha = qa, hb = qa, hd = qa;
          if (sok) { qa = *(const uint4 *)(rp + QSO + 32 * sq); qb = *(const uint4 *)(rp + QSO + 32 * sq + 16);
              if (Q5) { ha = *(const uint4 *)(rp + 16); hb = *(const uint4 *)(rp + 32); }
              if (sq == 0) hd = *(const uint4 *)rp; }
          const uint32_t qw[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w }, hw[8] = { ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w };
          uint32_t *d = &UW[slr][sq * 16];
#pragma unroll
          for (int l = 0; l < 8; l++) { const uint32_t w = qw[l]; uint32_t lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
              if (Q5) { const uint32_t h = hw[l]; lo |= ((h >> (2 * sq)) & 0x01010101u) << 4; hi |= ((h >> (2 * sq + 1)) & 0x01010101u) << 4; }
              d[l] = lo; d[8 + l] = hi; }
          if (sq == 0) { const uint32_t hdw[4] = { hd.x, hd.y, hd.z, hd.w }; uint8_t s[12];
#pragma unroll
              for (int k = 0; k < 12; k++) s[k] = (uint8_t)(hdw[1 + k / 4] >> (8 * (k & 3)));
              WDM[slr] = make_float2(h2f((uint16_t)(hd.x & 0xFFFF)), h2f((uint16_t)(hd.x >> 16)));
#pragma unroll
              for (int m = 0; m < 4; m++) { int sa, ma, sb, mb; scale_min_k4(s, 2 * m, sa, ma); scale_min_k4(s, 2 * m + 1, sb, mb);
                  SCW[slr][m] = (uint32_t)sa | ((uint32_t)ma << 8) | ((uint32_t)sb << 16) | ((uint32_t)mb << 24); } } }
        { int4 q = make_int4(0, 0, 0, 0); if (xok) q = *(const int4 *)(yq + xrow * xs + (size_t)i * 256 + 16 * xw);
          int *d = &XQ[xlp][4 * xw]; d[0] = q.x; d[1] = q.y; d[2] = q.z; d[3] = q.w;
          XB[xlp][xw] = xok ? (int)ybs[xrow * (xs / 16) + (size_t)i * 16 + xw] : 0; }
        if (tid < 16) XD[tid] = tid < np ? yd[(size_t)pa[p0 + tid] * (xs / 256) + i] : 0.0f;
        __syncthreads();
        if (tg * 4 < np) {   // session 72 SK skip (wave-uniform)
        const float2 wdm = WDM[r]; const float wd = wdm.x, wm = wdm.y;
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
            int sumi[4][4];
#pragma unroll
            for (int pp = 0; pp < 4; pp++)
#pragma unroll
                for (int l = 0; l < 4; l++) sumi[pp][l] = 0;
#pragma unroll 1
            for (int j = 0; j < 4; j++) {
                const uint32_t scw = SCW[r][j]; const int sc0 = (int)(scw & 0xFF), sc1 = (int)((scw >> 16) & 0xFF);
                uint32_t LO[4], HI[4];
#pragma unroll
                for (int l4 = 0; l4 < 4; l4++) { LO[l4] = UW[r][j * 16 + hf * 4 + l4]; HI[l4] = UW[r][j * 16 + 8 + hf * 4 + l4]; }
#pragma unroll
                for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp;
#pragma unroll
                    for (int l4 = 0; l4 < 4; l4++) { const int l = hf * 4 + l4;
                        const int slo = __builtin_amdgcn_sdot4((int)LO[l4], XQ[lp][j * 16 + l], 0, false), shi = __builtin_amdgcn_sdot4((int)HI[l4], XQ[lp][j * 16 + 8 + l], 0, false);
                        sumi[pp][l4] += MUT1 ? __mul24(sc1, slo) + __mul24(sc0, shi) : __mul24(sc0, slo) + __mul24(sc1, shi); } }
            }
#pragma unroll
            for (int pp = 0; pp < 4; pp++) { const float d = XD[tg * 4 + pp] * wd;
#pragma unroll
                for (int l4 = 0; l4 < 4; l4++) A[pp][hf * 4 + l4] = fmaf(d, (float)sumi[pp][l4], A[pp][hf * 4 + l4]); }
        }
        int MA[4], MB[4];
#pragma unroll
        for (int m = 0; m < 4; m++) { const uint32_t scw = SCW[r][m]; MA[m] = (int)((scw >> 8) & 0xFF); MB[m] = (int)(scw >> 24); }
#pragma unroll
        for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp; int PR[4];
#pragma unroll
            for (int m = 0; m < 4; m++) { const int s0 = XB[lp][4 * m] + XB[lp][4 * m + 1], s1 = XB[lp][4 * m + 2] + XB[lp][4 * m + 3]; PR[m] = __mul24(MA[m], s0) + __mul24(MB[m], s1); }
            const float y = XD[lp];
            const float dmin = -y * wm;
            if (!Q5) {
#pragma unroll
                for (int m = 0; m < 4; m++) AM[pp][m] = fmaf(dmin, (float)PR[m], AM[pp][m]); }
            else { const int hs = (PR[0] + PR[1]) + (PR[2] + PR[3]); SM[pp] = fmaf(dmin, (float)hs, SM[pp]); } }
        }
        __syncthreads();
    }
    // epilogue: every lane computes its 4 results exactly as k_mmg_q45k_u; lane r (< 32, gate row n0 + r) takes the up result of the same
    // 4 pairs from lane r + 32 (same wave) and writes the k_swiglu_mb expression to B_fsw at the same index (pair * N + n).
    const int n = n0 + (r & 31);
#pragma unroll
    for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp; float res;
        if (!Q5) { const float a0 = AM[pp][0] + AM[pp][2], a1 = AM[pp][1] + AM[pp][3]; res = hsum8(A[pp]) + (a0 + a1); } else res = hsum8(A[pp]) + SM[pp];
        const float up = __shfl_xor(res, 32, 64);
        if (r < 32 && lp < np && n < N) { const float g = res; outsw[(size_t)po[p0 + lp] * N + n] = mut == 9 ? silu_s(up) * g : silu_s(g) * up; } }
}
static bool grpf6_gu(int q5, const DW &wg, const DW &wu, size_t es, const float *yd, const int8_t *yq, const int16_t *ybs, int xs, int nt, float *outsw, int mut) {
    if (wg.N != wu.N || wg.K != wu.K || wg.rb != wu.rb || wg.t->type != wu.t->type || (wg.N & 31)) return false;
    if ((((uintptr_t)wg.d | (uintptr_t)wu.d | (uintptr_t)wg.rb | (uintptr_t)es | (uintptr_t)yq) & 15) || (xs & 255)) return false;
    dim3 g(nt, wg.N / 32), b(256);
    if (q5) { if (mut == 1) hipLaunchKernelGGL((k_mmg_q45k_gu<1, 1>), g, b, 0, 0, wg.d, wu.d, wg.rb, es, wg.N, wg.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, outsw, mut);
              else hipLaunchKernelGGL((k_mmg_q45k_gu<1, 0>), g, b, 0, 0, wg.d, wu.d, wg.rb, es, wg.N, wg.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, outsw, mut); }
    else    { if (mut == 1) hipLaunchKernelGGL((k_mmg_q45k_gu<0, 1>), g, b, 0, 0, wg.d, wu.d, wg.rb, es, wg.N, wg.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, outsw, mut);
              else hipLaunchKernelGGL((k_mmg_q45k_gu<0, 0>), g, b, 0, 0, wg.d, wu.d, wg.rb, es, wg.N, wg.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, outsw, mut); }
    return true;
}

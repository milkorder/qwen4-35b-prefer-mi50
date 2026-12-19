// grpf10.inc - speed session 128 (2026-12-17): env GRPF=10.
// k_mmg_q45k_m10 = k_mmg_q45k_m9 (grpf9.inc, S117) with strictly bit-exact LDS vectorization & VALU cleanups (0 spills in Q4_K & Q5_K):
//  1) Pad UW[64][65] -> UW[64][68] (16-byte aligned rows, bank-conflict-free for ds_read_b128/ds_write_b128; LDS 24,384 B, still 2 blocks/CU):
//     - Staging unpacks 4 words at a time (qa -> d4[0]/d4[2], qb -> d4[1]/d4[3]) writing 4 x ds_write_b128 instead of 8 x ds_write2_b32
//       (dswrite 14 -> 10, zero extra staging VGPRs).
//     - Inner j loop reads LO[4] and HI[4] via 2 x ds_read_b128 instead of 4 x ds_read2_b32 (dsread 13 -> 11 per j, 0 ds_read2_b32).
//  2) Mins epilogue uses mad24i(MB[m], s1, __mul24(MA[m], s0)) instead of __mul24 + __mul24 + add (-16 VALU/superblock).
// Exact same sdot4, mad24i, fmaf, mins, hsum8, SK skip, MUT1, and grid -> 100% bit-identical.
template <int Q5, int MUT1>
__global__ __launch_bounds__(256, 2) void k_mmg_q45k_m10(const uint8_t *__restrict__ W, size_t rb, size_t estride, int N, int K,
        const float *__restrict__ yd, const int8_t *__restrict__ yq, const int16_t *__restrict__ ybs, int xs,
        const int *__restrict__ te, const int *__restrict__ tp, const int *__restrict__ tn,
        const int *__restrict__ pa, const int *__restrict__ po, float *__restrict__ out) {
    constexpr int BPB = Q5 ? 176 : 144, QSO = Q5 ? 48 : 16;
    const int tile = blockIdx.x, n0 = blockIdx.y * 64, tid = threadIdx.x, r = tid & 63, tg = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int e = te[tile], p0 = tp[tile], np = tn[tile], nb = K / 256;
    __shared__ uint32_t UW[64][68];
    __shared__ uint32_t SCW[64][5];
    __shared__ float2 WDM[64];
    __shared__ int XQ[16][64]; __shared__ int XB[16][16]; __shared__ float XD[16];
    float A[4][8], AM[4][4], SM[4];
#pragma unroll
    for (int j = 0; j < 4; j++) { SM[j] = 0.0f;
#pragma unroll
        for (int l = 0; l < 8; l++) A[j][l] = 0.0f;
#pragma unroll
        for (int m = 0; m < 4; m++) AM[j][m] = 0.0f; }
    const uint8_t *wbase = W + (size_t)e * estride;
    const int xlp = tid >> 4, xw = tid & 15; const bool xok = xlp < np; const size_t xrow = xok ? (size_t)pa[p0 + xlp] : 0;
    const int slr = tid >> 2, sq = tid & 3, sn = n0 + slr; const bool sok = sn < N;
    for (int i = 0; i < nb; i++) {
        { const uint8_t *rp = wbase + (size_t)(sok ? sn : 0) * rb + (size_t)i * BPB;
          uint4 qa = make_uint4(0u, 0u, 0u, 0u), qb = qa, ha = qa, hb = qa, hd = qa;
          if (sok) { qa = *(const uint4 *)(rp + QSO + 32 * sq); qb = *(const uint4 *)(rp + QSO + 32 * sq + 16);
              if (Q5) { ha = *(const uint4 *)(rp + 16); hb = *(const uint4 *)(rp + 32); }
              if (sq == 0) hd = *(const uint4 *)rp; }
          int4 xq4 = make_int4(0, 0, 0, 0); int xb_v = 0; float xd_v = 0.0f;
          if (xok) {
              xq4 = *(const int4 *)(yq + xrow * xs + (size_t)i * 256 + 16 * xw);
              xb_v = (int)ybs[xrow * (xs / 16) + (size_t)i * 16 + xw];
              if (xw == 0) xd_v = yd[xrow * (xs / 256) + i];
          }
          uint4 *d4 = (uint4 *)&UW[slr][sq * 16];
          { const uint32_t q0[4] = { qa.x, qa.y, qa.z, qa.w }, h0[4] = { ha.x, ha.y, ha.z, ha.w };
            uint32_t lo[4], hi[4];
#pragma unroll
            for (int l = 0; l < 4; l++) { lo[l] = q0[l] & 0x0F0F0F0Fu; hi[l] = (q0[l] >> 4) & 0x0F0F0F0Fu;
                if (Q5) { lo[l] |= ((h0[l] >> (2 * sq)) & 0x01010101u) << 4; hi[l] |= ((h0[l] >> (2 * sq + 1)) & 0x01010101u) << 4; } }
            d4[0] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
            d4[2] = make_uint4(hi[0], hi[1], hi[2], hi[3]); }
          { const uint32_t q1[4] = { qb.x, qb.y, qb.z, qb.w }, h1[4] = { hb.x, hb.y, hb.z, hb.w };
            uint32_t lo[4], hi[4];
#pragma unroll
            for (int l = 0; l < 4; l++) { lo[l] = q1[l] & 0x0F0F0F0Fu; hi[l] = (q1[l] >> 4) & 0x0F0F0F0Fu;
                if (Q5) { lo[l] |= ((h1[l] >> (2 * sq)) & 0x01010101u) << 4; hi[l] |= ((h1[l] >> (2 * sq + 1)) & 0x01010101u) << 4; } }
            d4[1] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
            d4[3] = make_uint4(hi[0], hi[1], hi[2], hi[3]); }
          if (sq == 0) { const uint32_t hdw[4] = { hd.x, hd.y, hd.z, hd.w }; uint8_t s[12];
#pragma unroll
              for (int k = 0; k < 12; k++) s[k] = (uint8_t)(hdw[1 + k / 4] >> (8 * (k & 3)));
              WDM[slr] = make_float2(h2f((uint16_t)(hd.x & 0xFFFF)), h2f((uint16_t)(hd.x >> 16)));
#pragma unroll
              for (int m = 0; m < 4; m++) { int sa, ma, sb, mb; scale_min_k4(s, 2 * m, sa, ma); scale_min_k4(s, 2 * m + 1, sb, mb);
                  SCW[slr][m] = (uint32_t)sa | ((uint32_t)ma << 8) | ((uint32_t)sb << 16) | ((uint32_t)mb << 24); } }
          *(int4 *)&XQ[xlp][4 * xw] = xq4;
          XB[xlp][xw] = xb_v;
          if (xw == 0) XD[xlp] = xd_v; }
        __syncthreads();
        if (tg * 4 < np) {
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
                const uint4 lo4 = *(const uint4 *)&UW[r][j * 16 + hf * 4];
                const uint4 hi4 = *(const uint4 *)&UW[r][j * 16 + 8 + hf * 4];
                const uint32_t LO[4] = { lo4.x, lo4.y, lo4.z, lo4.w };
                const uint32_t HI[4] = { hi4.x, hi4.y, hi4.z, hi4.w };
#pragma unroll
                for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp;
                    const int4 xl4 = *(const int4 *)&XQ[lp][j * 16 + hf * 4], xh4 = *(const int4 *)&XQ[lp][j * 16 + 8 + hf * 4];
                    const int XL[4] = { xl4.x, xl4.y, xl4.z, xl4.w }, XH[4] = { xh4.x, xh4.y, xh4.z, xh4.w };
#pragma unroll
                    for (int l4 = 0; l4 < 4; l4++) {
                        const int slo = __builtin_amdgcn_sdot4((int)LO[l4], XL[l4], 0, false), shi = __builtin_amdgcn_sdot4((int)HI[l4], XH[l4], 0, false);
                        sumi[pp][l4] = MUT1 ? mad24i(sc0, shi, mad24i(sc1, slo, sumi[pp][l4])) : mad24i(sc1, shi, mad24i(sc0, slo, sumi[pp][l4])); } }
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
            for (int m = 0; m < 4; m++) { const int s0 = XB[lp][4 * m] + XB[lp][4 * m + 1], s1 = XB[lp][4 * m + 2] + XB[lp][4 * m + 3]; PR[m] = mad24i(MB[m], s1, __mul24(MA[m], s0)); }
            const float y = XD[lp];
            const float dmin = -y * wm;
            if (!Q5) {
#pragma unroll
                for (int m = 0; m < 4; m++) AM[pp][m] = fmaf(dmin, (float)PR[m], AM[pp][m]); }
            else { const int hs = (PR[0] + PR[1]) + (PR[2] + PR[3]); SM[pp] = fmaf(dmin, (float)hs, SM[pp]); } }
        }
        __syncthreads();
    }
    const int n = n0 + r; if (n >= N) return;
#pragma unroll
    for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp; if (lp >= np) continue; float res;
        if (!Q5) { const float a0 = AM[pp][0] + AM[pp][2], a1 = AM[pp][1] + AM[pp][3]; res = hsum8(A[pp]) + (a0 + a1); } else res = hsum8(A[pp]) + SM[pp];
        out[(size_t)po[p0 + lp] * N + n] = res; }
}
static void grpf10_launch(int q5, const DW &w, size_t es, const float *yd, const int8_t *yq, const int16_t *ybs, int xs, int nt, float *out, int mut) {
    dim3 g(nt, (w.N + 63) / 64), b(256);
    if (q5) { if (mut == 1) hipLaunchKernelGGL((k_mmg_q45k_m10<1, 1>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out);
              else hipLaunchKernelGGL((k_mmg_q45k_m10<1, 0>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out); }
    else    { if (mut == 1) hipLaunchKernelGGL((k_mmg_q45k_m10<0, 1>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out);
              else hipLaunchKernelGGL((k_mmg_q45k_m10<0, 0>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out); }
}

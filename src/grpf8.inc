// grpf8.inc - speed session 97 (2026-12-17): env GRPF=8. k_mmg_q45k_m = k_mmg_q45k_u (grpf5.inc, S77) with the per word-pair integer update
// sumi += sc_a * slo + sc_b * shi written as two chained v_mad_i32_i24 (mad24i) instead of 2 x v_mul_i32_i24_sdwa + v_add3_u32
// (S97 ISA of the j loop: 32 sdot4 + 32 mul24 + 16 add3 per 16 word-pairs). Integer adds are exact and associative and the products are
// the same 24-bit products (sc 0..63, |sdot4| < 2^15), so every sumi is the same integer -> same floats, same order -> bit-identical.
// Everything else (staging/unpack, LDS layout, min terms, fmaf order, SK skip, tiles te/tp/tn/pa/po) is GRPF=5 code.
__device__ __forceinline__ int mad24i(int a, int b, int c) { int d; asm("v_mad_i32_i24 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c)); return d; }
// grpf5.inc - speed session 77 (2026-12-17): grouped routed-expert Q4_K/Q5_K matmul with weights unpacked ONCE per block into LDS, env GRPF=5.
// GRPF=3 (k_mmg_q45k_t<Q5, MUT1, 2, 1, 1>) stages the packed superblock rows in SW[64][45] and then every one of the 4 waves unpacks the same
// 64 rows again (nibble split, Q5 high bits, scale_min_k4 for 8 scales + 8 mins) -> the same unpack is done 4 times per block.
// k_mmg_q45k_m: during staging each row is unpacked by its 4 threads (thread quarter qq = j unpacks the 8 LO + 8 HI int8x4 words of
// sub-block pair j; thread qq == 0 also unpacks d, dmin and the 8 scales + 8 mins with scale_min_k4 into 4 packed words). The math reads the
// ready words: the same LO/HI values, the same sc/mn values, the same sdot4 / 24-bit products / integer sums, the same fmaf per superblock
// with the same d and the same final adds as GRPF=3 (j loop, two halves, SK skip, M24) -> bit-identical. Out-of-range rows stage zeros.
template <int Q5, int MUT1>
__global__ __launch_bounds__(256, 2) void k_mmg_q45k_m(const uint8_t *W, size_t rb, size_t estride, int N, int K, const float *yd, const int8_t *yq, const int16_t *ybs, int xs,
        const int *te, const int *tp, const int *tn, const int *pa, const int *po, float *out) {
    constexpr int BPB = Q5 ? 176 : 144, QSO = Q5 ? 48 : 16;
    const int tile = blockIdx.x, n0 = blockIdx.y * 64, tid = threadIdx.x, r = tid & 63, tg = tid >> 6, e = te[tile], p0 = tp[tile], np = tn[tile];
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
    const uint8_t *wbase = W + (size_t)e * estride;
    const int xlp = tid >> 4, xw = tid & 15; const bool xok = xlp < np; const size_t xrow = xok ? (size_t)pa[p0 + xlp] : 0;
    const int slr = tid >> 2, sq = tid & 3, sn = n0 + slr; const bool sok = sn < N;   // staging: row slr, pair sq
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
                    const int4 xl4 = *(const int4 *)&XQ[lp][j * 16 + hf * 4], xh4 = *(const int4 *)&XQ[lp][j * 16 + 8 + hf * 4];   // S97: explicit 16-byte LDS reads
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
    const int n = n0 + r; if (n >= N) return;
#pragma unroll
    for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp; if (lp >= np) continue; float res;
        if (!Q5) { const float a0 = AM[pp][0] + AM[pp][2], a1 = AM[pp][1] + AM[pp][3]; res = hsum8(A[pp]) + (a0 + a1); } else res = hsum8(A[pp]) + SM[pp];
        out[(size_t)po[p0 + lp] * N + n] = res; }
}
static void grpf8_launch(int q5, const DW &w, size_t es, const float *yd, const int8_t *yq, const int16_t *ybs, int xs, int nt, float *out, int mut) {
    dim3 g(nt, (w.N + 63) / 64), b(256);
    if (q5) { if (mut == 1) hipLaunchKernelGGL((k_mmg_q45k_m<1, 1>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out);
              else hipLaunchKernelGGL((k_mmg_q45k_m<1, 0>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out); }
    else    { if (mut == 1) hipLaunchKernelGGL((k_mmg_q45k_m<0, 1>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out);
              else hipLaunchKernelGGL((k_mmg_q45k_m<0, 0>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out); }
}

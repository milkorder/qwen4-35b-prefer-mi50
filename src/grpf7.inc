// grpf7.inc - speed session 85 (2026-12-17): env GRPF=7. k_mmg_q45k_s = k_mmg_q45k_u (grpf5.inc, GRPF=5) with the activation ints read as
// wave-uniform scalar loads (s_load) straight from yq instead of being staged in XQ[16][64] in LDS (same trick as Q8PF=3, session 84).
// Each wave works on 4 pairs (lp = wave*4 + pp) whose activation row pa[p0 + lp] is the same for all 64 lanes, so XQ was only ever read
// as broadcast LDS reads. Same int values, same sdot4(LO/HI, X), same 24-bit products and integer sums, same fmaf per superblock, same
// mins path (XB / XD still staged in LDS exactly as before), same final adds -> bit-identical. Pairs >= np read pair np-1 (valid address)
// and are never written (as before; their math is also skipped by the wave-uniform SK test when the whole wave is out of range).
// LDS 23,616 -> 19,520 B. Q5 down still goes through here (GRPF=7 is used for every Q4_K/Q5_K grouped call, like GRPF=5).
template <int Q5, int MUT1>
__global__ __launch_bounds__(256, 2) void k_mmg_q45k_s(const uint8_t *__restrict__ W, size_t rb, size_t estride, int N, int K, const float *__restrict__ yd, const int8_t *__restrict__ yq, const int16_t *__restrict__ ybs, int xs,
        const int *__restrict__ te, const int *__restrict__ tp, const int *__restrict__ tn, const int *__restrict__ pa, const int *__restrict__ po, float *__restrict__ out) {
    constexpr int BPB = Q5 ? 176 : 144, QSO = Q5 ? 48 : 16;
    const int tile = blockIdx.x, n0 = blockIdx.y * 64, tid = threadIdx.x, r = tid & 63, tg = __builtin_amdgcn_readfirstlane(tid >> 6), e = te[tile], p0 = tp[tile], np = tn[tile];
    const int nb = K / 256;
    __shared__ uint32_t UW[64][65];    // row r: [j*16 + l] = LO word l of pair j, [j*16 + 8 + l] = HI word l of pair j (stride 65: no bank conflicts on the row reads)
    __shared__ uint32_t SCW[64][5];    // row r, word m: bytes sc(2m), mn(2m), sc(2m+1), mn(2m+1)
    __shared__ float2 WDM[64];         // row r: (d, dmin)
    __shared__ int XB[16][16]; __shared__ float XD[16];
    float A[4][8], AM[4][4], SM[4];
#pragma unroll
    for (int j = 0; j < 4; j++) { SM[j] = 0.0f;
#pragma unroll
        for (int l = 0; l < 8; l++) A[j][l] = 0.0f;
#pragma unroll
        for (int m = 0; m < 4; m++) AM[j][m] = 0.0f; }
    const uint8_t *wbase = W + (size_t)e * estride;
    const int xlp = tid >> 4, xw = tid & 15; const bool xok = xlp < np; const size_t xrow = xok ? (size_t)pa[p0 + xlp] : 0;
    const int8_t *xr[4];   // wave-uniform activation rows of this wave's 4 pairs (pairs >= np use pair np-1: valid address, results never written)
#pragma unroll
    for (int pp = 0; pp < 4; pp++) xr[pp] = yq + (size_t)pa[p0 + max(0, min(tg * 4 + pp, np - 1))] * xs;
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
        { XB[xlp][xw] = xok ? (int)ybs[xrow * (xs / 16) + (size_t)i * 16 + xw] : 0; }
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
                for (int pp = 0; pp < 4; pp++) { const int *xq = (const int *)(xr[pp] + (size_t)i * 256);   // scalar loads (s_load) of the same ints XQ held
#pragma unroll
                    for (int l4 = 0; l4 < 4; l4++) { const int l = hf * 4 + l4;
                        const int slo = __builtin_amdgcn_sdot4((int)LO[l4], xq[j * 16 + l], 0, false), shi = __builtin_amdgcn_sdot4((int)HI[l4], xq[j * 16 + 8 + l], 0, false);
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
    const int n = n0 + r; if (n >= N) return;
#pragma unroll
    for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp; if (lp >= np) continue; float res;
        if (!Q5) { const float a0 = AM[pp][0] + AM[pp][2], a1 = AM[pp][1] + AM[pp][3]; res = hsum8(A[pp]) + (a0 + a1); } else res = hsum8(A[pp]) + SM[pp];
        out[(size_t)po[p0 + lp] * N + n] = res; }
}
static void grpf7_launch(int q5, const DW &w, size_t es, const float *yd, const int8_t *yq, const int16_t *ybs, int xs, int nt, float *out, int mut) {
    dim3 g(nt, (w.N + 63) / 64), b(256);
    if (q5) { if (mut == 1) hipLaunchKernelGGL((k_mmg_q45k_s<1, 1>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out);
              else hipLaunchKernelGGL((k_mmg_q45k_s<1, 0>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out); }
    else    { if (mut == 1) hipLaunchKernelGGL((k_mmg_q45k_s<0, 1>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out);
              else hipLaunchKernelGGL((k_mmg_q45k_s<0, 0>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out); }
}

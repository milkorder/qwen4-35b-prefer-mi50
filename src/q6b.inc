// q6b.inc - speed session 96 (2026-12-17): env Q6U=2. Grouped routed-expert Q6_K down matmul (prefill), k_mmg_q6k_b = k_mmg_q6k_u (q6u.inc, S78)
// with the 6-bit offset correction taken from the q8_K block sums instead of a second sdot4 per word and pair.
// k_mmg_q6k_u per word jw and pair: dq = sdot4(q, x, 0) - 32 * sdot4(0x01010101, x, 0); IS += sc * dq  (2 sdot4 + mul + mad per word-pair;
// ISA: 183 VALU / 64 sdot4 per qu step). The scale of word jw is sc_j with j = jw >> 2 (16 values), and the q8_K block sum bs_j (BK_BS,
// written by k_quant_q8_K(_p) as the exact int sum of the same 16 int8 values) equals sum over the group's 4 words of sdot4(0x01010101, x, 0).
// So IS = sum_j sc_j * (sum_{w in j} sdot4(q_w, x_w)) - 32 * sum_j sc_j * bs_j: integer arithmetic only (|terms| far below 2^31, and int + / * is
// exact and associative), so IS is the same integer -> the same (float)IS, the same fmaf(XD * wd, IS, acc) per superblock -> bit-identical.
// Per group: 4 chained sdot4 per pair + 1 mad; correction: 16 mads per pair per superblock with wave-uniform bs loads (pair index is per wave).
// Pairs past np: XQ = 0 and the correction is skipped -> IS = 0, as before. Same grid, LDS layout (21,824 B) and expert tiles (te/tp/tn/pa/po).
__global__ __launch_bounds__(256) void k_mmg_q6k_b(const uint8_t *W, size_t rb, size_t estride, int N, int K, const float *yd, const int8_t *yq, const int16_t *ybs, int xs,
        const int *te, const int *tp, const int *tn, const int *pa, const int *po, float *out) {
    const int tile = blockIdx.x, n0 = blockIdx.y * 64, tid = threadIdx.x, r = tid & 63, tg = __builtin_amdgcn_readfirstlane(tid >> 6), e = te[tile], p0 = tp[tile], np = tn[tile], nb = K / 256;
    __shared__ uint32_t UQ[64][69]; __shared__ int XQ[16][64]; __shared__ float XD[16];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; const uint8_t *wbase = W + (size_t)e * estride;
    const int slr = tid >> 2, sq = tid & 3, sh = sq >> 1, sa = sq & 1, sn = n0 + slr; const bool sok = sn < N;
    for (int i = 0; i < nb; i++) {
        { const uint16_t *rp = (const uint16_t *)(wbase + (size_t)(sok ? sn : 0) * rb + (size_t)i * 210);
          uint32_t ql[8], qh[8], scw = 0u; uint16_t dh = 0;
#pragma unroll
          for (int g = 0; g < 8; g++) { ql[g] = 0u; qh[g] = 0u; }
          if (sok) {
#pragma unroll
              for (int g = 0; g < 8; g++) { const int o = (64 * sh + 32 * sa + 4 * g) >> 1, oh = (128 + 32 * sh + 4 * g) >> 1;
                  ql[g] = (uint32_t)rp[o] | ((uint32_t)rp[o + 1] << 16); qh[g] = (uint32_t)rp[oh] | ((uint32_t)rp[oh + 1] << 16); }
              scw = (uint32_t)rp[(192 + 4 * sq) >> 1] | ((uint32_t)rp[((192 + 4 * sq) >> 1) + 1] << 16);
              dh = rp[104]; }
          uint32_t *d = &UQ[slr][0];
#pragma unroll
          for (int g = 0; g < 8; g++) {
              d[sh * 32 + sa * 8 + g]       = (ql[g] & 0x0F0F0F0Fu)        | (((qh[g] >> (2 * sa)) & 0x03030303u) << 4);
              d[sh * 32 + (sa + 2) * 8 + g] = ((ql[g] >> 4) & 0x0F0F0F0Fu) | (((qh[g] >> (2 * (sa + 2))) & 0x03030303u) << 4); }
          d[64 + sq] = scw;
          if (sq == 0) d[68] = __float_as_uint(h2f(dh)); }
        for (int k = tid; k < 16 * 64; k += 256) { const int lp = k >> 6, w = k & 63; XQ[lp][w] = lp < np ? *(const int *)(yq + (size_t)pa[p0 + lp] * xs + (size_t)i * 256 + 4 * w) : 0; }
        if (tid < 16) XD[tid] = tid < np ? yd[(size_t)pa[p0 + tid] * (xs / 256) + i] : 0.0f;
        __syncthreads();
        const uint32_t *ur = &UQ[r][0]; int IS[4] = {0, 0, 0, 0};
#pragma unroll 1
        for (int h = 0; h < 2; h++) { const uint32_t s0 = ur[64 + 2 * h], s1 = ur[64 + 2 * h + 1];
#pragma unroll
            for (int qu = 0; qu < 4; qu++)
#pragma unroll
                for (int gh = 0; gh < 2; gh++) {
                    const int si = gh + 2 * qu; const int sc = (int)(int8_t)(((si < 4) ? s0 : s1) >> (8 * (si & 3)));
                    int T[4] = {0, 0, 0, 0};
#pragma unroll
                    for (int gg = 0; gg < 4; gg++) { const int jw = h * 32 + qu * 8 + gh * 4 + gg; const uint32_t q = ur[jw];
#pragma unroll
                        for (int pp = 0; pp < 4; pp++) T[pp] = __builtin_amdgcn_sdot4((int)q, XQ[tg * 4 + pp][jw], T[pp], false); }
#pragma unroll
                    for (int pp = 0; pp < 4; pp++) IS[pp] += sc * T[pp]; } }
        { uint32_t sw[4];
#pragma unroll
          for (int k = 0; k < 4; k++) sw[k] = ur[64 + k];
#pragma unroll
          for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp;
              if (lp < np) { const int16_t *bsr = ybs + (size_t)pa[p0 + lp] * (xs / 16) + (size_t)i * 16; int cs = 0;
#pragma unroll
                  for (int j = 0; j < 16; j++) cs += (int)(int8_t)(sw[j >> 2] >> (8 * (j & 3))) * (int)bsr[j];
                  IS[pp] -= 32 * cs; } } }
        const float wd = __uint_as_float(ur[68]);
        for (int pp = 0; pp < 4; pp++) acc[pp] = fmaf(XD[tg * 4 + pp] * wd, (float)IS[pp], acc[pp]);
        __syncthreads();
    }
    const int n = n0 + r; if (n >= N) return;
    for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp; if (lp < np) out[(size_t)po[p0 + lp] * N + n] = acc[pp]; }
}

// q6c.inc - speed session 116 (2026-12-17): env Q6U=3. Grouped routed-expert Q6_K down matmul (prefill).
// k_mmg_q6k_c = k_mmg_q6k_b (q6b.inc, S96) with four bit-exact ISA/staging cleanups:
//  1) IS[pp] += sc * T[pp] via v_mad_i32_i24 (q6c_mad24i) instead of quarter-rate v_mul_lo_u32 + v_add_u32
//     (|sc| <= 128, |T[pp]| <= 16*63*128 = 129,024 < 2^17 -> both fit signed 24-bit, exact same 32-bit int).
//  2) Vectorized 16-byte (int4) XQ staging (1 load/thread vs 4-iter scalar loop) with pa[p0+xlp] hoisted before the i loop
//     (and XD pa[p0+tid] hoisted too), eliminating 8 serialized vmcnt(0) stalls per superblock.
//  3) Wave-uniform pa[p0+tg*4+pp] hoisted into bsrow[4] before the i loop (+ __restrict__ pointers) so bsr loads have
//     zero dependent pa loads inside the i loop.
//  4) Wave-uniform SK skip (if (tg * 4 < np)) around math + bsr correction + fmaf (exact same as GRPF=8).
// Same grid, LDS layout (21,824 B = 3 blocks/CU), exact same integer IS[pp] and single fmaf per superblock -> bit-identical.
__device__ __forceinline__ int q6c_mad24i(int a, int b, int c) { int d; asm("v_mad_i32_i24 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c)); return d; }

__global__ __launch_bounds__(256) void k_mmg_q6k_c(const uint8_t *__restrict__ W, size_t rb, size_t estride, int N, int K,
        const float *__restrict__ yd, const int8_t *__restrict__ yq, const int16_t *__restrict__ ybs, int xs,
        const int *__restrict__ te, const int *__restrict__ tp, const int *__restrict__ tn,
        const int *__restrict__ pa, const int *__restrict__ po, float *__restrict__ out) {
    const int tile = blockIdx.x, n0 = blockIdx.y * 64, tid = threadIdx.x, r = tid & 63, tg = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int e = te[tile], p0 = tp[tile], np = tn[tile], nb = K / 256;
    __shared__ uint32_t UQ[64][69]; __shared__ int XQ[16][64]; __shared__ float XD[16];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t *wbase = W + (size_t)e * estride;
    const int slr = tid >> 2, sq = tid & 3, sh = sq >> 1, sa = sq & 1, sn = n0 + slr; const bool sok = sn < N;
    const int xlp = tid >> 4, xw = tid & 15; const bool xok = xlp < np;
    const size_t xrow = xok ? (size_t)pa[p0 + xlp] : 0;
    const size_t xdr = (tid < 16 && tid < np) ? (size_t)pa[p0 + tid] : 0;
    const int16_t *bsrow[4];
#pragma unroll
    for (int pp = 0; pp < 4; pp++) {
        const int lp = tg * 4 + pp;
        const int pa_lp = lp < np ? __builtin_amdgcn_readfirstlane(pa[p0 + lp]) : 0;
        bsrow[pp] = ybs + (size_t)pa_lp * (xs / 16);
    }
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
          int4 xq4 = make_int4(0, 0, 0, 0);
          if (xok) xq4 = *(const int4 *)(yq + xrow * xs + (size_t)i * 256 + 16 * xw);
          float xd_v = 0.0f;
          if (tid < 16 && tid < np) xd_v = yd[xdr * (xs / 256) + i];
          uint32_t *d = &UQ[slr][0];
#pragma unroll
          for (int g = 0; g < 8; g++) {
              d[sh * 32 + sa * 8 + g]       = (ql[g] & 0x0F0F0F0Fu)        | (((qh[g] >> (2 * sa)) & 0x03030303u) << 4);
              d[sh * 32 + (sa + 2) * 8 + g] = ((ql[g] >> 4) & 0x0F0F0F0Fu) | (((qh[g] >> (2 * (sa + 2))) & 0x03030303u) << 4); }
          d[64 + sq] = scw;
          if (sq == 0) d[68] = __float_as_uint(h2f(dh));
          int *xdst = &XQ[xlp][4 * xw]; xdst[0] = xq4.x; xdst[1] = xq4.y; xdst[2] = xq4.z; xdst[3] = xq4.w;
          if (tid < 16) XD[tid] = xd_v; }
        __syncthreads();
        if (tg * 4 < np) {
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
                        for (int pp = 0; pp < 4; pp++) IS[pp] = q6c_mad24i(sc, T[pp], IS[pp]); } }
            { uint32_t sw[4];
#pragma unroll
              for (int k = 0; k < 4; k++) sw[k] = ur[64 + k];
#pragma unroll
              for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp;
                  if (lp < np) { const int16_t *bsr = bsrow[pp] + (size_t)i * 16; int cs = 0;
#pragma unroll
                      for (int j = 0; j < 16; j++) cs += (int)(int8_t)(sw[j >> 2] >> (8 * (j & 3))) * (int)bsr[j];
                      IS[pp] -= 32 * cs; } } }
            const float wd = __uint_as_float(ur[68]);
#pragma unroll
            for (int pp = 0; pp < 4; pp++) acc[pp] = fmaf(XD[tg * 4 + pp] * wd, (float)IS[pp], acc[pp]);
        }
        __syncthreads();
    }
    const int n = n0 + r; if (n >= N) return;
#pragma unroll
    for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp; if (lp < np) out[(size_t)po[p0 + lp] * N + n] = acc[pp]; }
}

// session 141 (2026-12-17): env Q6U=4. 32 pairs/block grouped Q6_K down matmul (prefill).
// Reuses each unpacked Q6_K superblock UQ[64][69] in LDS across two 16-pair sub-tiles (ping-ponging XQ[16][64] & XD[16])
// so LDS stays at 21,824 B (3 blocks/CU = 12 waves/CU) while halving Q6_K weight HBM loads & unpacks.
// Exact same sdot4 / q6c_mad24i / bsr / fmaf sequence as k_mmg_q6k_c -> 100% bit-identical.
__global__ __launch_bounds__(256, 3) void k_mmg_q6k_d(const uint8_t *__restrict__ W, size_t rb, size_t estride, int N, int K,
        const float *__restrict__ yd, const int8_t *__restrict__ yq, const int16_t *__restrict__ ybs, int xs,
        const int *__restrict__ te, const int *__restrict__ tp, const int *__restrict__ tn,
        const int *__restrict__ pa, const int *__restrict__ po, float *__restrict__ out) {
    const int tile = blockIdx.x, n0 = blockIdx.y * 64, tid = threadIdx.x, r = tid & 63, tg = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int e = te[tile], p0 = tp[tile], np = tn[tile], nb = K / 256;
    __shared__ uint32_t UQ[64][69]; __shared__ int XQ[16][64]; __shared__ float XD[16];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t *wbase = W + (size_t)e * estride;
    const int slr = tid >> 2, sq = tid & 3, sh = sq >> 1, sa = sq & 1, sn = n0 + slr; const bool sok = sn < N;
    const int xlp = tid >> 4, xw = tid & 15;
    const bool xok0 = xlp < np, xok1 = (16 + xlp) < np;
    const int xrow0 = xok0 ? pa[p0 + xlp] : 0;
    const int xrow1 = xok1 ? pa[p0 + 16 + xlp] : 0;
    const int xdr0 = (tid < 16 && tid < np) ? pa[p0 + tid] : 0;
    const int xdr1 = (tid < 16 && (16 + tid) < np) ? pa[p0 + 16 + tid] : 0;
    const int16_t *bsrow0[4], *bsrow1[4];
#pragma unroll
    for (int pp = 0; pp < 4; pp++) {
        const int lp0 = tg * 4 + pp, lp1 = 16 + tg * 4 + pp;
        const int pa0 = lp0 < np ? __builtin_amdgcn_readfirstlane(pa[p0 + lp0]) : 0;
        const int pa1 = lp1 < np ? __builtin_amdgcn_readfirstlane(pa[p0 + lp1]) : 0;
        bsrow0[pp] = ybs + (size_t)pa0 * (xs / 16);
        bsrow1[pp] = ybs + (size_t)pa1 * (xs / 16);
    }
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
          int4 xq4 = make_int4(0, 0, 0, 0);
          if (xok0) xq4 = *(const int4 *)(yq + (size_t)xrow0 * xs + (size_t)i * 256 + 16 * xw);
          float xd_v = 0.0f;
          if (tid < 16 && tid < np) xd_v = yd[(size_t)xdr0 * (xs / 256) + i];
          uint32_t *d = &UQ[slr][0];
#pragma unroll
          for (int g = 0; g < 8; g++) {
              d[sh * 32 + sa * 8 + g]       = (ql[g] & 0x0F0F0F0Fu)        | (((qh[g] >> (2 * sa)) & 0x03030303u) << 4);
              d[sh * 32 + (sa + 2) * 8 + g] = ((ql[g] >> 4) & 0x0F0F0F0Fu) | (((qh[g] >> (2 * (sa + 2))) & 0x03030303u) << 4); }
          d[64 + sq] = scw;
          if (sq == 0) d[68] = __float_as_uint(h2f(dh));
          int *xdst = &XQ[xlp][4 * xw]; xdst[0] = xq4.x; xdst[1] = xq4.y; xdst[2] = xq4.z; xdst[3] = xq4.w;
          if (tid < 16) XD[tid] = xd_v; }
        __syncthreads();
        if (tg * 4 < np) {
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
                        for (int pp = 0; pp < 4; pp++) IS[pp] = q6c_mad24i(sc, T[pp], IS[pp]); } }
            { uint32_t sw[4];
#pragma unroll
              for (int k = 0; k < 4; k++) sw[k] = ur[64 + k];
#pragma unroll
              for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp;
                  if (lp < np) { const int16_t *bsr = bsrow0[pp] + (size_t)i * 16; int cs = 0;
#pragma unroll
                      for (int j = 0; j < 16; j++) cs += (int)(int8_t)(sw[j >> 2] >> (8 * (j & 3))) * (int)bsr[j];
                      IS[pp] -= 32 * cs; } } }
            const float wd = __uint_as_float(ur[68]);
#pragma unroll
            for (int pp = 0; pp < 4; pp++) acc[pp] = fmaf(XD[tg * 4 + pp] * wd, (float)IS[pp], acc[pp]);
        }
        if (np > 16) {
            __syncthreads();
            { int4 xq4 = make_int4(0, 0, 0, 0);
              if (xok1) xq4 = *(const int4 *)(yq + (size_t)xrow1 * xs + (size_t)i * 256 + 16 * xw);
              float xd_v = 0.0f;
              if (tid < 16 && (16 + tid) < np) xd_v = yd[(size_t)xdr1 * (xs / 256) + i];
              int *xdst = &XQ[xlp][4 * xw]; xdst[0] = xq4.x; xdst[1] = xq4.y; xdst[2] = xq4.z; xdst[3] = xq4.w;
              if (tid < 16) XD[tid] = xd_v; }
            __syncthreads();
            if (16 + tg * 4 < np) {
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
                            for (int pp = 0; pp < 4; pp++) IS[pp] = q6c_mad24i(sc, T[pp], IS[pp]); } }
                { uint32_t sw[4];
#pragma unroll
                  for (int k = 0; k < 4; k++) sw[k] = ur[64 + k];
#pragma unroll
                  for (int pp = 0; pp < 4; pp++) { const int lp = 16 + tg * 4 + pp;
                      if (lp < np) { const int16_t *bsr = bsrow1[pp] + (size_t)i * 16; int cs = 0;
#pragma unroll
                          for (int j = 0; j < 16; j++) cs += (int)(int8_t)(sw[j >> 2] >> (8 * (j & 3))) * (int)bsr[j];
                          IS[pp] -= 32 * cs; } } }
                const float wd = __uint_as_float(ur[68]);
#pragma unroll
                for (int pp = 0; pp < 4; pp++) acc2[pp] = fmaf(XD[tg * 4 + pp] * wd, (float)IS[pp], acc2[pp]);
            }
        }
        if (i + 1 < nb) __syncthreads();
    }
    const int n = n0 + r; if (n >= N) return;
#pragma unroll
    for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp; if (lp < np) out[(size_t)po[p0 + lp] * N + n] = acc[pp]; }
    if (np > 16) {
#pragma unroll
        for (int pp = 0; pp < 4; pp++) { const int lp = 16 + tg * 4 + pp; if (lp < np) out[(size_t)po[p0 + lp] * N + n] = acc2[pp]; }
    }
}

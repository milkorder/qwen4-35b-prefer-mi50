// q6u.inc - speed session 78 (2026-12-17): grouped routed-expert Q6_K down matmul with weights unpacked ONCE per block into LDS, env Q6U=1.
// k_mmg_q6k (grp.inc) stages each packed 210-byte superblock row with 105 two-byte loads, then every one of the 4 waves rebuilds the same
// 6-bit quants (ql nibble + 2 qh bits) and reads the int8 scales again -> the same unpack is done 4 times per block.
// k_mmg_q6k_u: during staging the 4 threads of a row unpack it: thread sq handles h = sq >> 1 and the ql half a = sq & 1, i.e. the words
// of qu = a and qu = a + 2 (both nibbles of QL[g + 8a]) for g = 0..7, written at index h*32 + qu*8 + g (== the activation word index jw).
// Scale word sq (int8 scales 4sq..4sq+3) is copied as is, and thread sq == 0 writes d as float. The math reads ready words: same q values,
// same sc values, same 2 sdot4 + 32x correction + sc product + integer adds per pair, same one fmaf per superblock -> bit-identical.
// LDS row stride 69 words (64 q + 4 scale + 1 d; 69 is odd -> no bank conflicts on row reads): 17,664 + XQ 4,096 + XD 64 = 21,824 B
// (<= 21,845 B, so 3 blocks per CU still fit, as for k_mmg_q6k).
static int G_Q6U = 0;
__global__ __launch_bounds__(256) void k_mmg_q6k_u(const uint8_t *W, size_t rb, size_t estride, int N, int K, const float *yd, const int8_t *yq, int xs,
        const int *te, const int *tp, const int *tn, const int *pa, const int *po, float *out) {
    const int tile = blockIdx.x, n0 = blockIdx.y * 64, tid = threadIdx.x, r = tid & 63, tg = tid >> 6, e = te[tile], p0 = tp[tile], np = tn[tile], nb = K / 256;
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
        for (int h = 0; h < 2; h++) { const uint32_t s0 = ur[64 + 2 * h], s1 = ur[64 + 2 * h + 1];   // int8 scales 8h..8h+3, 8h+4..8h+7
            for (int qu = 0; qu < 4; qu++) for (int g = 0; g < 8; g++) {
                const int si = (g >> 2) + 2 * qu; const int sc = (int)(int8_t)(((si < 4) ? s0 : s1) >> (8 * (si & 3)));
                const int jw = h * 32 + qu * 8 + g; const uint32_t q = ur[jw];
                for (int pp = 0; pp < 4; pp++) { const int x = XQ[tg * 4 + pp][jw]; const int dq = __builtin_amdgcn_sdot4((int)q, x, 0, false) - 32 * __builtin_amdgcn_sdot4(0x01010101, x, 0, false); IS[pp] += sc * dq; } } }
        const float wd = __uint_as_float(ur[68]);
        for (int pp = 0; pp < 4; pp++) acc[pp] = fmaf(XD[tg * 4 + pp] * wd, (float)IS[pp], acc[pp]);
        __syncthreads();
    }
    const int n = n0 + r; if (n >= N) return;
    for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp; if (lp < np) out[(size_t)po[p0 + lp] * N + n] = acc[pp]; }
}

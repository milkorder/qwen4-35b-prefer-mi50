// grpf12.inc - speed session 173 (2026-12-18): env GRPF=12.
// k_mmg_q45k_m12: Integer-collapsed sdot4 chain for grouped Q4_K / Q5_K MoE prefill GEMM.
//  1) Stages raw packed Q4_K (144 B/row = 9 uint4) or Q5_K (176 B/row = 11 uint4) into Wraw[64][WPB4]
//     (zero unpack during staging, half the LDS read bandwidth in compute, bank-conflict-free ds_read_b128)
//     + pre-summed int16 XB32[16][8] via __shfl_xor -> total LDS = 13,632 B (Q4_K) / 15,680 B (Q5_K).
//  2) Chains all 8 sdot4 calls per 32-element sub-block into one exact int32 (|slo|,|shi| <= 126,976,
//     fits signed 24-bit with 66x headroom), accumulates IS via v_mad_i32_i24 (|IS| <= 64.0M << INT32_MAX)
//     and MS via v_mad_i32_i24 (|MS| <= 2.06M << INT32_MAX), then ONE fp32 fmaf pair per superblock.
//  3) Shrinks A[4][8] + AM[4][4] + SM[4] (52 VGPRs) down to float acc[4] (4 VGPRs), 0 spills, 3+ waves/SIMD.
template <int Q5, int MUT1>
__global__ __launch_bounds__(256, 3) void k_mmg_q45k_m12(const uint8_t *__restrict__ W, size_t rb, size_t estride, int N, int K,
        const float *__restrict__ yd, const int8_t *__restrict__ yq, const int16_t *__restrict__ ybs, int xs,
        const int *__restrict__ te, const int *__restrict__ tp, const int *__restrict__ tn,
        const int *__restrict__ pa, const int *__restrict__ po, float *__restrict__ out) {
    constexpr int WPB4 = Q5 ? 11 : 9;
    constexpr int BPB = WPB4 * 16;
    constexpr int TOT4 = 64 * WPB4;
    const int tile = blockIdx.x, n0 = blockIdx.y * 64, tid = threadIdx.x, r = tid & 63, tg = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int e = te[tile], p0 = tp[tile], np = tn[tile], nb = K / 256;
    __shared__ uint4 Wraw[64][WPB4];
    __shared__ int XQ[16][64];
    __shared__ int16_t XB32[16][8];
    __shared__ float XD[16];
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const uint8_t *wbase = W + (size_t)e * estride;
    const int r0 = tid / WPB4, c0 = tid % WPB4;
    const int r1 = (tid + 256) / WPB4, c1 = (tid + 256) % WPB4;
    const int k2 = tid + 512;
    const bool has2 = k2 < TOT4;
    const int r2 = has2 ? (k2 / WPB4) : 0, c2 = has2 ? (k2 % WPB4) : 0;
    const bool ok0 = (n0 + r0) < N, ok1 = (n0 + r1) < N, ok2 = has2 && ((n0 + r2) < N);
    const uint32_t off0 = (uint32_t)((size_t)(ok0 ? (n0 + r0) : 0) * rb + c0 * 16);
    const uint32_t off1 = (uint32_t)((size_t)(ok1 ? (n0 + r1) : 0) * rb + c1 * 16);
    const uint32_t off2 = (uint32_t)((size_t)(ok2 ? (n0 + r2) : 0) * rb + c2 * 16);
    const int xlp = tid >> 4, xw = tid & 15;
    const bool xok = xlp < np;
    const size_t xrow = xok ? (size_t)pa[p0 + xlp] : 0;
    for (int i = 0; i < nb; i++) {
        {
            const uint8_t *wb = wbase + (size_t)i * BPB;
            const uint4 w0 = ok0 ? *(const uint4 *)(wb + off0) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w1 = ok1 ? *(const uint4 *)(wb + off1) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w2 = ok2 ? *(const uint4 *)(wb + off2) : make_uint4(0u, 0u, 0u, 0u);
            int4 xq4 = make_int4(0, 0, 0, 0);
            int xb_v = 0;
            float xd_v = 0.0f;
            if (xok) {
                xq4 = *(const int4 *)(yq + xrow * xs + (size_t)i * 256 + 16 * xw);
                xb_v = (int)ybs[xrow * (xs / 16) + (size_t)i * 16 + xw];
                if (xw == 0) xd_v = yd[xrow * (xs / 256) + i];
            }
            Wraw[r0][c0] = w0;
            Wraw[r1][c1] = w1;
            if (has2) Wraw[r2][c2] = w2;
            *(int4 *)&XQ[xlp][4 * xw] = xq4;
            const int xb_sum32 = xb_v + __shfl_xor(xb_v, 1);
            if ((xw & 1) == 0) XB32[xlp][xw >> 1] = (int16_t)xb_sum32;
            if (xw == 0) XD[xlp] = xd_v;
        }
        __syncthreads();
        if (tg * 4 < np) {
            uint32_t scw0, scw1, scw2, scw3;
            {
                const uint4 hd = Wraw[r][0];
                const uint32_t b0 = hd.y, b1 = hd.z, b2 = hd.w;
                const uint32_t s0 = b0 & 0x3Fu, s1 = (b0 >> 8) & 0x3Fu, s2 = (b0 >> 16) & 0x3Fu, s3 = (b0 >> 24) & 0x3Fu;
                const uint32_t m0 = b1 & 0x3Fu, m1 = (b1 >> 8) & 0x3Fu, m2 = (b1 >> 16) & 0x3Fu, m3 = (b1 >> 24) & 0x3Fu;
                const uint32_t s4 = (b2 & 0x0Fu) | ((b0 >> 2) & 0x30u);
                const uint32_t s5 = ((b2 >> 8) & 0x0Fu) | ((b0 >> 10) & 0x30u);
                const uint32_t s6 = ((b2 >> 16) & 0x0Fu) | ((b0 >> 18) & 0x30u);
                const uint32_t s7 = ((b2 >> 24) & 0x0Fu) | ((b0 >> 26) & 0x30u);
                const uint32_t m4 = ((b2 >> 4) & 0x0Fu) | ((b1 >> 2) & 0x30u);
                const uint32_t m5 = ((b2 >> 12) & 0x0Fu) | ((b1 >> 10) & 0x30u);
                const uint32_t m6 = ((b2 >> 20) & 0x0Fu) | ((b1 >> 18) & 0x30u);
                const uint32_t m7 = ((b2 >> 28) & 0x0Fu) | ((b1 >> 26) & 0x30u);
                scw0 = s0 | (m0 << 8) | (s1 << 16) | (m1 << 24);
                scw1 = s2 | (m2 << 8) | (s3 << 16) | (m3 << 24);
                scw2 = s4 | (m4 << 8) | (s5 << 16) | (m5 << 24);
                scw3 = s6 | (m6 << 8) | (s7 << 16) | (m7 << 24);
            }
            int IS[4] = { 0, 0, 0, 0 };
            int MS[4] = { 0, 0, 0, 0 };
#pragma unroll 1
            for (int j = 0; j < 4; j++) {
                const uint32_t scw = (j == 0) ? scw0 : ((j == 1) ? scw1 : ((j == 2) ? scw2 : scw3));
                const int sc0 = (int)(scw & 0xFFu), mn0 = (int)((scw >> 8) & 0xFFu);
                const int sc1 = (int)((scw >> 16) & 0xFFu), mn1 = (int)(scw >> 24);
                const int sc_lo = MUT1 ? sc1 : sc0;
                const int sc_hi = MUT1 ? sc0 : sc1;
                int slo[4] = { 0, 0, 0, 0 };
                int shi[4] = { 0, 0, 0, 0 };
                // Half A: first 16 elements of lo and hi (qa + ha)
                {
                    const uint4 qa = Wraw[r][(Q5 ? 3 : 1) + 2 * j];
                    uint4 ha = make_uint4(0u, 0u, 0u, 0u);
                    if (Q5) ha = Wraw[r][1];
                    uint32_t l0 = qa.x & 0x0F0F0F0Fu, l1 = qa.y & 0x0F0F0F0Fu, l2 = qa.z & 0x0F0F0F0Fu, l3 = qa.w & 0x0F0F0F0Fu;
                    uint32_t h0 = (qa.x >> 4) & 0x0F0F0F0Fu, h1 = (qa.y >> 4) & 0x0F0F0F0Fu, h2 = (qa.z >> 4) & 0x0F0F0F0Fu, h3 = (qa.w >> 4) & 0x0F0F0F0Fu;
                    if (Q5) {
                        const int sh0 = 2 * j, sh1 = 2 * j + 1;
                        l0 |= ((ha.x >> sh0) & 0x01010101u) << 4; l1 |= ((ha.y >> sh0) & 0x01010101u) << 4;
                        l2 |= ((ha.z >> sh0) & 0x01010101u) << 4; l3 |= ((ha.w >> sh0) & 0x01010101u) << 4;
                        h0 |= ((ha.x >> sh1) & 0x01010101u) << 4; h1 |= ((ha.y >> sh1) & 0x01010101u) << 4;
                        h2 |= ((ha.z >> sh1) & 0x01010101u) << 4; h3 |= ((ha.w >> sh1) & 0x01010101u) << 4;
                    }
#pragma unroll
                    for (int pp = 0; pp < 4; pp++) {
                        const int lp = tg * 4 + pp;
                        const int4 xl = *(const int4 *)&XQ[lp][j * 16 + 0];
                        const int4 xh = *(const int4 *)&XQ[lp][j * 16 + 8];
                        int sl = 0, sh = 0;
                        sl = __builtin_amdgcn_sdot4((int)l0, xl.x, sl, false);
                        sl = __builtin_amdgcn_sdot4((int)l1, xl.y, sl, false);
                        sl = __builtin_amdgcn_sdot4((int)l2, xl.z, sl, false);
                        sl = __builtin_amdgcn_sdot4((int)l3, xl.w, sl, false);
                        sh = __builtin_amdgcn_sdot4((int)h0, xh.x, sh, false);
                        sh = __builtin_amdgcn_sdot4((int)h1, xh.y, sh, false);
                        sh = __builtin_amdgcn_sdot4((int)h2, xh.z, sh, false);
                        sh = __builtin_amdgcn_sdot4((int)h3, xh.w, sh, false);
                        slo[pp] = sl; shi[pp] = sh;
                    }
                }
                // Half B: second 16 elements of lo and hi (qb + hb)
                {
                    const uint4 qb = Wraw[r][(Q5 ? 4 : 2) + 2 * j];
                    uint4 hb = make_uint4(0u, 0u, 0u, 0u);
                    if (Q5) hb = Wraw[r][2];
                    uint32_t l0 = qb.x & 0x0F0F0F0Fu, l1 = qb.y & 0x0F0F0F0Fu, l2 = qb.z & 0x0F0F0F0Fu, l3 = qb.w & 0x0F0F0F0Fu;
                    uint32_t h0 = (qb.x >> 4) & 0x0F0F0F0Fu, h1 = (qb.y >> 4) & 0x0F0F0F0Fu, h2 = (qb.z >> 4) & 0x0F0F0F0Fu, h3 = (qb.w >> 4) & 0x0F0F0F0Fu;
                    if (Q5) {
                        const int sh0 = 2 * j, sh1 = 2 * j + 1;
                        l0 |= ((hb.x >> sh0) & 0x01010101u) << 4; l1 |= ((hb.y >> sh0) & 0x01010101u) << 4;
                        l2 |= ((hb.z >> sh0) & 0x01010101u) << 4; l3 |= ((hb.w >> sh0) & 0x01010101u) << 4;
                        h0 |= ((hb.x >> sh1) & 0x01010101u) << 4; h1 |= ((hb.y >> sh1) & 0x01010101u) << 4;
                        h2 |= ((hb.z >> sh1) & 0x01010101u) << 4; h3 |= ((hb.w >> sh1) & 0x01010101u) << 4;
                    }
#pragma unroll
                    for (int pp = 0; pp < 4; pp++) {
                        const int lp = tg * 4 + pp;
                        const int4 xl = *(const int4 *)&XQ[lp][j * 16 + 4];
                        const int4 xh = *(const int4 *)&XQ[lp][j * 16 + 12];
                        int sl = slo[pp], sh = shi[pp];
                        sl = __builtin_amdgcn_sdot4((int)l0, xl.x, sl, false);
                        sl = __builtin_amdgcn_sdot4((int)l1, xl.y, sl, false);
                        sl = __builtin_amdgcn_sdot4((int)l2, xl.z, sl, false);
                        sl = __builtin_amdgcn_sdot4((int)l3, xl.w, sl, false);
                        sh = __builtin_amdgcn_sdot4((int)h0, xh.x, sh, false);
                        sh = __builtin_amdgcn_sdot4((int)h1, xh.y, sh, false);
                        sh = __builtin_amdgcn_sdot4((int)h2, xh.z, sh, false);
                        sh = __builtin_amdgcn_sdot4((int)h3, xh.w, sh, false);
                        IS[pp] = mad24i(sc_hi, sh, mad24i(sc_lo, sl, IS[pp]));
                        MS[pp] = mad24i(mn1, (int)XB32[lp][2 * j + 1], mad24i(mn0, (int)XB32[lp][2 * j], MS[pp]));
                    }
                }
            }
            const uint32_t dm = Wraw[r][0].x;
            const float wd = h2f((uint16_t)(dm & 0xFFFFu));
            const float wm = h2f((uint16_t)(dm >> 16));
#pragma unroll
            for (int pp = 0; pp < 4; pp++) {
                const float y = XD[tg * 4 + pp];
                acc[pp] = fmaf(y * wd, (float)IS[pp], fmaf(-y * wm, (float)MS[pp], acc[pp]));
            }
        }
        __syncthreads();
    }
    const int n = n0 + r;
    if (n >= N) return;
#pragma unroll
    for (int pp = 0; pp < 4; pp++) {
        const int lp = tg * 4 + pp;
        if (lp < np) out[(size_t)po[p0 + lp] * N + n] = acc[pp];
    }
}
static void grpf12_launch(int q5, const DW &w, size_t es, const float *yd, const int8_t *yq, const int16_t *ybs, int xs, int nt, float *out, int mut) {
    dim3 g(nt, (w.N + 63) / 64), b(256);
    if (q5) { if (mut == 1) hipLaunchKernelGGL((k_mmg_q45k_m12<1, 1>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out);
              else hipLaunchKernelGGL((k_mmg_q45k_m12<1, 0>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out); }
    else    { if (mut == 1) hipLaunchKernelGGL((k_mmg_q45k_m12<0, 1>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out);
              else hipLaunchKernelGGL((k_mmg_q45k_m12<0, 0>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out); }
}

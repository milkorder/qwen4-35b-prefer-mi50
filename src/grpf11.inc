// grpf11.inc - speed session 134 (2026-12-17): env GRPF=11.
// k_mmg_q45k_m11: Q4_K / Q5_K grouped MoE prefill GEMM using gfx906 FP16 v_dot2_f32_f16 (__builtin_amdgcn_fdot2):
//  - Collapses A[4][8] + AM[4][4] + SM[4] (52 VGPRs) to float acc[4] (4 VGPRs) -> 3 waves/SIMD (<= 84 VGPR, 0 spills).
//  - Stages 128 elements (2 sub-block pairs) per half into XOR-swizzled Wh4[64][16] (16,384 B, 0 bank conflicts) + Xh4[16][16] (4,096 B)
//    + XB[16][16] int16 (512 B) + XD[16] (64 B) = 21,056 B LDS (<= 21,845 B -> 3 blocks/CU = 3 waves/SIMD).
//  - Sub-block scale sc (0..63) * quant q (0..15 or 0..31) <= 1,953 <= 2,048 is 100% exact in IEEE 754 FP16; Q8_0 int8 x (-128..127)
//    is 100% exact in FP16; v_dot2_f32_f16 accumulates in FP32; per-superblock d*xd and -dmin*xd multiplies stay strictly in FP32.
typedef _Float16 grpf11_f16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint32_t grpf11_pkf16(float a, float b) {
    auto h = __builtin_amdgcn_cvt_pkrtz(a, b);
    uint32_t u;
    __builtin_memcpy(&u, &h, 4);
    return u;
}

__device__ __forceinline__ uint32_t grpf11_i8x2_pkf16(int v, int shift) {
    const float a = (float)((v << (24 - shift)) >> 24);
    const float b = (float)((v << (16 - shift)) >> 24);
    return grpf11_pkf16(a, b);
}

__device__ __forceinline__ float grpf11_fdot2(uint32_t a, uint32_t b, float c) {
    grpf11_f16x2 ha, hb;
    __builtin_memcpy(&ha, &a, 4);
    __builtin_memcpy(&hb, &b, 4);
    return __builtin_amdgcn_fdot2(ha, hb, c, false);
}

template <int Q5, int MUT1>
__global__ __launch_bounds__(256, 3) void k_mmg_q45k_m11(
        const uint8_t *__restrict__ W, size_t rb, size_t estride, int N, int K,
        const float *__restrict__ yd, const int8_t *__restrict__ yq, const int16_t *__restrict__ ybs, int xs,
        const int *__restrict__ te, const int *__restrict__ tp, const int *__restrict__ tn,
        const int *__restrict__ pa, const int *__restrict__ po, float *__restrict__ out) {
    constexpr int BPB = Q5 ? 176 : 144, QSO = Q5 ? 48 : 16;
    const int tile = blockIdx.x, n0 = blockIdx.y * 64, tid = threadIdx.x;
    const int r = tid & 63, tg = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int e = te[tile], p0 = tp[tile], np = tn[tile], nb = K / 256;

    __shared__ uint4 Wh4[64][16];
    __shared__ uint4 Xh4[16][16];
    __shared__ int16_t XB[16][16];
    __shared__ float XD[16];

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint8_t *wbase = W + (size_t)e * estride;
    const int xlp = tid >> 4, xw = tid & 15;
    const bool xok = xlp < np;
    const size_t xrow = xok ? (size_t)pa[p0 + xlp] : 0;

    const int slr = tid >> 2, st = tid & 3;
    const int sn = n0 + slr;
    const bool sok = sn < N;
    const int st_j = st >> 1, st_h = st & 1; // st_j in {0,1} (sub-pair within half), st_h in {0,1} (16-byte half)
    const int rn = n0 + r;
    const bool rok = rn < N;

    for (int i = 0; i < nb; i++) {
        // Stage XB[16][16] and XD[16] once per superblock
        if (xok) {
            XB[xlp][xw] = ybs[xrow * (xs / 16) + (size_t)i * 16 + xw];
            if (xw == 0) XD[xlp] = yd[xrow * (xs / 256) + i];
        } else {
            XB[xlp][xw] = 0;
            if (xw == 0) XD[xlp] = 0.0f;
        }

        const uint8_t *rp_s = wbase + (size_t)(sok ? sn : 0) * rb + (size_t)i * BPB;
        const uint4 hd_s = sok ? *(const uint4 *)rp_s : make_uint4(0u, 0u, 0u, 0u);
        uint8_t sc_s[12];
        {
            const uint32_t hdw[4] = { hd_s.x, hd_s.y, hd_s.z, hd_s.w };
#pragma unroll
            for (int k = 0; k < 12; k++) sc_s[k] = (uint8_t)(hdw[1 + k / 4] >> (8 * (k & 3)));
        }

        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        // Process 256 elements in 2 halves of 128 elements (j = 2*hf + 0, 2*hf + 1)
#pragma unroll 1
        for (int hf = 0; hf < 2; hf++) {
            const int j = hf * 2 + st_j;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u), hv = qv;
            if (sok) {
                qv = *(const uint4 *)(rp_s + QSO + 32 * j + 16 * st_h);
                if (Q5) hv = *(const uint4 *)(rp_s + 16 + 16 * st_h);
            }
            int2 x2 = make_int2(0, 0);
            if (xok) {
                x2 = *(const int2 *)(yq + xrow * xs + (size_t)i * 256 + hf * 128 + 8 * xw);
            }

            // Decode sc0, sc1 for chunk j
            int sc0_i, mn0_i, sc1_i, mn1_i;
            scale_min_k4(sc_s, 2 * j, sc0_i, mn0_i);
            scale_min_k4(sc_s, 2 * j + 1, sc1_i, mn1_i);
            const float fsc0 = sok ? (float)(MUT1 ? sc1_i : sc0_i) : 0.0f;
            const float fsc1 = sok ? (float)(MUT1 ? sc0_i : sc1_i) : 0.0f;

            // Unpack 16 bytes -> 16 lo quants (2 uint4 of half2) and 16 hi quants (2 uint4 of half2)
            const uint32_t qw[4] = { qv.x, qv.y, qv.z, qv.w };
            const uint32_t hw[4] = { hv.x, hv.y, hv.z, hv.w };
            uint32_t lo_h[8], hi_h[8];
#pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint32_t w = qw[l];
                const uint32_t h = Q5 ? hw[l] : 0u;
                const uint32_t hb0 = Q5 ? ((h >> (2 * j)) & 0x01010101u) << 4 : 0u;
                const uint32_t hb1 = Q5 ? ((h >> (2 * j + 1)) & 0x01010101u) << 4 : 0u;
                const uint32_t qlo = (w & 0x0F0F0F0Fu) | hb0;
                const uint32_t qhi = ((w >> 4) & 0x0F0F0F0Fu) | hb1;
                lo_h[2 * l + 0] = grpf11_pkf16((float)(qlo & 0xFFu) * fsc0, (float)((qlo >> 8) & 0xFFu) * fsc0);
                lo_h[2 * l + 1] = grpf11_pkf16((float)((qlo >> 16) & 0xFFu) * fsc0, (float)(qlo >> 24) * fsc0);
                hi_h[2 * l + 0] = grpf11_pkf16((float)(qhi & 0xFFu) * fsc1, (float)((qhi >> 8) & 0xFFu) * fsc1);
                hi_h[2 * l + 1] = grpf11_pkf16((float)((qhi >> 16) & 0xFFu) * fsc1, (float)(qhi >> 24) * fsc1);
            }
            const int base_lo = st_j * 8 + st_h * 2;
            const int base_hi = st_j * 8 + 4 + st_h * 2;
            const int swz = slr & 15;
            Wh4[slr][(base_lo + 0) ^ swz] = make_uint4(lo_h[0], lo_h[1], lo_h[2], lo_h[3]);
            Wh4[slr][(base_lo + 1) ^ swz] = make_uint4(lo_h[4], lo_h[5], lo_h[6], lo_h[7]);
            Wh4[slr][(base_hi + 0) ^ swz] = make_uint4(hi_h[0], hi_h[1], hi_h[2], hi_h[3]);
            Wh4[slr][(base_hi + 1) ^ swz] = make_uint4(hi_h[4], hi_h[5], hi_h[6], hi_h[7]);

            Xh4[xlp][xw] = make_uint4(
                grpf11_i8x2_pkf16(x2.x, 0), grpf11_i8x2_pkf16(x2.x, 16),
                grpf11_i8x2_pkf16(x2.y, 0), grpf11_i8x2_pkf16(x2.y, 16));

            __syncthreads();

            if (tg * 4 < np) {
                const int rswz = r & 15;
#pragma unroll 1
                for (int k = 0; k < 16; k++) {
                    const uint4 wv = Wh4[r][k ^ rswz];
#pragma unroll
                    for (int pp = 0; pp < 4; pp++) {
                        const uint4 xv = Xh4[tg * 4 + pp][k];
                        s[pp] = grpf11_fdot2(wv.x, xv.x, s[pp]);
                        s[pp] = grpf11_fdot2(wv.y, xv.y, s[pp]);
                        s[pp] = grpf11_fdot2(wv.z, xv.z, s[pp]);
                        s[pp] = grpf11_fdot2(wv.w, xv.w, s[pp]);
                    }
                }
            }
            __syncthreads();
        }

        // Per-superblock FP32 scale & min accumulation (never overflows FP16)
        if (tg * 4 < np && rok) {
            const uint8_t *rp_r = wbase + (size_t)rn * rb + (size_t)i * BPB;
            const uint4 hd_r = *(const uint4 *)rp_r;
            const float wd = h2f((uint16_t)(hd_r.x & 0xFFFFu));
            const float wm = h2f((uint16_t)(hd_r.x >> 16));
            uint8_t sc_r[12];
            {
                const uint32_t hdw[4] = { hd_r.x, hd_r.y, hd_r.z, hd_r.w };
#pragma unroll
                for (int k = 0; k < 12; k++) sc_r[k] = (uint8_t)(hdw[1 + k / 4] >> (8 * (k & 3)));
            }
            int MA[4], MB[4];
#pragma unroll
            for (int m = 0; m < 4; m++) {
                int sa, ma, sb, mb;
                scale_min_k4(sc_r, 2 * m, sa, ma);
                scale_min_k4(sc_r, 2 * m + 1, sb, mb);
                MA[m] = ma; MB[m] = mb;
            }
#pragma unroll
            for (int pp = 0; pp < 4; pp++) {
                const int lp = tg * 4 + pp;
                int ms = 0;
#pragma unroll
                for (int m = 0; m < 4; m++) {
                    const int s0 = (int)XB[lp][4 * m] + (int)XB[lp][4 * m + 1];
                    const int s1 = (int)XB[lp][4 * m + 2] + (int)XB[lp][4 * m + 3];
                    ms = mad24i(MA[m], s0, mad24i(MB[m], s1, ms));
                }
                const float y = XD[lp];
                acc[pp] = fmaf(y * wd, s[pp], fmaf(-y * wm, (float)ms, acc[pp]));
            }
        }
        __syncthreads();
    }

    if (!rok) return;
#pragma unroll
    for (int pp = 0; pp < 4; pp++) {
        const int lp = tg * 4 + pp;
        if (lp >= np) continue;
        out[(size_t)po[p0 + lp] * N + rn] = acc[pp];
    }
}

static void grpf11_launch(int q5, const DW &w, size_t es, const float *yd, const int8_t *yq, const int16_t *ybs, int xs, int nt, float *out, int mut) {
    dim3 g(nt, (w.N + 63) / 64), b(256);
    if (q5) {
        if (mut == 1) hipLaunchKernelGGL((k_mmg_q45k_m11<1, 1>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out);
        else          hipLaunchKernelGGL((k_mmg_q45k_m11<1, 0>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out);
    } else {
        if (mut == 1) hipLaunchKernelGGL((k_mmg_q45k_m11<0, 1>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out);
        else          hipLaunchKernelGGL((k_mmg_q45k_m11<0, 0>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out);
    }
}

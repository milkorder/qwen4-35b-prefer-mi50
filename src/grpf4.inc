// grpf4.inc - speed session 75 (2026-12-17): grouped routed-expert Q4_K/Q5_K matmul with 2 pairs per thread, env GRPF=4.
// k_mmg_q45k_t (GRPF=3): 256 threads = 4 waves, each thread 1 output row x 4 pairs, 116-125 VGPRs -> 2 waves per SIMD.
// k_mmg_q45k_p2: 256 threads on the SAME 16-pair tiles but 32 output rows per block (grid y doubles; every weight row is still read
// once per tile), each thread 1 row x 2 pairs (pair group tg = tid >> 5 owns pairs 2tg, 2tg+1; a wave = 32 rows x 2 pair groups).
// First try (512 threads x 64 rows, __launch_bounds__(512, 4)) spilled 17-21 VGPRs at 64 -> this layout with (256, 3) = 3 waves/SIMD. Per pair every operation is the GRPF=3 one in the same order: the 8 integer sums
// per superblock in the same two halves, one fmaf(d, sum, A) per superblock with d = XD * wd, the same min-sum fmas, the same final
// hsum8 + adds; 24-bit scale multiplies (M24, exact) and the empty-wave skip (SK) kept -> bit-identical. __launch_bounds__(256, 3).
static __device__ __forceinline__ int g4_m24(int a, int b) { return __mul24(a, b); }
template <int Q5, int MUT1>
__global__ __launch_bounds__(256, 3) void k_mmg_q45k_p2(const uint8_t *W, size_t rb, size_t estride, int N, int K, const float *yd, const int8_t *yq, const int16_t *ybs, int xs,
        const int *te, const int *tp, const int *tn, const int *pa, const int *po, float *out) {
    constexpr int BPB = Q5 ? 176 : 144, VPB = BPB / 16, PP = 2;
    const int tile = blockIdx.x, n0 = blockIdx.y * 32, tid = threadIdx.x, r = tid & 31, tg = tid >> 5, e = te[tile], p0 = tp[tile], np = tn[tile];
    const int nb = K / 256;
    __shared__ uint32_t SW[32][45]; __shared__ int XQ[16][64]; __shared__ int XB[16][16]; __shared__ float XD[16];
    float A[PP][8], AM[PP][4], SM[PP];
#pragma unroll
    for (int j = 0; j < PP; j++) { SM[j] = 0.0f;
#pragma unroll
        for (int l = 0; l < 8; l++) A[j][l] = 0.0f;
#pragma unroll
        for (int m = 0; m < 4; m++) AM[j][m] = 0.0f; }
    const uint8_t *wbase = W + (size_t)e * estride;
    const int xlp = (tid & 255) >> 4, xw = tid & 15; const bool xst = tid < 256, xok = xlp < np; const size_t xrow = xok ? (size_t)pa[p0 + xlp] : 0;
    const bool act = (tid >> 6) * 4 < np;   // wave-uniform: a wave whose 4 pairs (2 groups x 2) are past the tile end skips the math (never written)
    for (int i = 0; i < nb; i++) {
        for (int k = tid; k < 32 * VPB; k += 256) { const int lr = k / VPB, v = k - lr * VPB, n = n0 + lr; uint4 q = make_uint4(0u, 0u, 0u, 0u);
            if (n < N) q = *(const uint4 *)(wbase + (size_t)n * rb + (size_t)i * BPB + 16 * v);
            uint32_t *d = &SW[lr][4 * v]; d[0] = q.x; d[1] = q.y; d[2] = q.z; d[3] = q.w; }
        if (xst) { int4 q = make_int4(0, 0, 0, 0); if (xok) q = *(const int4 *)(yq + xrow * xs + (size_t)i * 256 + 16 * xw);
          int *d = &XQ[xlp][4 * xw]; d[0] = q.x; d[1] = q.y; d[2] = q.z; d[3] = q.w;
          XB[xlp][xw] = xok ? (int)ybs[xrow * (xs / 16) + (size_t)i * 16 + xw] : 0; }
        if (tid < 16) XD[tid] = tid < np ? yd[(size_t)pa[p0 + tid] * (xs / 256) + i] : 0.0f;
        __syncthreads();
        if (act) {
        const uint8_t *xb = (const uint8_t *)&SW[r][0]; const uint32_t *qsw = &SW[r][Q5 ? 12 : 4], *qhw = &SW[r][4];
        const float wd = h2f((uint16_t)(SW[r][0] & 0xFFFF)), wm = h2f((uint16_t)(SW[r][0] >> 16));
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
            int sumi[PP][4];
#pragma unroll
            for (int pp = 0; pp < PP; pp++)
#pragma unroll
                for (int l = 0; l < 4; l++) sumi[pp][l] = 0;
#pragma unroll 1
            for (int j = 0; j < 4; j++) {
                int sc0, mn0, sc1, mn1; scale_min_k4(xb + 4, 2 * j, sc0, mn0); scale_min_k4(xb + 4, 2 * j + 1, sc1, mn1);
                uint32_t LO[4], HI[4];
#pragma unroll
                for (int l4 = 0; l4 < 4; l4++) { const int l = hf * 4 + l4;
                    const uint32_t w = qsw[j * 8 + l]; uint32_t lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
                    if (Q5) { const uint32_t h = qhw[l]; lo |= ((h >> (2 * j)) & 0x01010101u) << 4; hi |= ((h >> (2 * j + 1)) & 0x01010101u) << 4; }
                    LO[l4] = lo; HI[l4] = hi; }
#pragma unroll
                for (int pp = 0; pp < PP; pp++) { const int lp = tg * PP + pp;
#pragma unroll
                    for (int l4 = 0; l4 < 4; l4++) { const int l = hf * 4 + l4;
                        const int slo = __builtin_amdgcn_sdot4((int)LO[l4], XQ[lp][j * 16 + l], 0, false), shi = __builtin_amdgcn_sdot4((int)HI[l4], XQ[lp][j * 16 + 8 + l], 0, false);
                        sumi[pp][l4] += MUT1 ? g4_m24(sc1, slo) + g4_m24(sc0, shi) : g4_m24(sc0, slo) + g4_m24(sc1, shi); } }
            }
#pragma unroll
            for (int pp = 0; pp < PP; pp++) { const float d = XD[tg * PP + pp] * wd;
#pragma unroll
                for (int l4 = 0; l4 < 4; l4++) A[pp][hf * 4 + l4] = fmaf(d, (float)sumi[pp][l4], A[pp][hf * 4 + l4]); }
        }
        int MA[4], MB[4];
#pragma unroll
        for (int m = 0; m < 4; m++) { int sa, sb; scale_min_k4(xb + 4, 2 * m, sa, MA[m]); scale_min_k4(xb + 4, 2 * m + 1, sb, MB[m]); }
#pragma unroll
        for (int pp = 0; pp < PP; pp++) { const int lp = tg * PP + pp; int PR[4];
#pragma unroll
            for (int m = 0; m < 4; m++) { const int s0 = XB[lp][4 * m] + XB[lp][4 * m + 1], s1 = XB[lp][4 * m + 2] + XB[lp][4 * m + 3]; PR[m] = g4_m24(MA[m], s0) + g4_m24(MB[m], s1); }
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
    for (int pp = 0; pp < PP; pp++) { const int lp = tg * PP + pp; if (lp >= np) continue; float res;
        if (!Q5) { const float a0 = AM[pp][0] + AM[pp][2], a1 = AM[pp][1] + AM[pp][3]; res = hsum8(A[pp]) + (a0 + a1); } else res = hsum8(A[pp]) + SM[pp];
        out[(size_t)po[p0 + lp] * N + n] = res; }
}
static void grpf4_launch(int q5, const DW &w, size_t es, const float *yd, const int8_t *yq, const int16_t *ybs, int xs, int nt, float *out, int mut) {
    dim3 g(nt, (w.N + 31) / 32), b(256);
    if (q5) { if (mut == 1) hipLaunchKernelGGL((k_mmg_q45k_p2<1, 1>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out);
              else hipLaunchKernelGGL((k_mmg_q45k_p2<1, 0>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out); }
    else    { if (mut == 1) hipLaunchKernelGGL((k_mmg_q45k_p2<0, 1>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out);
              else hipLaunchKernelGGL((k_mmg_q45k_p2<0, 0>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out); }
}

// grpf.inc - speed session 20 (2026-12-16): grouped routed-expert matmuls, env GRPF (bitmask, 0 = old kernels).
// Found by reading the assembly of grp.inc: k_mmg_q45k takes q5 and mut as runtime arguments, so its inner loops stayed rolled with
// 16 runtime branches, 84 integer multiplies (k / wpb divisions, mut select) and 4-byte weight loads; k_mmg_q6k is fully unrolled at
// 190 VGPRs, i.e. only 1 wave per SIMD (one 256-thread block per CU).
//  bit 1: k_mmg_q45k_t<Q5, MUT1> - q5 / mut==1 are template constants (loops unroll, no branches), weights staged with 16-byte loads,
//         activations with 16-byte loads. Integer sums are exact in any order; every float op (fmaf per superblock in block order,
//         same operands, same final adds) is the same expression in the same order as k_mmg_q45k -> bit-identical.
//  Correction (same session): read properly from the per-function asm comments, k_mmg_q45k uses 190 VGPRs = occupancy 1 (one wave
//  per SIMD) and k_mmg_q6k 68 VGPRs = occupancy 3. So the kernel to fix is q45k (all gate/up + 17 down layers), not q6k.
//  GRPF=1: template kernel with __launch_bounds__(256, 2) -> 120-123 VGPRs, 0 spills, 2 waves / SIMD. Getting there needed: j loop rolled,
//  the 8 per-pair integer sums built in two halves, per-pair min fmas done right after their sums. A 3-waves version (<= 84 VGPRs) spilled 37-56
//  registers and was dropped. Activation loads 16-byte, weight loads 16-byte (checked aligned at launch, else old kernel).
static int G_GRPF = 0;
template <int Q5, int MUT1, int WV, int SK = 0, int M24 = 0>   // M24 = session 73 (GRPF=3): integer scale products with full-rate 24-bit multiplies (exact: |operands| < 2^23)
// SK = session 72 (GRPF=2): waves whose 4 pairs are all past the tile end skip the math
__global__ __launch_bounds__(256, WV) void k_mmg_q45k_t(const uint8_t *W, size_t rb, size_t estride, int N, int K, const float *yd, const int8_t *yq, const int16_t *ybs, int xs,
        const int *te, const int *tp, const int *tn, const int *pa, const int *po, float *out) {
    constexpr int BPB = Q5 ? 176 : 144, VPB = BPB / 16;
    const int tile = blockIdx.x, n0 = blockIdx.y * 64, tid = threadIdx.x, r = tid & 63, tg = tid >> 6, e = te[tile], p0 = tp[tile], np = tn[tile];
    const int nb = K / 256;
    __shared__ uint32_t SW[64][45]; __shared__ int XQ[16][64]; __shared__ int XB[16][16]; __shared__ float XD[16];
    float A[4][8], AM[4][4], SM[4];
#pragma unroll
    for (int j = 0; j < 4; j++) { SM[j] = 0.0f;
#pragma unroll
        for (int l = 0; l < 8; l++) A[j][l] = 0.0f;
#pragma unroll
        for (int m = 0; m < 4; m++) AM[j][m] = 0.0f; }
    const uint8_t *wbase = W + (size_t)e * estride;
    const int xlp = tid >> 4, xw = tid & 15; const bool xok = xlp < np; const size_t xrow = xok ? (size_t)pa[p0 + xlp] : 0;
    for (int i = 0; i < nb; i++) {
        for (int k = tid; k < 64 * VPB; k += 256) { const int lr = k / VPB, v = k - lr * VPB, n = n0 + lr; uint4 q = make_uint4(0u, 0u, 0u, 0u);
            if (n < N) q = *(const uint4 *)(wbase + (size_t)n * rb + (size_t)i * BPB + 16 * v);
            uint32_t *d = &SW[lr][4 * v]; d[0] = q.x; d[1] = q.y; d[2] = q.z; d[3] = q.w; }
        { int4 q = make_int4(0, 0, 0, 0); if (xok) q = *(const int4 *)(yq + xrow * xs + (size_t)i * 256 + 16 * xw);
          int *d = &XQ[xlp][4 * xw]; d[0] = q.x; d[1] = q.y; d[2] = q.z; d[3] = q.w;
          XB[xlp][xw] = xok ? (int)ybs[xrow * (xs / 16) + (size_t)i * 16 + xw] : 0; }
        if (tid < 16) XD[tid] = tid < np ? yd[(size_t)pa[p0 + tid] * (xs / 256) + i] : 0.0f;
        __syncthreads();
        if (!SK || tg * 4 < np) {   // session 72: wave-uniform (tg = wave index); a skipped wave's pairs are never written, its LDS staging + barriers still run
        const uint8_t *xb = (const uint8_t *)&SW[r][0]; const uint32_t *qsw = &SW[r][Q5 ? 12 : 4], *qhw = &SW[r][4];
        const float wd = h2f((uint16_t)(SW[r][0] & 0xFFFF)), wm = h2f((uint16_t)(SW[r][0] >> 16));
        // the 8 integer sums per pair are built in two halves (l 0-3, then l 4-7) to keep fewer registers live; each A[pp][l] still gets
        // exactly one fmaf(d, sum, A) per superblock with the same d = y * wd, so the float result is unchanged.
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
            int sumi[4][4];
#pragma unroll
            for (int pp = 0; pp < 4; pp++)
#pragma unroll
                for (int l = 0; l < 4; l++) sumi[pp][l] = 0;
#pragma unroll 1
            for (int j = 0; j < 4; j++) {   // kept rolled: fully unrolled it needs > 256 VGPRs and spills
                int sc0, mn0, sc1, mn1; scale_min_k4(xb + 4, 2 * j, sc0, mn0); scale_min_k4(xb + 4, 2 * j + 1, sc1, mn1);
                uint32_t LO[4], HI[4];
#pragma unroll
                for (int l4 = 0; l4 < 4; l4++) { const int l = hf * 4 + l4;
                    const uint32_t w = qsw[j * 8 + l]; uint32_t lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
                    if (Q5) { const uint32_t h = qhw[l]; lo |= ((h >> (2 * j)) & 0x01010101u) << 4; hi |= ((h >> (2 * j + 1)) & 0x01010101u) << 4; }
                    LO[l4] = lo; HI[l4] = hi; }
#pragma unroll
                for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp;
#pragma unroll
                    for (int l4 = 0; l4 < 4; l4++) { const int l = hf * 4 + l4;
                        const int slo = __builtin_amdgcn_sdot4((int)LO[l4], XQ[lp][j * 16 + l], 0, false), shi = __builtin_amdgcn_sdot4((int)HI[l4], XQ[lp][j * 16 + 8 + l], 0, false);
                        sumi[pp][l4] += M24 ? (MUT1 ? __mul24(sc1, slo) + __mul24(sc0, shi) : __mul24(sc0, slo) + __mul24(sc1, shi)) : (MUT1 ? sc1 * slo + sc0 * shi : sc0 * slo + sc1 * shi); } }
            }
#pragma unroll
            for (int pp = 0; pp < 4; pp++) { const float d = XD[tg * 4 + pp] * wd;
#pragma unroll
                for (int l4 = 0; l4 < 4; l4++) A[pp][hf * 4 + l4] = fmaf(d, (float)sumi[pp][l4], A[pp][hf * 4 + l4]); }
        }
        int MA[4], MB[4];   // per pair: compute the min-sums and do its float fmas right away (same ops, fewer live registers)
#pragma unroll
        for (int m = 0; m < 4; m++) { int sa, sb; scale_min_k4(xb + 4, 2 * m, sa, MA[m]); scale_min_k4(xb + 4, 2 * m + 1, sb, MB[m]); }
#pragma unroll
        for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp; int PR[4];
#pragma unroll
            for (int m = 0; m < 4; m++) { const int s0 = XB[lp][4 * m] + XB[lp][4 * m + 1], s1 = XB[lp][4 * m + 2] + XB[lp][4 * m + 3]; PR[m] = M24 ? __mul24(MA[m], s0) + __mul24(MB[m], s1) : MA[m] * s0 + MB[m] * s1; }
            const float y = XD[lp];
            const float dmin = -y * wm;
            if (!Q5) {
#pragma unroll
                for (int m = 0; m < 4; m++) AM[pp][m] = fmaf(dmin, (float)PR[m], AM[pp][m]); }
            else { const int hs = (PR[0] + PR[1]) + (PR[2] + PR[3]); SM[pp] = fmaf(dmin, (float)hs, SM[pp]); } }
        }   // session 72 (end of SK skip)
        __syncthreads();
    }
    const int n = n0 + r; if (n >= N) return;
#pragma unroll
    for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp; if (lp >= np) continue; float res;
        if (!Q5) { const float a0 = AM[pp][0] + AM[pp][2], a1 = AM[pp][1] + AM[pp][3]; res = hsum8(A[pp]) + (a0 + a1); } else res = hsum8(A[pp]) + SM[pp];
        out[(size_t)po[p0 + lp] * N + n] = res; }
}
template <int WV, int SK = 0, int M24 = 0> static void grpf_q45k_l(int q5, const DW &w, size_t es, const float *yd, const int8_t *yq, const int16_t *ybs, int xs, int nt, float *out, int mut) {
    dim3 g(nt, (w.N + 63) / 64), b(256);
    if (q5) { if (mut == 1) hipLaunchKernelGGL((k_mmg_q45k_t<1, 1, WV, SK, M24>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out);
              else hipLaunchKernelGGL((k_mmg_q45k_t<1, 0, WV, SK, M24>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out); }
    else    { if (mut == 1) hipLaunchKernelGGL((k_mmg_q45k_t<0, 1, WV, SK, M24>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out);
              else hipLaunchKernelGGL((k_mmg_q45k_t<0, 0, WV, SK, M24>), g, b, 0, 0, w.d, w.rb, es, w.N, w.K, yd, yq, ybs, xs, G_te, G_tp, G_tn, G_pa, G_po, out); }
}
#include "grpf4.inc"   // session 75
#include "grpf5.inc"   // session 77
#include "grpf6.inc"   // session 82
#include "grpf7.inc"   // session 85
#include "grpf8.inc"   // session 97
#include "grpf9.inc"
#include "grpf10.inc"   // session 117
#include "grpf11.inc"   // session 134
#include "grpf12.inc"   // session 173
static bool grpf_q45k(int q5, const DW &w, size_t es, const float *yd, const int8_t *yq, const int16_t *ybs, int xs, int nt, float *out, int mut) {
    if ((G_GRPF < 1 || G_GRPF > 12) || (((uintptr_t)w.d | (uintptr_t)w.rb | (uintptr_t)es | (uintptr_t)yq) & 15) || (xs & 255)) return false;
    if (G_GRPF == 12) grpf12_launch(q5, w, es, yd, yq, ybs, xs, nt, out, mut); else   // session 173
    if (G_GRPF == 11) grpf11_launch(q5, w, es, yd, yq, ybs, xs, nt, out, mut); else   // session 134
    if (G_GRPF == 10) grpf10_launch(q5, w, es, yd, yq, ybs, xs, nt, out, mut); else
    if (G_GRPF == 9) grpf9_launch(q5, w, es, yd, yq, ybs, xs, nt, out, mut); else   // session 117
    if (G_GRPF == 8) grpf8_launch(q5, w, es, yd, yq, ybs, xs, nt, out, mut); else   // session 97
    if (G_GRPF == 7) grpf7_launch(q5, w, es, yd, yq, ybs, xs, nt, out, mut); else   // session 85
    if (G_GRPF == 5 || G_GRPF == 6) grpf5_launch(q5, w, es, yd, yq, ybs, xs, nt, out, mut); else   // session 77
    if (G_GRPF == 4) grpf4_launch(q5, w, es, yd, yq, ybs, xs, nt, out, mut); else   // session 75
    if (G_GRPF == 3) grpf_q45k_l<2, 1, 1>(q5, w, es, yd, yq, ybs, xs, nt, out, mut); else   // session 73
    if (G_GRPF == 2) grpf_q45k_l<2, 1>(q5, w, es, yd, yq, ybs, xs, nt, out, mut); else   // session 72
    grpf_q45k_l<2>(q5, w, es, yd, yq, ybs, xs, nt, out, mut);
    return true;
}

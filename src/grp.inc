// grp.inc - speed step (b), 2026-12-16: routed experts grouped by expert for a chunk of tokens. Each expert's weights are read once per tile of
// 16 (token, slot) pairs instead of once per pair. Per output the integer sums are exact (any order) and the float accumulation is the same
// sequence as k_mv_q45k / k_mv_q6k (fmaf per superblock in block order, same operand order, same final adds), so results stay bit-identical.
// Enabled with env GROUP=1 (needs BATCH>1).
static int G_GROUP = 0;
static int G_E0 = 0, G_NE = 256;   // tensor-split design rule: this card computes routed experts [G_E0, G_E0+G_NE); one card = all 256
static float *B_fg, *B_fu, *B_fsw, *B_fdn, *BK_D; static int8_t *BK_Q; static int16_t *BK_BS; static int *G_pa, *G_po, *G_te, *G_tp, *G_tn;
static size_t group_bytes(int ch) { return ch > 1 ? (size_t)ch * 8 * (512 * 3 + 2048) * 4 + (size_t)ch * 8 * (2 * 4 + 512 + 32 * 2) + (size_t)ch * 8 * 5 * 4 + 256 * 16 * 3 * 4 + 4096 : 0; }
static void alloc_group(int ch) { size_t c = ch; B_fg = dal<float>(c * 4096); B_fu = dal<float>(c * 4096); B_fsw = dal<float>(c * 4096); B_fdn = dal<float>(c * 16384);
    BK_D = dal<float>(c * 16); BK_Q = dal<int8_t>(c * 4096); BK_BS = dal<int16_t>(c * 256); G_pa = dal<int>(c * 8); G_po = dal<int>(c * 8); size_t mt = c * 8 + 256; G_te = dal<int>(mt); G_tp = dal<int>(mt); G_tn = dal<int>(mt); }
// Q4_K / Q5_K grouped: grid (tiles, N/64); block 256 = 64 rows x (4 groups of 4 pairs)
__global__ __launch_bounds__(256) void k_mmg_q45k(int q5, const uint8_t *W, size_t rb, size_t estride, int N, int K, const float *yd, const int8_t *yq, const int16_t *ybs, int xs,
        const int *te, const int *tp, const int *tn, const int *pa, const int *po, float *out, int mut) {
    const int tile = blockIdx.x, n0 = blockIdx.y * 64, tid = threadIdx.x, r = tid & 63, tg = tid >> 6, e = te[tile], p0 = tp[tile], np = tn[tile];
    const int nb = K / 256, bpb = q5 ? 176 : 144, wpb = bpb / 4;
    __shared__ uint32_t SW[64][45]; __shared__ int XQ[16][64]; __shared__ int XB[16][16]; __shared__ float XD[16];
    float A[4][8], AM[4][4], SM[4]; for (int j = 0; j < 4; j++) { SM[j] = 0.0f; for (int l = 0; l < 8; l++) A[j][l] = 0.0f; for (int m = 0; m < 4; m++) AM[j][m] = 0.0f; }
    const uint8_t *wbase = W + (size_t)e * estride;
    for (int i = 0; i < nb; i++) {
        for (int k = tid; k < 64 * wpb; k += 256) { const int lr = k / wpb, w = k % wpb, n = n0 + lr; SW[lr][w] = n < N ? *(const uint32_t *)(wbase + (size_t)n * rb + (size_t)i * bpb + 4 * w) : 0u; }
        for (int k = tid; k < 16 * 64; k += 256) { const int lp = k >> 6, w = k & 63; XQ[lp][w] = lp < np ? *(const int *)(yq + (size_t)pa[p0 + lp] * xs + (size_t)i * 256 + 4 * w) : 0; }
        if (tid < 16 * 16) { const int lp = tid >> 4, w = tid & 15; XB[lp][w] = lp < np ? (int)ybs[(size_t)pa[p0 + lp] * (xs / 16) + (size_t)i * 16 + w] : 0; }
        if (tid < 16) XD[tid] = tid < np ? yd[(size_t)pa[p0 + tid] * (xs / 256) + i] : 0.0f;
        __syncthreads();
        const uint8_t *xb = (const uint8_t *)&SW[r][0]; const uint32_t *qsw = &SW[r][q5 ? 12 : 4], *qhw = &SW[r][4];
        int sumi[4][8]; for (int j = 0; j < 4; j++) for (int l = 0; l < 8; l++) sumi[j][l] = 0;
        for (int j = 0; j < 4; j++) {
            int sc0, mn0, sc1, mn1; scale_min_k4(xb + 4, 2 * j, sc0, mn0); scale_min_k4(xb + 4, 2 * j + 1, sc1, mn1);
            for (int l = 0; l < 8; l++) {
                const uint32_t w = qsw[j * 8 + l]; uint32_t lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
                if (q5) { const uint32_t h = qhw[l]; lo |= ((h >> (2 * j)) & 0x01010101u) << 4; hi |= ((h >> (2 * j + 1)) & 0x01010101u) << 4; }
                for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp;
                    const int slo = __builtin_amdgcn_sdot4((int)lo, XQ[lp][j * 16 + l], 0, false), shi = __builtin_amdgcn_sdot4((int)hi, XQ[lp][j * 16 + 8 + l], 0, false);
                    sumi[pp][l] += mut == 1 ? sc1 * slo + sc0 * shi : sc0 * slo + sc1 * shi; }
            }
        }
        int PR[4][4];
        for (int m = 0; m < 4; m++) { int sa, ma, sb, mb; scale_min_k4(xb + 4, 2 * m, sa, ma); scale_min_k4(xb + 4, 2 * m + 1, sb, mb);
            for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp; const int s0 = XB[lp][4 * m] + XB[lp][4 * m + 1], s1 = XB[lp][4 * m + 2] + XB[lp][4 * m + 3]; PR[pp][m] = ma * s0 + mb * s1; } }
        const float wd = h2f((uint16_t)(SW[r][0] & 0xFFFF)), wm = h2f((uint16_t)(SW[r][0] >> 16));
        for (int pp = 0; pp < 4; pp++) { const float y = XD[tg * 4 + pp]; const float d = y * wd;
            for (int l = 0; l < 8; l++) A[pp][l] = fmaf(d, (float)sumi[pp][l], A[pp][l]);
            const float dmin = -y * wm;
            if (!q5) { for (int m = 0; m < 4; m++) AM[pp][m] = fmaf(dmin, (float)PR[pp][m], AM[pp][m]); }
            else { const int hs = (PR[pp][0] + PR[pp][1]) + (PR[pp][2] + PR[pp][3]); SM[pp] = fmaf(dmin, (float)hs, SM[pp]); } }
        __syncthreads();
    }
    const int n = n0 + r; if (n >= N) return;
    for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp; if (lp >= np) continue; float res;
        if (!q5) { const float a0 = AM[pp][0] + AM[pp][2], a1 = AM[pp][1] + AM[pp][3]; res = hsum8(A[pp]) + (a0 + a1); } else res = hsum8(A[pp]) + SM[pp];
        out[(size_t)po[p0 + lp] * N + n] = res; }
}
// Q6_K grouped (down projections of 24 layers)
// session 73b/74 (Q6M24=1): M24 = the per-group scale product sc * (dot - 32*dotones) with a full-rate 24-bit multiply. Bounds: sc is int8
// (|sc| <= 128); q is 6-bit (0..63), x int8 -> |sdot4(q,x)| <= 4*63*128 = 32,256, |32*sdot4(1,x)| <= 32*512 = 16,384 -> |diff| <= 48,640;
// |product| <= 6,225,920 < 2^23 and both operands are inside [-2^23, 2^23) -> v_mul_i32_i24 gives the identical int32 -> bit-identical.
// (__mul24 compiled to v_mul_i32_i24_sdwa plus 64 extra shift instructions here, so the instruction is issued directly with inline asm.)
static int G_Q6M24 = 0;
template <int M24 = 0>
__global__ __launch_bounds__(256) void k_mmg_q6k(const uint8_t *W, size_t rb, size_t estride, int N, int K, const float *yd, const int8_t *yq, int xs,
        const int *te, const int *tp, const int *tn, const int *pa, const int *po, float *out) {
    const int tile = blockIdx.x, n0 = blockIdx.y * 64, tid = threadIdx.x, r = tid & 63, tg = tid >> 6, e = te[tile], p0 = tp[tile], np = tn[tile], nb = K / 256;
    __shared__ uint32_t SW[64][53]; __shared__ int XQ[16][64]; __shared__ float XD[16];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; const uint8_t *wbase = W + (size_t)e * estride;
    for (int i = 0; i < nb; i++) {
        for (int k = tid; k < 64 * 105; k += 256) { const int lr = k / 105, h = k % 105, n = n0 + lr; uint16_t v = n < N ? *(const uint16_t *)(wbase + (size_t)n * rb + (size_t)i * 210 + 2 * h) : 0; ((uint16_t *)&SW[lr][0])[h] = v; }
        for (int k = tid; k < 16 * 64; k += 256) { const int lp = k >> 6, w = k & 63; XQ[lp][w] = lp < np ? *(const int *)(yq + (size_t)pa[p0 + lp] * xs + (size_t)i * 256 + 4 * w) : 0; }
        if (tid < 16) XD[tid] = tid < np ? yd[(size_t)pa[p0 + tid] * (xs / 256) + i] : 0.0f;
        __syncthreads();
        const uint8_t *xb = (const uint8_t *)&SW[r][0]; int IS[4] = {0, 0, 0, 0};
        for (int h = 0; h < 2; h++) { const uint32_t *QL = (const uint32_t *)(xb + 64 * h), *QH = (const uint32_t *)(xb + 128 + 32 * h); const int8_t *SC = (const int8_t *)(xb + 192) + 8 * h;
            for (int qu = 0; qu < 4; qu++) for (int g = 0; g < 8; g++) {
                const uint32_t ql = (qu & 1) ? QL[g + 8] : QL[g]; const uint32_t nib = (qu < 2) ? (ql & 0x0F0F0F0Fu) : ((ql >> 4) & 0x0F0F0F0Fu);
                const uint32_t q = nib | (((QH[g] >> (2 * qu)) & 0x03030303u) << 4); const int sc = SC[(g >> 2) + 2 * qu]; const int jw = (h * 128 + qu * 32 + 4 * g) >> 2;
                for (int pp = 0; pp < 4; pp++) { const int x = XQ[tg * 4 + pp][jw]; const int dq = __builtin_amdgcn_sdot4((int)q, x, 0, false) - 32 * __builtin_amdgcn_sdot4(0x01010101, x, 0, false); int pr; if (M24) asm("v_mul_i32_i24 %0, %1, %2" : "=v"(pr) : "v"(sc), "v"(dq)); else pr = sc * dq; IS[pp] += pr; } } }
        const float wd = h2f(((const uint16_t *)xb)[104]);
        for (int pp = 0; pp < 4; pp++) acc[pp] = fmaf(XD[tg * 4 + pp] * wd, (float)IS[pp], acc[pp]);
        __syncthreads();
    }
    const int n = n0 + r; if (n >= N) return;
    for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp; if (lp < np) out[(size_t)po[p0 + lp] * N + n] = acc[pp]; }
}
#include "q6u.inc"   // session 78
#include "q6b.inc"   // session 96
#include "q6c.inc"   // session 116
#include "grpf.inc"   // session 20
#include "q8kb.inc"   // session 88
#include "q6gf.inc"   // session 28
// host: build per-expert pair lists from the chunk's top-8 ids (B_ftk), then run grouped gate/up, swiglu, grouped down, moe_sum
static void experts_grouped(const std::string &p, int n) {
    std::vector<int> tk((size_t)n * 8); CK(hipMemcpy(tk.data(), B_ftk, tk.size() * 4, hipMemcpyDeviceToHost));
    std::vector<int> cnt(256, 0); for (int &v : tk) { if (v < G_E0 || v >= G_E0 + G_NE) continue; cnt[v]++; }
    const bool full = G_E0 == 0 && G_NE == 256; if (!full) CK(hipMemsetAsync(B_fdn, 0, (size_t)n * 16384 * 4));   // pairs of other cards stay 0 (partial sum)
    std::vector<int> off(257, 0); for (int e = 0; e < 256; e++) off[e + 1] = off[e] + cnt[e];
    std::vector<int> pr(tk.size()), fill(off.begin(), off.end() - 1); int npr = 0; for (int k = 0; k < n * 8; k++) if (tk[k] >= G_E0 && tk[k] < G_E0 + G_NE) { pr[fill[tk[k]]++] = k; npr++; } pr.resize(npr);   // pair k = t*8+slot, by expert, token order inside
    std::vector<int> pa_gu(pr.size()), te, tp, tn; for (size_t k = 0; k < pr.size(); k++) pa_gu[k] = pr[k] / 8;
    for (int e = G_E0; e < G_E0 + G_NE; e++) for (int s = off[e]; s < off[e + 1]; s += 16) { te.push_back(e); tp.push_back(s); tn.push_back(std::min(16, off[e + 1] - s)); }
    const int nt = (int)te.size(); if (nt == 0) { if (G_MMF) { hipLaunchKernelGGL(k_moe_sum_b, dim3(8, n), dim3(256), 0, 0, B_fdn, B_fwn, B_fmoe); return; } for (int t = 0; t < n; t++) hipLaunchKernelGGL(k_moe_sum, dim3(8), dim3(256), 0, 0, B_fdn + (size_t)t * 16384, B_fwn + (size_t)t * 8, B_fmoe + (size_t)t * 2048); return; }
    CK(hipMemcpy(G_pa, pa_gu.data(), pr.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(G_po, pr.data(), pr.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(G_te, te.data(), nt * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(G_tp, tp.data(), nt * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(G_tn, tn.data(), nt * 4, hipMemcpyHostToDevice));
    pp_lap(PP_EXHOST);
    // gate / up: activation = the token's mixed2 (q8_K over 2048), output row = pair index
    if (G_Q8KB == 1) hipLaunchKernelGGL(k_quant_q8_K_p, dim3((n * 8 + 3) / 4), dim3(256), 0, 0, B_mixed2, n * 8, BK_D, BK_Q, BK_BS, G_MUT); else   // session 88
    hipLaunchKernelGGL(k_quant_q8_K, dim3((n * 8 + 63) / 64), dim3(64), 0, 0, B_mixed2, n * 8, BK_D, BK_Q, BK_BS, G_MUT);
    bool gu6 = false;   // session 82: GRPF=6 fused gate + up + SwiGLU
    if (G_GRPF == 6) { DW &wg = getW(p + "ffn_gate_exps.weight"), &wu = getW(p + "ffn_up_exps.weight"); const int ty = wg.t->type;
        if ((ty == 12 || ty == 13) && wu.t->type == ty) gu6 = grpf6_gu(ty == 13 ? 1 : 0, wg, wu, (size_t)wg.N * wg.rb, BK_D, BK_Q, BK_BS, 2048, nt, B_fsw, G_MUT); }
    if (gu6) pp_lap(PP_EXGU); else {
        for (int which = 0; which < 2; which++) { DW &w = getW(p + (which ? "ffn_up_exps.weight" : "ffn_gate_exps.weight")); const int ty = w.t->type; size_t es = (size_t)w.N * w.rb;
            if (ty != 12 && ty != 13) { fprintf(stderr, "grouped gate/up: type %d\n", ty); exit(5); }
            if (!grpf_q45k(ty == 13 ? 1 : 0, w, es, BK_D, BK_Q, BK_BS, 2048, nt, which ? B_fu : B_fg, G_MUT))
            hipLaunchKernelGGL(k_mmg_q45k, dim3(nt, (w.N + 63) / 64), dim3(256), 0, 0, ty == 13 ? 1 : 0, w.d, w.rb, es, w.N, w.K, BK_D, BK_Q, BK_BS, 2048, G_te, G_tp, G_tn, G_pa, G_po, which ? B_fu : B_fg, G_MUT); }
        pp_lap(PP_EXGU);
        if (G_MMF) hipLaunchKernelGGL(k_swiglu_mb, dim3(16, n), dim3(256), 0, 0, B_fg, B_fu, B_fsw, 4096, G_MUT); else
        for (int t = 0; t < n; t++) hipLaunchKernelGGL(k_swiglu, dim3(16), dim3(256), 0, 0, B_fg + (size_t)t * 4096, B_fu + (size_t)t * 4096, B_fsw + (size_t)t * 4096, 4096, G_MUT);
    }
    // down: activation = the pair's own swiglu row (q8_K over 512), output row = pair index
    if (G_Q8KB == 1) hipLaunchKernelGGL(k_quant_q8_K_p, dim3((n * 16 + 3) / 4), dim3(256), 0, 0, B_fsw, n * 16, BK_D, BK_Q, BK_BS, G_MUT); else   // session 88
    hipLaunchKernelGGL(k_quant_q8_K, dim3((n * 16 + 63) / 64), dim3(64), 0, 0, B_fsw, n * 16, BK_D, BK_Q, BK_BS, G_MUT);
    CK(hipMemcpy(G_pa, pr.data(), pr.size() * 4, hipMemcpyHostToDevice));
    pp_lap(PP_EXSW);
    { DW &w = getW(p + "ffn_down_exps.weight"); const int ty = w.t->type; size_t es = (size_t)w.N * w.rb;
      if (ty == 14 && G_Q6GF == 1) hipLaunchKernelGGL(k_mmg_q6k_f, dim3(nt, (w.N + 63) / 64), dim3(256), 0, 0, w.d, w.rb, es, w.N, w.K, BK_D, BK_Q, 512, G_te, G_tp, G_tn, G_pa, G_po, B_fdn);
      else if (ty == 14 && G_Q6U == 4 && n > 512) {
          std::vector<int> te32, tp32, tn32; te32.reserve(nt); tp32.reserve(nt); tn32.reserve(nt);
          for (int e = G_E0; e < G_E0 + G_NE; e++) for (int s = off[e]; s < off[e + 1]; s += 32) { te32.push_back(e); tp32.push_back(s); tn32.push_back(std::min(32, off[e + 1] - s)); }
          const int nt32 = (int)te32.size();
          CK(hipMemcpy(G_te, te32.data(), nt32 * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(G_tp, tp32.data(), nt32 * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(G_tn, tn32.data(), nt32 * 4, hipMemcpyHostToDevice));
          hipLaunchKernelGGL(k_mmg_q6k_d, dim3(nt32, (w.N + 63) / 64), dim3(256), 0, 0, w.d, w.rb, es, w.N, w.K, BK_D, BK_Q, BK_BS, 512, G_te, G_tp, G_tn, G_pa, G_po, B_fdn); }   // session 141
      else if (ty == 14 && (G_Q6U == 3 || G_Q6U == 4)) hipLaunchKernelGGL(k_mmg_q6k_c, dim3(nt, (w.N + 63) / 64), dim3(256), 0, 0, w.d, w.rb, es, w.N, w.K, BK_D, BK_Q, BK_BS, 512, G_te, G_tp, G_tn, G_pa, G_po, B_fdn);   // session 116
      else if (ty == 14 && G_Q6U == 2) hipLaunchKernelGGL(k_mmg_q6k_b, dim3(nt, (w.N + 63) / 64), dim3(256), 0, 0, w.d, w.rb, es, w.N, w.K, BK_D, BK_Q, BK_BS, 512, G_te, G_tp, G_tn, G_pa, G_po, B_fdn);   // session 96
      else if (ty == 14 && G_Q6U == 1) hipLaunchKernelGGL(k_mmg_q6k_u, dim3(nt, (w.N + 63) / 64), dim3(256), 0, 0, w.d, w.rb, es, w.N, w.K, BK_D, BK_Q, 512, G_te, G_tp, G_tn, G_pa, G_po, B_fdn);   // session 78
      else if (ty == 14 && G_Q6M24 == 1) hipLaunchKernelGGL((k_mmg_q6k<1>), dim3(nt, (w.N + 63) / 64), dim3(256), 0, 0, w.d, w.rb, es, w.N, w.K, BK_D, BK_Q, 512, G_te, G_tp, G_tn, G_pa, G_po, B_fdn);   // session 74
      else if (ty == 14) hipLaunchKernelGGL((k_mmg_q6k<0>), dim3(nt, (w.N + 63) / 64), dim3(256), 0, 0, w.d, w.rb, es, w.N, w.K, BK_D, BK_Q, 512, G_te, G_tp, G_tn, G_pa, G_po, B_fdn);
      else if ((ty == 12 || ty == 13) && grpf_q45k(ty == 13 ? 1 : 0, w, es, BK_D, BK_Q, BK_BS, 512, nt, B_fdn, G_MUT)) {}
      else if (ty == 12 || ty == 13) hipLaunchKernelGGL(k_mmg_q45k, dim3(nt, (w.N + 63) / 64), dim3(256), 0, 0, ty == 13 ? 1 : 0, w.d, w.rb, es, w.N, w.K, BK_D, BK_Q, BK_BS, 512, G_te, G_tp, G_tn, G_pa, G_po, B_fdn, G_MUT);
      else { fprintf(stderr, "grouped down: type %d\n", ty); exit(5); } }
    CK(hipGetLastError());
    pp_lap(getW(p + "ffn_down_exps.weight").t->type == 14 ? PP_EXDN6 : PP_EXDN);   // session 28: Q6_K down layers timed separately (PROF only)
    if (G_MMF) hipLaunchKernelGGL(k_moe_sum_b, dim3(8, n), dim3(256), 0, 0, B_fdn, B_fwn, B_fmoe); else
    for (int t = 0; t < n; t++) hipLaunchKernelGGL(k_moe_sum, dim3(8), dim3(256), 0, 0, B_fdn + (size_t)t * 16384, B_fwn + (size_t)t * 8, B_fmoe + (size_t)t * 2048);
}

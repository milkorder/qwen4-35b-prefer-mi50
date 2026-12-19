// attn.inc - speed step (e), 2026-12-16 ~5:05 PM PST: QSA indexer scores, top-k selection and attention for a sub-batch of ATB tokens of one
// chunk in ONE launch per kernel (grid gets a token dimension) instead of one launch per token. Each token runs exactly the same per-token code
// and float order as k_idx_score / k_topk / k_att_scores / k_att_chunk / k_att_reduce / k_gate_mul, so results are meant to be bit-identical.
// Valid because the per-token prep loop has already written every chunk token's K/V, indexer key and pooled keys before this runs, and each
// token only reads cells 0..pos (later cells are masked exactly as before). Tensor-split rule: attention kernels take a head range
// [A_H0, A_H0 + A_NH) (one card = all 16 heads); KV head = hd / 8 as before. Enabled with env ATTB=1 (needs BATCH > 1); ATB = sub-batch (default 64).
static int G_ATTB = 0, ATB = 64, A_H0 = 0, A_NH = 16;
static float *AB_sc, *AB_sv, *AB_Mo, *AB_So, *AB_Acc, *AB_ctx; static int *AB_idx, *AB_topk; static uint8_t *AB_keep; static size_t AB_npp = 0;
static size_t attnb_bytes(int nctx) { if (!G_ATTB) return 0; size_t npp = nctx / 4 + 128; return (size_t)ATB * (npp * 8 + 512 * 4 + (size_t)nctx + (size_t)16 * nctx * 4 + 96 * 8 + 96 * 256 * 4 + 4096 * 4) + 4096; }
static void alloc_attnb(int nctx) { size_t c = ATB; AB_npp = nctx / 4 + 128; AB_sc = dal<float>(c * AB_npp); AB_idx = dal<int>(c * AB_npp); AB_topk = dal<int>(c * 512);
    AB_keep = dal<uint8_t>(c * nctx); AB_sv = dal<float>(c * 16 * (size_t)nctx); AB_Mo = dal<float>(c * 96); AB_So = dal<float>(c * 96); AB_Acc = dal<float>(c * 96 * 256); AB_ctx = dal<float>(c * 4096); }
struct APar { int N, n_kv, n_pool, npp, n_top, split, nch, csz; };
__device__ __forceinline__ APar apar(int pos, int mut) { APar a; a.N = pos + 1; a.n_kv = ((a.N + 255) / 256) * 256; a.n_pool = a.N / 4; a.npp = max(64, ((a.n_pool + 1 + 63) / 64) * 64);
    a.n_top = min(a.npp, 512); if (mut == 6) a.n_top -= 1; a.split = a.n_kv >= 512 ? 1 : 0; a.nch = a.split ? 6 : 1; a.csz = a.split ? (a.n_kv + 5) / 6 : a.n_kv; return a; }
__global__ void k_idx_score_b(const float *IQ, const uint16_t *ipk, int pos0, float wgt, float *SC, size_t scs, int mut) {
    const int t = blockIdx.y; const APar a = apar(pos0 + t, mut); const float *iq = IQ + (size_t)t * 512; float *score = SC + (size_t)t * scs;
    int pp = blockIdx.x * blockDim.x + threadIdx.x; if (pp >= a.npp) return; if (pp >= a.n_pool) { score[pp] = -INFINITY; return; }
    float s = 0.0f; for (int h = 0; h < 4; h++) { float qk = vdot_f32h(128, iq + h * 128, ipk + (size_t)pp * 128); float rl = mut == 5 ? qk : (qk > 0.0f ? qk : 0.0f); s = fmaf(rl, wgt, s); }
    score[pp] = s + 0.0f;
}
__global__ void k_topk_b(const float *SC, size_t scs, int *IDX, int *TOPK, uint8_t *KEEP, int keeps, int pos0, int mut) {
    if (threadIdx.x) return; const int t = blockIdx.x; const APar a = apar(pos0 + t, mut);
    const float *sc = SC + (size_t)t * scs; int *idx = IDX + (size_t)t * scs, *topk = TOPK + (size_t)t * 512; uint8_t *keep = KEEP + (size_t)t * keeps;
    const int npp = a.npp, n_top = a.n_top, N = a.N, r = a.N - 1;
    for (int j = 0; j < npp; j++) idx[j] = j;
    long len = n_top;
    if (len >= 2) { long parent = (len - 2) / 2; while (true) { int v = idx[parent]; adjust_heap_(idx, parent, len, v, sc); if (parent == 0) break; parent--; } }
    for (int i = n_top; i < npp; i++) if (cg(sc, idx[i], idx[0])) { int v = idx[i]; idx[i] = idx[0]; adjust_heap_(idx, 0, len, v, sc); }
    for (long m = len; m > 1;) { m--; int v = idx[m]; idx[m] = idx[0]; adjust_heap_(idx, 0, m, v, sc); }
    if (n_top > 1) { int tt = idx[0]; idx[0] = idx[1]; idx[1] = tt; }
    for (int j = 0; j < n_top; j++) topk[j] = idx[j];
    for (int c = 0; c < N; c++) keep[c] = 0;
    for (int j = 0; j < n_top; j++) { int pp = idx[j]; if (pp < 0 || pp >= npp || !(sc[pp] > -INFINITY)) continue; for (int k = 0; k < 4; k++) keep[4 * pp + k] = 1; }
    int n_tail = (r + 1) % 4; for (int k = 0; k < n_tail; k++) keep[r - k] = 1;
}
__global__ void k_att_scores_b(const float *QN, const uint16_t *kc, int pos0, int h0, int nh, float kq_scale, float *SV, size_t svs) {
    const int t = blockIdx.y, N = pos0 + t + 1; int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= nh * N) return;
    const int hl = i / N, c = i % N, hd = h0 + hl, kvh = hd / 8;
    const uint16_t *kr = kc + (size_t)c * 512 + kvh * 256; const float *q = QN + (size_t)t * 4096 + hd * 256;
    float a[4][8]; for (int j = 0; j < 4; j++) for (int l = 0; l < 8; l++) a[j][l] = 0.f;
    for (int b = 0; b < 256; b += 32) for (int j = 0; j < 4; j++) for (int l = 0; l < 8; l++) a[j][l] = fmaf(h2f(kr[b + 8 * j + l]), q[b + 8 * j + l], a[j][l]);
    float acc[8]; for (int l = 0; l < 8; l++) acc[l] = (a[0][l] + a[1][l]) + (a[2][l] + a[3][l]);
    float rr[4]; for (int j = 0; j < 4; j++) rr[j] = acc[j] + acc[4 + j]; rr[0] += rr[2]; rr[1] += rr[3];
    float s = (rr[0] + rr[1]) * kq_scale; s += 0.0f; SV[(size_t)t * svs + (size_t)hl * N + c] = s;
}
__global__ void k_att_chunk_b(const float *SV, size_t svs, const uint16_t *vc, const uint8_t *KEEP, int keeps, int pos0, int h0, float *MO, float *SO, float *ACC, int mut) {
    const int t = blockIdx.z, hl = blockIdx.x, hd = h0 + hl, ch = blockIdx.y, d = threadIdx.x, kvh = hd / 8; const APar a = apar(pos0 + t, mut); if (ch >= a.nch) return;
    const float *sv = SV + (size_t)t * svs; const uint8_t *keep = KEEP + (size_t)t * keeps; float *Mo = MO + (size_t)t * 96, *So = SO + (size_t)t * 96, *Acc = ACC + (size_t)t * 96 * 256;
    const int N = a.N, n_kv = a.n_kv, last = a.N - 1, cs = a.csz, c0 = ch * cs, o = hl * a.nch + ch;
    if (c0 >= n_kv) { if (d == 0) { Mo[o] = -INFINITY; So[o] = -1.0f; } return; }
    int c1 = min(c0 + cs, n_kv), lim = mut == 7 ? last : last + 1; float M = -INFINITY, S = 0.0f, acc = 0.0f;
    for (int c = c0; c < c1 && c < lim; c++) {
        if (!keep[c]) continue; float s = sv[(size_t)hl * N + c]; float ms = 1.0f, vs = 1.0f;
        if (s > M) { float Mold = M; M = s; ms = g_expf(Mold - M); acc *= ms; } else vs = g_expf(s - M);
        acc = fmaf(h2f(vc[(size_t)c * 512 + kvh * 256 + d]), vs, acc); S = fmaf(S, ms, vs);
    }
    Acc[(size_t)o * 256 + d] = acc; if (d == 0) { Mo[o] = M; So[o] = S; }
}
__global__ void k_att_reduce_b(const float *MO, const float *SO, const float *ACC, int pos0, int h0, float *CTX, int mut) {
    const int t = blockIdx.y, hl = blockIdx.x, hd = h0 + hl, d = threadIdx.x; const APar a = apar(pos0 + t, mut); const int nch = a.nch, split = a.split;
    const float *Mo = MO + (size_t)t * 96, *So = SO + (size_t)t * 96, *Acc = ACC + (size_t)t * 96 * 256; float *ctx = CTX + (size_t)t * 4096;
    if (!split) { float S = So[hl]; float inv = S == 0 ? 0.0f : __fdiv_rn(1.0f, S); ctx[hd * 256 + d] = Acc[(size_t)hl * 256 + d] * inv; return; }
    float Mf = -INFINITY, Sf = 0.0f, Vf = 0.0f;
    for (int ch = 0; ch < nch; ch++) { int o = hl * nch + ch; float Sc = So[o]; if (Sc < 0.0f || Sc == 0.0f) continue; float Mc = Mo[o];
        float Mn = fmaxf(Mf, Mc), so = g_expf(Mf - Mn), sn = g_expf(Mc - Mn);
#ifndef REDUCE_UNFUSED
        Vf = fmaf(Vf, so, Acc[(size_t)o * 256 + d] * sn); Sf = fmaf(Sf, so, Sc * sn); Mf = Mn; }
#else
        Vf = Vf * so + Acc[(size_t)o * 256 + d] * sn; Sf = Sf * so + Sc * sn; Mf = Mn; }
#endif
    if (Sf != 0.0f) { float inv = __fdiv_rn(1.0f, Sf); Vf *= inv; } ctx[hd * 256 + d] = Vf;
}
// session 142: env FA=4. k_att_reduce_b + k_gate_mul fused: same reduce arithmetic as k_att_reduce_b (same operand order,
// same fmaf / __fdiv_rn), then y = Vf * sigm(gate) exactly as k_gate_mul (y[i] = x[i] * sigm(g[i])), written straight to B_agated.
// Only the head range [h0, h0 + gridDim.x) is written (same range k_att_reduce_b writes into AB_ctx).
__global__ void k_att_reduce_gate_b(const float *MO, const float *SO, const float *ACC, int pos0, int h0, const float *GATE, float *GATED, int mut) {
    const int t = blockIdx.y, hl = blockIdx.x, hd = h0 + hl, d = threadIdx.x; const APar a = apar(pos0 + t, mut); const int nch = a.nch, split = a.split;
    const float *Mo = MO + (size_t)t * 96, *So = SO + (size_t)t * 96, *Acc = ACC + (size_t)t * 96 * 256; float Vf;
    if (!split) { float S = So[hl]; float inv = S == 0 ? 0.0f : __fdiv_rn(1.0f, S); Vf = Acc[(size_t)hl * 256 + d] * inv; }
    else {
        float Mf = -INFINITY, Sf = 0.0f; Vf = 0.0f;
        for (int ch = 0; ch < nch; ch++) { int o = hl * nch + ch; float Sc = So[o]; if (Sc < 0.0f || Sc == 0.0f) continue; float Mc = Mo[o];
            float Mn = fmaxf(Mf, Mc), so = g_expf(Mf - Mn), sn = g_expf(Mc - Mn);
            Vf = fmaf(Vf, so, Acc[(size_t)o * 256 + d] * sn); Sf = fmaf(Sf, so, Sc * sn); Mf = Mn; }
        if (Sf != 0.0f) { float inv = __fdiv_rn(1.0f, Sf); Vf *= inv; }
    }
    const size_t gi = (size_t)t * 4096 + (size_t)hd * 256 + d;
    GATED[gi] = Vf * sigm(GATE[gi]);
}
#include "attnf.inc"
#include "attpf.inc"
#include "attsf.inc"
#include "attsf3.inc"   // session 80
#include "kqs.inc"
#include "kqs2.inc"   // session 95
#include "idxf.inc"   // session 21
#include "wvpf.inc"   // session 22
#include "wvg.inc"   // session 79
#include "wvsc.inc"
#include "wvsc2.inc"
#include "wvsc3.inc"   // session 94
#include "wvf1.inc"   // session 36
#include "attsf1.inc"   // session 37
#include "fapf.inc"   // session 137
// k_topk_radix - session 182: 4-pass 8-bit MSB radix-select top-k for nppmax > 8192 (up to full CTX=131072/262144+).
// 0 extra VRAM, ~17 KB LDS (16 waves x 256 buckets). Exact match to k_topk_b: strict-cut (or -INF threshold) writes keep[]
// in parallel with coalesced 32-bit stores; rare finite tie across the n_top boundary falls back to exact k_topk_b on thread 0.
static int G_TOPK_FORCE_B = 0;
__device__ __forceinline__ uint32_t topk_f2u(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x007FFFFFu; // NaN -> -INF
    if (u == 0x80000000u) u = 0u; // -0.0f == +0.0f
    return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}
__global__ __launch_bounds__(1024) void k_topk_radix(const float *SC, size_t scs, int *IDX, int *TOPK, uint8_t *KEEP, int keeps, int pos0, int mut, int *fb) {
    const int t = blockIdx.x, tid = threadIdx.x, wave = tid >> 6;
    const APar a = apar(pos0 + t, mut);
    const float *sc = SC + (size_t)t * scs;
    uint8_t *keep = KEEP + (size_t)t * keeps;
    const int npp = a.npp, n_top = a.n_top, N = a.N;
    __shared__ uint32_t H[16][256];
    __shared__ uint32_t TOT[256];
    __shared__ uint32_t S_PREFIX, S_MASK;
    __shared__ int S_REM, S_DONE, S_AMB;
    if (tid == 0) { S_PREFIX = 0u; S_MASK = 0u; S_REM = n_top; S_DONE = (n_top <= 0 || n_top >= npp) ? 1 : 0; S_AMB = 0; }
    __syncthreads();
    if (!S_DONE) {
        for (int pass = 0; pass < 4; pass++) {
            const int shift = 24 - pass * 8;
            const uint32_t pfx = S_PREFIX, msk = S_MASK;
            for (int i = tid; i < 4096; i += 1024) H[i >> 8][i & 255] = 0u;
            __syncthreads();
            for (int j = tid; j < npp; j += 1024) {
                uint32_t k = topk_f2u(sc[j]);
                if ((k & msk) == pfx) atomicAdd(&H[wave][(k >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid < 256) {
                uint32_t s = 0u;
                for (int w = 0; w < 16; w++) s += H[w][tid];
                TOT[tid] = s;
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t gt = 0u;
                for (int b = 255; b >= 0; b--) {
                    uint32_t c = TOT[b];
                    if (gt + c >= (uint32_t)S_REM) {
                        S_PREFIX |= ((uint32_t)b << shift);
                        S_MASK |= (0xFFu << shift);
                        S_REM -= (int)gt;
                        if (c == (uint32_t)S_REM) {
                            S_DONE = 1;
                        } else if (pass == 3) {
                            if (S_PREFIX > 0x007FFFFFu) S_AMB = 1;
                            S_DONE = 1;
                        }
                        break;
                    }
                    gt += c;
                }
            }
            __syncthreads();
            if (S_DONE) break;
        }
    }
    if (S_AMB) {
        if (tid) return;
        atomicAdd(fb, 1);
        int *idx = IDX + (size_t)t * scs, *topk = TOPK + (size_t)t * 512;
        const int r = N - 1;
        for (int j = 0; j < npp; j++) idx[j] = j;
        long len = n_top;
        if (len >= 2) { long parent = (len - 2) / 2; while (true) { int v = idx[parent]; adjust_heap_(idx, parent, len, v, sc); if (parent == 0) break; parent--; } }
        for (int i = n_top; i < npp; i++) if (cg(sc, idx[i], idx[0])) { int v = idx[i]; idx[i] = idx[0]; adjust_heap_(idx, 0, len, v, sc); }
        for (long m = len; m > 1;) { m--; int v = idx[m]; idx[m] = idx[0]; adjust_heap_(idx, 0, m, v, sc); }
        if (n_top > 1) { int tt = idx[0]; idx[0] = idx[1]; idx[1] = tt; }
        for (int j = 0; j < n_top; j++) topk[j] = idx[j];
        for (int c = 0; c < N; c++) keep[c] = 0;
        for (int j = 0; j < n_top; j++) { int pp = idx[j]; if (pp < 0 || pp >= npp || !(sc[pp] > -INFINITY)) continue; for (int k = 0; k < 4; k++) keep[4 * pp + k] = 1; }
        int n_tail = (r + 1) % 4; for (int k = 0; k < n_tail; k++) keep[r - k] = 1;
        return;
    }
    const uint32_t pfx = S_PREFIX, msk = S_MASK;
    const int n_pool = a.n_pool;
    const bool aligned4 = (((uintptr_t)keep & 3u) == 0u);
    for (int pp = tid; pp < n_pool; pp += 1024) {
        float v = sc[pp];
        uint8_t sel = (n_top > 0 && v > -INFINITY && (n_top >= npp || (topk_f2u(v) & msk) >= pfx)) ? 1 : 0;
        if (aligned4) ((uint32_t *)keep)[pp] = sel ? 0x01010101u : 0u;
        else { keep[4 * pp] = sel; keep[4 * pp + 1] = sel; keep[4 * pp + 2] = sel; keep[4 * pp + 3] = sel; }
    }
    const int n_tail = N & 3;
    if (tid < n_tail) keep[4 * n_pool + tid] = 1;
}
static void attn_batched(LState &s, int p0, int n) {
    for (int t0 = 0; t0 < n; t0 += ATB) {
        const int tb = std::min(ATB, n - t0), pos0 = p0 + t0, Nmax = pos0 + tb; if (Nmax > NCTX) { fprintf(stderr, "position %d over context %d\n", Nmax - 1, NCTX); exit(7); }
        const int nppmax = std::max(64, ((Nmax / 4 + 1 + 63) / 64) * 64); const size_t svs = (size_t)16 * NCTX;
        if (n > 1 && G_IDXF == 1) hipLaunchKernelGGL(k_idx_score_f, dim3((nppmax + 255) / 256, tb), dim3(256), 0, 0, B_iq + (size_t)t0 * 512, s.ipk, pos0, 1.0f / sqrtf(128.0f), AB_sc, AB_npp, G_MUT); else
        if (n > 1 && G_ATTSF) hipLaunchKernelGGL(k_idx_score_t, dim3((nppmax + 255) / 256, tb), dim3(256), 0, 0, B_iq + (size_t)t0 * 512, s.ipk, pos0, 1.0f / sqrtf(128.0f), AB_sc, AB_npp, G_MUT); else
        hipLaunchKernelGGL(k_idx_score_b, dim3((nppmax + 63) / 64, tb), dim3(64), 0, 0, B_iq + (size_t)t0 * 512, s.ipk, pos0, 1.0f / sqrtf(128.0f), AB_sc, AB_npp, G_MUT);
        pp_lap(PP_AIDX);   // index scores (all n since session 18)
        static int topk_fb_init = 0; if (!topk_fb_init) { topk_fb_init = 1; const char *e = getenv("TOPK_FORCE_B"); if (e && atoi(e)) G_TOPK_FORCE_B = 1; }
        if (n == 1 && G_ATTF && nppmax <= 8192) { if (!ATF_FB) ATF_FB = dal<int>(1); ATF_CALLS++;
            hipLaunchKernelGGL(k_topk_f, dim3(1), dim3(1024), 0, 0, AB_sc, AB_idx, AB_topk, AB_keep, pos0, G_MUT, ATF_FB); } else
        if (n > 1 && G_ATTPF && nppmax <= 8192) { if (!ATF_FB) ATF_FB = dal<int>(1); ATPF_CALLS += tb;
            hipLaunchKernelGGL(k_topk_fb, dim3(tb), dim3(1024), 0, 0, AB_sc, AB_npp, AB_idx, AB_topk, AB_keep, NCTX, pos0, G_MUT, ATF_FB); } else
        if (!G_TOPK_FORCE_B && ((n == 1 && G_ATTF) || (n > 1 && G_ATTPF)) && nppmax > 8192) { if (!ATF_FB) ATF_FB = dal<int>(1); if (n == 1) ATF_CALLS++; else ATPF_CALLS += tb;
            hipLaunchKernelGGL(k_topk_radix, dim3(tb), dim3(1024), 0, 0, AB_sc, AB_npp, AB_idx, AB_topk, AB_keep, NCTX, pos0, G_MUT, ATF_FB); } else
        hipLaunchKernelGGL(k_topk_b, dim3(tb), dim3(1), 0, 0, AB_sc, AB_npp, AB_idx, AB_topk, AB_keep, NCTX, pos0, G_MUT);
        pp_lap(PP_ATOPK);
        if (n > 1 && (G_FA == 1 || ((G_FA == 2 || G_FA == 3 || G_FA == 4) && Nmax <= 512)) && G_MOUTF != 2 && A_H0 % 8 == 0 && A_NH % 8 == 0) {   // session 137/138: single-pass FlashAttention
            hipLaunchKernelGGL(k_att_fa_pf, dim3(A_NH / 8, tb), dim3(256), 0, 0,
                B_aqn + (size_t)t0 * 4096, s.kc, s.vc, AB_keep, NCTX, pos0, A_H0, 1.0f / sqrtf(256.0f),
                B_agate + (size_t)t0 * 4096, B_agated + (size_t)t0 * 4096, G_MUT);
            pp_lap(PP_AV);
            CK(hipGetLastError());
            continue;
        }
        if (n > 1 && G_FA == 3 && Nmax > 512 && G_MOUTF != 2 && A_H0 % 8 == 0 && A_NH % 8 == 0) {   // session 140: Br=4 multi-token Q-tiled 6-way split-K FlashAttention
            hipLaunchKernelGGL(k_att_fa_pf_m4_sk, dim3(A_NH / 8, 6, (tb + 3) / 4), dim3(256), 0, 0,
                B_aqn + (size_t)t0 * 4096, s.kc, s.vc, AB_keep, NCTX, pos0, tb, A_H0, 1.0f / sqrtf(256.0f),
                AB_Mo, AB_So, AB_Acc, G_MUT);
            hipLaunchKernelGGL(k_att_reduce_b, dim3(A_NH, tb), dim3(256), 0, 0, AB_Mo, AB_So, AB_Acc, pos0, A_H0, AB_ctx, G_MUT);
            hipLaunchKernelGGL(k_gate_mul, dim3((tb * 4096 + 255) / 256), dim3(256), 0, 0, AB_ctx, B_agate + (size_t)t0 * 4096, B_agated + (size_t)t0 * 4096, tb * 4096);
            pp_lap(PP_AV);
            CK(hipGetLastError());
            continue;
        }
        if (n > 1 && G_FA == 4 && Nmax > 512 && G_MOUTF != 2 && A_H0 % 8 == 0 && A_NH % 8 == 0) {   // session 142: FA=2 6-way split-K FlashAttention + fused reduce+gate
            hipLaunchKernelGGL(k_att_fa_pf_sk, dim3(A_NH / 8, 6, tb), dim3(256), 0, 0,
                B_aqn + (size_t)t0 * 4096, s.kc, s.vc, AB_keep, NCTX, pos0, A_H0, 1.0f / sqrtf(256.0f),
                AB_Mo, AB_So, AB_Acc, G_MUT);
            hipLaunchKernelGGL(k_att_reduce_gate_b, dim3(A_NH, tb), dim3(256), 0, 0, AB_Mo, AB_So, AB_Acc, pos0, A_H0, B_agate + (size_t)t0 * 4096, B_agated + (size_t)t0 * 4096, G_MUT);
            pp_lap(PP_AV);
            CK(hipGetLastError());
            continue;
        }
        if (n > 1 && n <= 4 && G_FA == 2 && Nmax > 512 && G_MOUTF != 2 && A_H0 % 8 == 0 && A_NH % 8 == 0) {   // session 153: high-split-K small-n FA + fused reduce+gate
            const int max_nch = std::min(48, (ATB * 96) / (tb * A_NH));
            const int want_nch = std::min(max_nch, std::max(6, (192 + tb * (A_NH / 8) - 1) / (tb * (A_NH / 8))));
            const int nch = std::max(1, std::min(want_nch, (Nmax + 31) / 32));
            const int cs = (Nmax + nch - 1) / nch;
            const int stride_t = A_NH * nch;
            hipLaunchKernelGGL(k_att_fa_dec_sk, dim3(tb, A_NH / 8, nch), dim3(256), 0, 0,
                B_aqn + (size_t)t0 * 4096, s.kc, s.vc, AB_keep, NCTX, pos0, A_H0, 1.0f / sqrtf(256.0f),
                nch, cs, stride_t, AB_Mo, AB_So, AB_Acc, G_MUT);
            hipLaunchKernelGGL(k_att_reduce_gate_sk, dim3(A_NH, tb), dim3(256), 0, 0,
                AB_Mo, AB_So, AB_Acc, nch, stride_t, A_H0, B_agate + (size_t)t0 * 4096, B_agated + (size_t)t0 * 4096);
            pp_lap(PP_AV);
            CK(hipGetLastError());
            continue;
        }
        if (n > 1 && G_FA == 2 && Nmax > 512 && G_MOUTF != 2 && A_H0 % 8 == 0 && A_NH % 8 == 0) {   // session 138: 6-way split-K FlashAttention
            hipLaunchKernelGGL(k_att_fa_pf_sk, dim3(A_NH / 8, 6, tb), dim3(256), 0, 0,
                B_aqn + (size_t)t0 * 4096, s.kc, s.vc, AB_keep, NCTX, pos0, A_H0, 1.0f / sqrtf(256.0f),
                AB_Mo, AB_So, AB_Acc, G_MUT);
            hipLaunchKernelGGL(k_att_reduce_b, dim3(A_NH, tb), dim3(256), 0, 0, AB_Mo, AB_So, AB_Acc, pos0, A_H0, AB_ctx, G_MUT);
            hipLaunchKernelGGL(k_gate_mul, dim3((tb * 4096 + 255) / 256), dim3(256), 0, 0, AB_ctx, B_agate + (size_t)t0 * 4096, B_agated + (size_t)t0 * 4096, tb * 4096);
            pp_lap(PP_AV);
            CK(hipGetLastError());
            continue;
        }
        if (n > 1 && G_ATTSF == 3 && G_KQS == 2 && A_H0 % 8 == 0 && A_NH % 8 == 0) hipLaunchKernelGGL(k_att_scores_k8, dim3((Nmax + 255) / 256, A_NH / 8, tb), dim3(256), 0, 0, B_aqn + (size_t)t0 * 4096, s.kc, pos0, A_H0, 1.0f / sqrtf(256.0f), AB_sv, svs, AB_keep, NCTX); else   // session 124
        if (n > 1 && G_ATTSF == 3 && G_KQS == 1 && A_H0 % 4 == 0 && A_NH % 4 == 0) hipLaunchKernelGGL(k_att_scores_k4, dim3((Nmax + 255) / 256, A_NH / 4, tb), dim3(256), 0, 0, B_aqn + (size_t)t0 * 4096, s.kc, pos0, A_H0, 1.0f / sqrtf(256.0f), AB_sv, svs, AB_keep, NCTX); else   // session 95
        if (n > 1 && G_ATTSF == 3 && A_H0 % 4 == 0 && A_NH % 4 == 0) hipLaunchKernelGGL(k_att_scores_q4, dim3((Nmax + 63) / 64, A_NH / 4, tb), dim3(256), 0, 0, B_aqn + (size_t)t0 * 4096, s.kc, pos0, A_H0, 1.0f / sqrtf(256.0f), AB_sv, svs); else   // session 80
        if (((n > 1 && G_ATTSF == 1) || (n == 1 && G_ATTSF1 == 1)) && A_H0 % 4 == 0 && A_NH % 4 == 0) hipLaunchKernelGGL((k_att_scores_t<4>), dim3((Nmax + 255) / 256, A_NH / 4, tb), dim3(256), 0, 0, B_aqn + (size_t)t0 * 4096, s.kc, pos0, A_H0, 1.0f / sqrtf(256.0f), AB_sv, svs); else
        if (((n > 1 && G_ATTSF == 2) || (n == 1 && G_ATTSF1 == 2)) && A_H0 % 2 == 0 && A_NH % 2 == 0) hipLaunchKernelGGL((k_att_scores_t<2>), dim3((Nmax + 255) / 256, A_NH / 2, tb), dim3(256), 0, 0, B_aqn + (size_t)t0 * 4096, s.kc, pos0, A_H0, 1.0f / sqrtf(256.0f), AB_sv, svs); else
        hipLaunchKernelGGL(k_att_scores_b, dim3((A_NH * Nmax + 63) / 64, tb), dim3(64), 0, 0, B_aqn + (size_t)t0 * 4096, s.kc, pos0, A_H0, A_NH, 1.0f / sqrtf(256.0f), AB_sv, svs);
        pp_lap(PP_ASC);
        if (n > 1 && G_WVG == 1 && G_WVSC == 3 && A_H0 % 8 == 0 && A_NH % 8 == 0) hipLaunchKernelGGL(k_att_chunk_s3, dim3(A_NH / 8, 6, tb), dim3(256), 0, 0, AB_sv, svs, s.vc, AB_keep, NCTX, pos0, A_H0, AB_Mo, AB_So, AB_Acc, G_MUT); else
        if (n > 1 && G_WVG == 1 && G_WVSC == 2 && A_H0 % 8 == 0 && A_NH % 8 == 0) hipLaunchKernelGGL(k_att_chunk_s2, dim3(A_NH / 8, 6, tb), dim3(256), 0, 0, AB_sv, svs, s.vc, AB_keep, NCTX, pos0, A_H0, AB_Mo, AB_So, AB_Acc, G_MUT); else
        if (n > 1 && G_WVG == 1 && G_WVSC == 1 && A_H0 % 8 == 0 && A_NH % 8 == 0) hipLaunchKernelGGL(k_att_chunk_s, dim3(A_NH / 8, 6, tb), dim3(256), 0, 0, AB_sv, svs, s.vc, AB_keep, NCTX, pos0, A_H0, AB_Mo, AB_So, AB_Acc, G_MUT); else   // session 94
        if (n > 1 && G_WVG == 1 && A_H0 % 8 == 0 && A_NH % 8 == 0) hipLaunchKernelGGL(k_att_chunk_g, dim3(A_NH / 8, 6, tb), dim3(256), 0, 0, AB_sv, svs, s.vc, AB_keep, NCTX, pos0, A_H0, AB_Mo, AB_So, AB_Acc, G_MUT); else   // session 79
        if ((n > 1 || G_WVF1 == 1) && G_WVPF == 1) hipLaunchKernelGGL(k_att_chunk_w, dim3(A_NH, 6, tb), dim3(256), 0, 0, AB_sv, svs, s.vc, AB_keep, NCTX, pos0, A_H0, AB_Mo, AB_So, AB_Acc, G_MUT); else
        hipLaunchKernelGGL(k_att_chunk_b, dim3(A_NH, 6, tb), dim3(256), 0, 0, AB_sv, svs, s.vc, AB_keep, NCTX, pos0, A_H0, AB_Mo, AB_So, AB_Acc, G_MUT);
        hipLaunchKernelGGL(k_att_reduce_b, dim3(A_NH, tb), dim3(256), 0, 0, AB_Mo, AB_So, AB_Acc, pos0, A_H0, AB_ctx, G_MUT);
        if (G_MOUTF == 2 && n > 1 && A_H0 == 0 && A_NH == 16 && !G_NOMM) { hipLaunchKernelGGL(k_gate_mul_q, dim3((tb * 4096 + 255) / 256), dim3(256), 0, 0, AB_ctx, B_agate + (size_t)t0 * 4096, BA_D0 + (size_t)t0 * 128, BA_Q + (size_t)t0 * 4096, tb * 4096); if (t0 + tb >= n) BA_PREQ = B_agated; } else
        hipLaunchKernelGGL(k_gate_mul, dim3((tb * 4096 + 255) / 256), dim3(256), 0, 0, AB_ctx, B_agate + (size_t)t0 * 4096, B_agated + (size_t)t0 * 4096, tb * 4096);
        pp_lap(PP_AV);   // session 21 PROF fix: without this lap, sub-batch k's weighted-V kernels were counted in sub-batch k+1's index-score lap
        CK(hipGetLastError());
    }
}

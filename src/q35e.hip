// q35e.hip - Inference MI50 step 9b: full-model engine for Qwen4-35B-A3B (Unsloth UD-Q4_K_XL GGUF) on one MI50 32 GB (gfx906, HIP).
// Correct before fast: one token at a time through every layer, using the step-9a kernels (kern_l.inc), each checked stage by stage
// against the from-scratch CPU reference (step07 full.cpp). KV cache f16 (as the reference; it has no q8_0 path). MTP block 40 is not used.
// Tokens are run layer-major (all tokens of a span through layer 0, then layer 1, ...). For a causal model with per-layer state this gives
// exactly the same numbers as token-major order, and lets the engine stream one layer's weights at a time (STREAM mode, about 1 GiB of card
// memory) or keep all weights on the card (RESIDENT=1, about 24 GiB, needs :8098 stopped).
// Modes: q35e teacher|ppl|gen <shard1.gguf> <shard2.gguf>   (settings by environment variables, see main)
// Build: hipcc --offload-arch=gfx906 -O2 -ffp-contract=off -std=c++17 -Wno-unused-result -o q35e q35e.hip
#include "kern_l.inc"
// Session 158: stream redirection for MTP verify HIP graph capture (G_STR == 0 everywhere outside graph capture/replay)
static hipStream_t G_STR = 0;
static inline hipStream_t cur_stream(hipStream_t s) { return s ? s : G_STR; }
#ifdef hipLaunchKernelGGL
#undef hipLaunchKernelGGL
#define hipLaunchKernelGGL(kernelName, numBlocks, numThreads, memPerBlock, streamId, ...) \
    hipLaunchKernelGGLInternal((kernelName), numBlocks, numThreads, memPerBlock, cur_stream(streamId), __VA_ARGS__)
#endif
#include <map>
#include <set>
#include <chrono>
#include <vector>
#include <dirent.h>
#include <unistd.h>

// G_MUT (planted-bug code, env MUT) is defined in kern_l.inc
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static int NCTX = 0, NPPMAX = 64; static bool RESIDENT = false;
static GModel MD;
// ------------------------------------------------------------------ weights on the card
static bool q8rp_on(); static double Q8RP_T = 0; static long Q8RP_N = 0;   // session 41 (q8rp.inc)
struct DW { uint8_t *d = nullptr; const GTensor *t = nullptr; size_t rb = 0, bytes = 0; int K = 0, N = 0; bool rp = false; };   // rp: session 41 Q8RP planes
static std::map<std::string, DW> WS;
static size_t W_BYTES = 0, W_PEAK = 0, W_MOVED = 0; static double T_LOAD = 0;
static DW &getW(const std::string &n) {
    auto it = WS.find(n); if (it != WS.end()) return it->second;
    double t0 = now_s(); DW w; w.t = &MD.T(n);
    if (w.t->shard != 1) { fprintf(stderr, "refusing to put shard-2 tensor %s on the card\n", n.c_str()); exit(5); }
    std::vector<uint8_t> h = MD.load(n); w.K = (int)w.t->ne[0]; w.N = (int)w.t->ne[1]; w.rb = g_type_bytes(w.t->type, w.K); w.bytes = h.size();
    if (w.t->type == 8 && q8rp_on()) { const double r0 = now_s(); const size_t nbk = (size_t)w.N * (w.K / 32);   // session 41: Q8_0 -> qs plane + d plane
        if (w.K % 32 || h.size() != nbk * 34 || w.rb != (size_t)(w.K / 32) * 34) { fprintf(stderr, "Q8RP: unexpected Q8_0 layout %s\n", n.c_str()); exit(5); }
        std::vector<uint8_t> o(h.size()); uint8_t *qs = o.data(), *dp = o.data() + (size_t)w.N * w.K;
        for (size_t i = 0; i < nbk; i++) { memcpy(dp + 2 * i, h.data() + 34 * i, 2); memcpy(qs + 32 * i, h.data() + 34 * i + 2, 32); }
        h.swap(o); w.rp = true; Q8RP_T += now_s() - r0; Q8RP_N++; }
    CK(hipMalloc(&w.d, h.size())); CK(hipMemcpy(w.d, h.data(), h.size(), hipMemcpyHostToDevice));
    W_BYTES += h.size(); W_MOVED += h.size(); W_PEAK = std::max(W_PEAK, W_BYTES); T_LOAD += now_s() - t0; return WS[n] = w;
}
static const float *FW(const std::string &n) { return (const float *)getW(n).d; }
static bool pre_of(const std::string &n, const std::string &p) { return n.compare(0, p.size(), p) == 0; }
static std::string LP(int il) { return "blk." + std::to_string(il) + "."; }
static size_t prefix_bytes(const std::string &p) { size_t b = 0; for (auto &kv : MD.idx) if (pre_of(kv.first, p)) { const GTensor &t = MD.T(kv.first); if (t.shard == 1) b += t.nbytes; } return b; }
static void load_prefix(const std::string &p) { for (auto &kv : MD.idx) if (pre_of(kv.first, p) && MD.T(kv.first).shard == 1) getW(kv.first); }
static void free_prefix(const std::string &p) { for (auto it = WS.begin(); it != WS.end();) if (pre_of(it->first, p)) { CK(hipFree(it->second.d)); W_BYTES -= it->second.bytes; it = WS.erase(it); } else ++it; }
static void load_globals() { getW("output.weight"); getW("output_hc_norm.weight"); getW("output_hc_down.weight"); getW("output_hc_up.weight"); }
static size_t globals_bytes() { return MD.T("output.weight").nbytes + MD.T("output_hc_norm.weight").nbytes + MD.T("output_hc_down.weight").nbytes + MD.T("output_hc_up.weight").nbytes; }
#include "mvf.inc"
#include "headw.inc"   // session 98
#include "mvu.inc"   // session 101
#include "sdu.inc"   // session 113
#include "minf.inc"   // session 32
#include "mvq8f.inc"   // session 40
#include "hcdw.inc"   // session 42
#include "mwu.inc"   // session 102
#include "hcrf1.inc"   // session 43
#include "hcuw.inc"   // session 46
#include "mvs.inc"   // session 55
#include "rtf1.inc"   // session 34
#include "aprepf1.inc"   // session 35
#include "q8qf.inc"   // session 38
#include "q8qd.inc"   // session 39
#include "q8rp.inc"   // session 41
#include "sgf.inc"   // session 66
// ------------------------------------------------------------------ matrix-vector wrapper (as step 9a)
static float *ACT_X; static uint16_t *ACT_D0; static int8_t *ACT_Q; static float *ACT_DK; static int16_t *ACT_BS;
static inline bool q5kf_on();
static void q5k_fast_run(const uint8_t *, size_t, int, int, const float *, int, float *);
static void glin(const std::string &name, const float *x, float *out, int nslot = 1, int xs = 0, const int *ids = nullptr) {
    DW &w = getW(name); int ty = w.t->type, K = w.K, N = w.N, nx = xs ? nslot * xs : K; size_t es = (size_t)w.N * w.rb;
    if (ty == 8) { const bool d1 = G_CUR_N == 1; if (G_PROFQ && d1) pp_q8lap(0);
        const bool reuse = G_Q8QD == 1 && d1 && nslot == 1 && !ids && Q8QD_X == x && Q8QD_NX == nx;   // session 39
        Q8QD_X = (d1 && nslot == 1 && !ids) ? x : nullptr; Q8QD_NX = nx;
        if (reuse) {} else
        if (G_Q8QF == 1 && d1) hipLaunchKernelGGL(k_quant_q8_0_p, dim3((nx + 255) / 256), dim3(256), 0, 0, x, nx / 32, ACT_D0, ACT_Q); else   // session 38
        hipLaunchKernelGGL(k_quant_q8_0, dim3((nx / 32 + 63) / 64), dim3(64), 0, 0, x, nx / 32, ACT_D0, ACT_Q);
        if (G_PROFQ && d1) pp_q8lap(1);
        if (w.rp) { if (nslot != 1 || ids) { fprintf(stderr, "Q8RP: slot matvec on %s\n", name.c_str()); exit(5); }
            hipLaunchKernelGGL(k_mv_q8_0_rp, dim3((N + 3) / 4, 1), dim3(256), 0, 0, w.d, (size_t)0, (size_t)0, N, K, ACT_D0, ACT_Q, 0, (const int *)nullptr, out); } else   // session 41
        if (G_MVS == 2 && G_CUR_N == 1 && nslot == 1 && !ids && N == 2048 && !w.rp && (K & 511) == 0 && (w.rb & 15) == 0 && !((uintptr_t)w.d & 15)) hipLaunchKernelGGL(k_mv_q8_0s2<2>, dim3((N + 7) / 8), dim3(256), 0, 0, w.d, w.rb, N, K, ACT_D0, ACT_Q, out); else   // session 56
        if (G_MVS == 3 && G_CUR_N == 1 && nslot == 1 && !ids && N == 2048 && !w.rp && (K & 2047) == 0 && (w.rb & 15) == 0 && !((uintptr_t)w.d & 15)) hipLaunchKernelGGL((k_mv_q8_0s3<4, 32>), dim3((N + 15) / 16), dim3(256), 0, 0, w.d, w.rb, N, K, ACT_D0, ACT_Q, out); else   // session 57 (gdn_out, attn_o)
        if (G_MVS == 4 && G_CUR_N == 1 && nslot == 1 && !ids && N == 2048 && !w.rp && (K & 2047) == 0 && (w.rb & 15) == 0 && !((uintptr_t)w.d & 15)) hipLaunchKernelGGL(k_mv_q8_0w, dim3((N + 3) / 4), dim3(256), 0, 0, w.d, w.rb, N, K, ACT_D0, ACT_Q, out); else   // session 58 (gdn_out, attn_o)
        if (G_MVS >= 1 && G_HCUW == 2 && G_CUR_N == 1 && nslot == 1 && !ids && N >= 4096 && !w.rp && (K & 511) == 0 && (w.rb & 15) == 0 && !((uintptr_t)w.d & 15)) hipLaunchKernelGGL(k_mv_q8_0s, dim3((N + 31) / 32), dim3(256), 0, 0, w.d, w.rb, N, K, ACT_D0, ACT_Q, out); else   // session 55
        if (G_HCUW == 2 && G_CUR_N == 1 && nslot == 1 && !ids && N >= 4096 && !w.rp) hipLaunchKernelGGL(k_mv_q8_0r8, dim3((N + 31) / 32), dim3(256), 0, 0, w.d, w.rb, N, K, ACT_D0, ACT_Q, out); else   // session 47 (large-N decode Q8_0: qkv_gate, attn_q)
        if (G_MWU == 1 && G_HCDW == 2 && G_CUR_N == 1 && nslot == 1 && !ids && K <= 8192 && (K & 255) == 0 && N <= 512 && !w.rp) hipLaunchKernelGGL(k_mv_q8_0_mwu, dim3(N), dim3(256), 0, 0, w.d, w.rb, K, ACT_D0, ACT_Q, out); else   // session 102
        if (G_HCDW == 2 && G_CUR_N == 1 && nslot == 1 && !ids && K <= 8192 && N <= 512 && !w.rp) hipLaunchKernelGGL(k_mv_q8_0_mw, dim3(N), dim3(256), 0, 0, w.d, w.rb, K, ACT_D0, ACT_Q, out); else   // session 42
        if (G_MVQ8F >= 1 && G_CUR_N == 1 && nslot == 1 && !ids && (K & 255) == 0) hipLaunchKernelGGL(k_mv_q8_0g, dim3((N + 3) / 4), dim3(256), 0, 0, w.d, w.rb, N, K, ACT_D0, ACT_Q, out); else   // session 40
        if (G_MINF == 1 && G_CUR_N == 1 && nslot == 1 && !ids) hipLaunchKernelGGL(k_mv_q8_0r8, dim3((N + 31) / 32), dim3(256), 0, 0, w.d, w.rb, N, K, ACT_D0, ACT_Q, out); else   // session 32
        if (G_SDU == 1 && K == 512 && d1 && nslot == 1 && !ids) hipLaunchKernelGGL(k_mv_q8_0f_sd, dim3((N + 3) / 4, nslot), dim3(256), 0, 0, w.d, w.rb, es, N, K, ACT_D0, ACT_Q, xs, ids, out); else   // session 113
        if (G_MVU == 1 && (K % 2048) == 0) hipLaunchKernelGGL(k_mv_q8_0u, dim3((N + 3) / 4, nslot), dim3(256), 0, 0, w.d, w.rb, es, N, K, ACT_D0, ACT_Q, xs, ids, out); else   // session 101
        if ((G_MVF & 2)) hipLaunchKernelGGL(k_mv_q8_0f, dim3((N + 3) / 4, nslot), dim3(256), 0, 0, w.d, w.rb, es, N, K, ACT_D0, ACT_Q, xs, ids, out); else
        hipLaunchKernelGGL(k_mv_q8_0, dim3(N, nslot), dim3(64), 0, 0, w.d, w.rb, es, N, K, ACT_D0, ACT_Q, xs, ids, out);
        if (G_PROFQ && G_CUR_N == 1) pp_q8mv(name); }
    else if (ty == 13 && nslot == 1 && !ids && q5kf_on()) { q8qd_clear(); q5k_fast_run(w.d, w.rb, N, K, x, 1, out); }
    else if (ty == 12 || ty == 13 || ty == 14) { q8qd_clear(); hipLaunchKernelGGL(k_quant_q8_K, dim3((nx / 256 + 63) / 64), dim3(64), 0, 0, x, nx / 256, ACT_DK, ACT_Q, ACT_BS, 0);
        if (ty == 14 && G_HEADW == 1 && K == 2048 && !(((uintptr_t)w.d | (uintptr_t)w.rb | (uintptr_t)es) & 15) && !((uintptr_t)ACT_Q & 7) && !(xs & 7)) hipLaunchKernelGGL(k_mv_q6kw, dim3((N + 3) / 4, nslot), dim3(256), 0, 0, w.d, w.rb, es, N, K, ACT_DK, ACT_Q, xs, ids, out); else   // session 98
        if (ty == 14 && G_HEADW == 2 && K == 2048) hipLaunchKernelGGL(k_mv_q6kb, dim3((N + 3) / 4, nslot), dim3(256), 0, 0, w.d, w.rb, es, N, K, ACT_DK, ACT_Q, ACT_BS, xs, ids, out); else   // session 100
        if (ty == 14 && (G_MVF & 1) && K == 2048) hipLaunchKernelGGL(k_mv_q6kf, dim3((N + 3) / 4, nslot), dim3(256), 0, 0, w.d, w.rb, es, N, K, ACT_DK, ACT_Q, xs, ids, out); else
        if (ty == 14) hipLaunchKernelGGL(k_mv_q6k, dim3(N, nslot), dim3(64), 0, 0, w.d, w.rb, es, N, K, ACT_DK, ACT_Q, xs, ids, out);
        else hipLaunchKernelGGL(k_mv_q45k, dim3(N, nslot), dim3(64), 0, 0, ty == 13 ? 1 : 0, w.d, w.rb, es, N, K, ACT_DK, ACT_Q, ACT_BS, xs, ids, out, 0); }
    else if (ty == 0 && G_SGF == 1 && G_CUR_N == 1 && nslot == 1 && N == 1 && K == 2048 && !(((uintptr_t)w.d | (uintptr_t)x) & 15)) hipLaunchKernelGGL(k_mv_f1_l, dim3(1), dim3(256), 0, 0, (const float *)w.d, K, x, out);   // session 66
    else if (ty == 0 && G_RTF1 == 1 && G_CUR_N == 1 && nslot == 1 && N > 1 && K == 2048 && !(((uintptr_t)w.d | (uintptr_t)x) & 15)) hipLaunchKernelGGL(k_mv_f_l, dim3((N + 3) / 4), dim3(256), 0, 0, (const float *)w.d, N, K, x, out);   // session 34
    else if (ty == 30 && G_APREPF1 == 1 && G_CUR_N == 1 && nslot == 1 && N > 1 && K == 2048 && !(((uintptr_t)w.d | (uintptr_t)x) & 15)) hipLaunchKernelGGL(k_mv_bf16_l, dim3((N + 3) / 4), dim3(256), 0, 0, (const uint16_t *)w.d, N, K, x, out);   // session 35
    else if (ty == 0 || ty == 30) { if (nslot != 1) { fprintf(stderr, "glin: F32/BF16 with slots\n"); exit(5); } hipLaunchKernelGGL(k_mv_f, dim3(N), dim3(64), 0, 0, ty == 30 ? 1 : 0, w.d, N, K, x, out); }
    else { fprintf(stderr, "glin: type %d\n", ty); exit(5); }
    CK(hipGetLastError());
}
// ------------------------------------------------------------------ device buffers
static size_t S_BYTES = 0;
template <class T> static T *dal(size_t n) { void *p; size_t b = n * sizeof(T) + 16; CK(hipMalloc(&p, b)); CK(hipMemset(p, 0, b)); S_BYTES += b; return (T *)p; }
struct LState { float *conv = nullptr, *ssm = nullptr; uint16_t *kc = nullptr, *vc = nullptr, *ikr = nullptr, *ipk = nullptr; };
static int G_MTP = 0;
static LState ST[41]; static float *PLE_HIST;
static bool is_recr(int il) { return il < 40 && (il + 1) % 4 != 0; }
static size_t state_bytes(int nctx) { size_t b = 9 * 8192 * 4; const int nl = G_MTP ? 41 : 40; for (int il = 0; il < nl; il++) b += is_recr(il) ? (3 * 8192 + 32 * 16384) * 4 : ((size_t)nctx * (512 + 512 + 128) + (size_t)(nctx / 4 + 1) * 128) * 2; return b; }
static void alloc_state() {
    const int nl = G_MTP ? 41 : 40;
    for (int il = 0; il < nl; il++) { LState &s = ST[il];
        if (is_recr(il)) { s.conv = dal<float>(3 * 8192); s.ssm = dal<float>(32 * 16384); }
        else { s.kc = dal<uint16_t>((size_t)NCTX * 512); s.vc = dal<uint16_t>((size_t)NCTX * 512); s.ikr = dal<uint16_t>((size_t)NCTX * 128); s.ipk = dal<uint16_t>((size_t)(NCTX / 4 + 1) * 128); } }
    PLE_HIST = dal<float>(9 * 8192);
}
static void reset_layer(int il) { LState &s = ST[il];
    if (is_recr(il)) { CK(hipMemset(s.conv, 0, 3 * 8192 * 4)); CK(hipMemset(s.ssm, 0, 32 * 16384 * 4)); }
    else { CK(hipMemset(s.kc, 0, (size_t)NCTX * 1024)); CK(hipMemset(s.vc, 0, (size_t)NCTX * 1024)); CK(hipMemset(s.ikr, 0, (size_t)NCTX * 256)); CK(hipMemset(s.ipk, 0, (size_t)(NCTX / 4 + 1) * 256)); }
    if (il == 1) CK(hipMemset(PLE_HIST, 0, 9 * 8192 * 4)); }
static void reset_all() { const int nl = G_MTP ? 41 : 40; for (int il = 0; il < nl; il++) reset_layer(il); }
// scratch
static float *xn_, *li_, *lo_, *hg_, *mixed1, *inj1, *ao, *mixed2, *inj2;
static float *qkvz, *csil, *gqn, *gkn, *gvv, *gba, *gbeta, *ggate, *gattn, *gfo;
static float *qfull, *kproj, *vproj, *aqn, *akn, *agate, *kraw, *pnew, *iq, *score, *sv, *Mo, *So, *Acc, *actx, *agated; static int *aidx, *atopk; static uint8_t *akeep;
static float *flg, *fprobs, *fwn, *fg, *fu, *fsw, *fdn, *fmoe, *fsg, *fsu, *fssw, *fsh, *fsgl, *ffo; static int *ftk;
static uint8_t *P_RAW; static float *P_emb, *P_key, *P_val, *P_kn, *P_qn, *P_gate, *P_gated, *P_normd, *P_co;
static float *O_mixed, *O_logits; static uint8_t *D_TE; static float *D_CS, *D_SN;
static size_t scratch_bytes(int nctx) { int npp = std::max(64, ((nctx / 4 + 1 + 63) / 64) * 64); return (size_t)(8192 * 2 + 260 + 256 + 2048 * 3 + 8 + 12288 + 8192 + 2048 * 2 + 4096 * 3 + 128 + 8192 + 512 * 2 + 4096 * 4 + 256 + 512 + 16 * 6 * 258 + 16 * (size_t)nctx + npp * 2 + 512 + 256 * 2 + 8 + 4096 * 3 + 16384 + 2048 * 3 + 512 * 3 + 8 + 2048 * 2 + 8192 * 6 + 248320) * 4 + nctx + 16 * 72 + 2048 + 64 * (size_t)nctx + 200 * 16; }
static void alloc_scratch() {
    NPPMAX = std::max(64, ((NCTX / 4 + 1 + 63) / 64) * 64);
    xn_ = dal<float>(8192); li_ = dal<float>(260); lo_ = dal<float>(256); hg_ = dal<float>(8192); mixed1 = dal<float>(2048); inj1 = dal<float>(4); ao = dal<float>(2048); mixed2 = dal<float>(2048); inj2 = dal<float>(4);
    qkvz = dal<float>(12288); csil = dal<float>(8192); gqn = dal<float>(2048); gkn = dal<float>(2048); gvv = dal<float>(4096); gba = dal<float>(64); gbeta = dal<float>(32); ggate = dal<float>(32); gattn = dal<float>(4096); gfo = dal<float>(4096);
    qfull = dal<float>(8192); kproj = dal<float>(512); vproj = dal<float>(512); aqn = dal<float>(4096); akn = dal<float>(512); agate = dal<float>(4096); kraw = dal<float>(128); pnew = dal<float>(128); iq = dal<float>(512);
    score = dal<float>(NPPMAX); sv = dal<float>((size_t)16 * NCTX); Mo = dal<float>(16 * 6); So = dal<float>(16 * 6); Acc = dal<float>((size_t)16 * 6 * 256); actx = dal<float>(4096); agated = dal<float>(4096);
    aidx = dal<int>(NPPMAX); atopk = dal<int>(512); akeep = dal<uint8_t>(NCTX);
    flg = dal<float>(256); fprobs = dal<float>(256); fwn = dal<float>(8); fg = dal<float>(4096); fu = dal<float>(4096); fsw = dal<float>(4096); fdn = dal<float>(16384); fmoe = dal<float>(2048);
    fsg = dal<float>(512); fsu = dal<float>(512); fssw = dal<float>(512); fsh = dal<float>(2048); fsgl = dal<float>(1); ffo = dal<float>(2048); ftk = dal<int>(8);
    P_RAW = dal<uint8_t>(16 * 72); P_emb = dal<float>(2048); P_key = dal<float>(8192); P_val = dal<float>(2048); P_kn = dal<float>(8192); P_qn = dal<float>(8192); P_gate = dal<float>(4); P_gated = dal<float>(8192); P_normd = dal<float>(8192); P_co = dal<float>(8192);
    O_mixed = dal<float>(2048); O_logits = dal<float>(248320); D_TE = dal<uint8_t>(2048);
    D_CS = dal<float>((size_t)32 * NCTX); D_SN = dal<float>((size_t)32 * NCTX);
    CK(hipMalloc(&ACT_X, 8192 * 4)); CK(hipMalloc(&ACT_D0, 8192 / 32 * 2)); CK(hipMalloc(&ACT_Q, 8192)); CK(hipMalloc(&ACT_DK, 8192 / 256 * 4)); CK(hipMalloc(&ACT_BS, 8192 / 16 * 2));
}
// RoPE cos/sin, same code as the reference's rope_vec (n_dims 64, base 1e7; the same table serves head size 256 and the 128-wide indexer)
static void rope_host(int pos, float *cs, float *sn) { volatile float fb = 1e7f; float theta_scale = powf(fb, -2.0f / 64); float theta = (float)pos;
    for (int j = 0; j < 32; j++) { cs[j] = cosf(theta) * 1.0f; sn[j] = sinf(theta) * 1.0f; theta *= theta_scale; } }
static void rope_table() { std::vector<float> c((size_t)32 * NCTX), s((size_t)32 * NCTX); for (int p = 0; p < NCTX; p++) rope_host(p, &c[(size_t)p * 32], &s[(size_t)p * 32]);
    CK(hipMemcpy(D_CS, c.data(), c.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(D_SN, s.data(), s.size() * 4, hipMemcpyHostToDevice)); }
// ------------------------------------------------------------------ token embedding (table stays in the file; one row read per token)
static const GTensor *TE_T; static size_t TE_RB;
static void embed(int tok, float *res) {
    uint8_t buf[2048]; const GFile &gf = MD.f[TE_T->shard - 1];
    if (pread(gf.fd, buf, TE_RB, TE_T->abs_off + (size_t)tok * TE_RB) != (ssize_t)TE_RB) { perror("pread token_embd"); exit(5); }
    CK(hipMemcpy(D_TE, buf, TE_RB, hipMemcpyHostToDevice)); hipLaunchKernelGGL(k_embed, dim3(1), dim3(256), 0, 0, D_TE, TE_RB, 0, res);
}
// ------------------------------------------------------------------ PLE row ids (integer hashing, copied from the reference's ple_embd)
static const uint64_t PMULT[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
static const uint64_t POFF[16] = {0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747};
static const uint64_t PVOC[16] = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
static void ple_rows(const int *toks, int gi, uint64_t rows[16]) {
    int64_t ctx[3]; ctx[0] = toks[gi]; bool cut = false;
    for (int s = 1; s < 3; s++) { int64_t t = cut ? -1 : (gi - s >= 0 ? toks[gi - s] : -1); cut = cut || t < 0 || t == 248044; ctx[s] = cut ? 248044 : t; }
    for (int n = 2; n <= 3; n++) { uint64_t mixed = (uint64_t)ctx[0] * PMULT[0]; for (int j = 1; j < n; j++) mixed ^= (uint64_t)ctx[j] * PMULT[j];
        for (int g = 0; g < 8; g++) { int h = (n - 2) * 8 + g; rows[h] = mixed % PVOC[h] + POFF[h]; } }
}
// ------------------------------------------------------------------ hyper-connection mix
static void hc_mix(const float *res, const std::string &norm, const std::string &down, const std::string &upn, bool has_inj, float *mixed, float *inj) {
    hipLaunchKernelGGL(k_rms2, dim3(4), dim3(256), 0, 0, res, 2048, FW(norm), 2048, xn_, 2048, 2048, 1e-6f, 1.0f, 0);
    int nd = getW(down).N, nlo = has_inj ? nd - 4 : nd;
    glin(down, xn_, li_); hipLaunchKernelGGL(k_hc_post, dim3(1), dim3(256), 0, 0, li_, nd, nlo, has_inj ? 1 : 0, lo_, inj, G_MUT);
    glin(upn, lo_, hg_); hipLaunchKernelGGL(k_hc_mix, dim3(8), dim3(256), 0, 0, xn_, hg_, mixed);
}
// ------------------------------------------------------------------ one token through layer il (res = this token's 4 x 2048 residual, updated in place)
// toks[0..pos] = every token of the sequence so far (PLE n-gram context); state ST[il] holds positions 0..pos-1

// prof.inc - lightweight timing breakdown (speed phase, 2026-12-16): env PROF=1 records hipEvents between parts of each layer and sums GPU
// time per part (one hipEventSynchronize per layer call; no rocprof, no trace files). PROF unset = no events recorded, no change.
static int G_PROF = 0;
enum { PP_PLE, PP_HC1, PP_MIXIN, PP_REC, PP_APREP, PP_ATTN, PP_MIXOUT, PP_HC2, PP_ROUTE, PP_EXP, PP_SHEXP, PP_ROUTEG, PP_AIDX, PP_ATOPK, PP_ASC, PP_HCRMS, PP_HCDOWN, PP_HCPOST, PP_HCUP, PP_EXHOST, PP_EXGU, PP_EXSW, PP_EXDN, PP_SHMM, PP_SHGI, PP_AV, PP_PLEHOST, PP_PLEPROJ, PP_PLENORM, PP_PLECONV, PP_APQKV, PP_APIK, PP_MOPROJ, PP_MOCOMB, PP_EXDN6, PP_E1Q, PP_E1GU, PP_E1SQ, PP_E1DN, PP_PREGL, PP_Q8Q, PP_Q8MV, PP_MV_QKV, PP_MV_BA, PP_MV_AQ, PP_MV_AK, PP_MV_AV, PP_MV_GOUT, PP_MV_AO, PP_MV_SG, PP_MV_SU, PP_MV_SD, PP_G_CONV, PP_G_QKN, PP_G_BG, PP_G_DELTA, PP_P_EMB, PP_P_KEY, PP_P_VAL, PP_P_KQG, PP_P_RC, PP_N };   // PP_ROUTEG = router logits GEMV (span path only)
static const char *PP_NAMES[PP_N] = { "ple", "hc_attn_mix", "mixer_in_proj", "gdn_recurrence", "attn_prep(norm/rope/cache/idx)", "attn_qsa+attention", "mixer_out_proj+combine", "hc_ffn_mix", "router", "routed_experts", "shared_expert+combine", "router_logits_gemv", "attn_qsa_index_scores(1tok)", "attn_qsa_topk(1tok)", "attn_kq_scores(1tok)", "hc_rms(+quant)(1tok)", "hc_down_mv(1tok)", "hc_post(+quant)(1tok)", "hc_up_mv(1tok)", "exp_host_prep+copies", "exp_gate_up_mm", "exp_swiglu+quant+copy", "exp_down_mm", "shexp_gate_up_swiglu_down", "shexp_gate_inp(F32 N=1)", "attn_weighted_v(chunk+reduce+gate)", "ple_host_gather+upload", "ple_dequant+key/value_proj", "ple_norms+gate+gated", "ple_conv", "aprep_qkv(norms/rope/cache)", "aprep_indexer_k(proj/pool)", "mixer_out_proj", "mixer_out_combine", "exp_down_mm(q6k)", "dec_exp_quant_in", "dec_exp_gate_up", "dec_exp_swiglu_quant", "dec_exp_down", "pre_glin_other(1tok,PROFQ)", "q8_0_quant(1tok,PROFQ)", "q8_0_matvec(1tok,PROFQ)", "mv_qkv_gate", "mv_beta_alpha", "mv_attn_q", "mv_attn_k", "mv_attn_v", "mv_gdn_out", "mv_attn_o", "mv_shared_gate", "mv_shared_up", "mv_shared_down", "gdn_conv(1tok)", "gdn_qknorm(1tok)", "gdn_beta_gate(1tok)", "gdn_delta(1tok)", "ple_iq4nl_rows(1tok)", "ple_key_mv(1tok)", "ple_value_mv(1tok)", "ple_rms_k_q+gate(1tok)", "ple_gated+rms_conv(1tok)"};
static double PP_T[4][PP_N]; static long PP_NTOK[4], PP_CALLS[4]; static double PPD_LAYERS, PPD_HEAD, PPD_HOST; static long PPD_STEPS;   // kinds 2/3 = one-token path (layer_tok, decode)
static hipEvent_t PP_EV[512]; static int PP_NE, PP_KIND, PP_ID[512]; static int PP_MAXNE = 0; static long PP_CLIPPED = 0;   // session 142: 128 -> 512 (PROF only), max/clipped counters (PROF only)
static long ATPF_CALLS = 0; static int *ATF_FB = nullptr; static long ATF_CALLS = 0;
#include "prof2.inc"   // session 65
static void pp_begin(int kind) { if (G_PROF == 2) { PP_KIND = kind; return; } if (!G_PROF) return; if (!PP_EV[0]) for (int i = 0; i < 512; i++) CK(hipEventCreate(&PP_EV[i])); PP_KIND = kind; PP_NE = 0; CK(hipEventRecord(PP_EV[PP_NE++], 0)); }
static void pp_lap(int part) { if (G_PROF == 2) { p2_lap(part); return; } if (!G_PROF) return; if (PP_NE >= 511) { PP_CLIPPED++; return; } PP_ID[PP_NE] = part; CK(hipEventRecord(PP_EV[PP_NE++], 0)); }
static void pp_q8lap(int w) { pp_lap(w == 2 ? PP_Q8MV : w ? PP_Q8Q : PP_PREGL); }
static bool ends_(const std::string &s, const char *e) { const size_t k = strlen(e); return s.size() >= k && s.compare(s.size() - k, k, e) == 0; }
static void pp_q8mv(const std::string &nm) {   // session 42: per-name decode Q8_0 matvec laps (PROF + PROFQ only)
    int id = PP_Q8MV; if (nm.compare(0, 4, "blk.") == 0) {
        if (ends_(nm, ".attn_qkv_gate.weight")) id = PP_MV_QKV; else if (ends_(nm, ".ssm_beta_alpha.weight")) id = PP_MV_BA;
        else if (ends_(nm, ".attn_q.weight")) id = PP_MV_AQ; else if (ends_(nm, ".attn_k.weight")) id = PP_MV_AK; else if (ends_(nm, ".attn_v.weight")) id = PP_MV_AV;
        else if (ends_(nm, ".ssm_out.weight")) id = PP_MV_GOUT; else if (ends_(nm, ".attn_output.weight")) id = PP_MV_AO;
        else if (ends_(nm, ".ffn_gate_shexp.weight")) id = PP_MV_SG; else if (ends_(nm, ".ffn_up_shexp.weight")) id = PP_MV_SU; else if (ends_(nm, ".ffn_down_shexp.weight")) id = PP_MV_SD; }
    pp_lap(id); }   // session 38
static void pp_end(int ntok) { if (G_PROF == 2) { if (P2_ON) { PP_NTOK[PP_KIND] += ntok; PP_CALLS[PP_KIND]++; } return; } if (!G_PROF) return; CK(hipEventSynchronize(PP_EV[PP_NE - 1]));
    for (int i = 1; i < PP_NE; i++) { float ms = 0; CK(hipEventElapsedTime(&ms, PP_EV[i - 1], PP_EV[i])); PP_T[PP_KIND][PP_ID[i]] += ms / 1e3; }
    PP_NTOK[PP_KIND] += ntok; PP_CALLS[PP_KIND]++; if (PP_NE > PP_MAXNE) PP_MAXNE = PP_NE; }
static void pp_print() { if (G_PROF == 2) { p2_print(); return; } if (!G_PROF) return;
    printf("PROF PP_EV laps: max events per layer call %d of 512, clipped laps %ld\n", PP_MAXNE, PP_CLIPPED);   // session 142
    if (ATF_FB) { int fb = 0; CK(hipMemcpy(&fb, ATF_FB, 4, hipMemcpyDeviceToHost)); printf("PROF ATTxF top-k: %ld one-token calls + %ld prefill token-selections, %d used the serial fallback (finite tie at the cut)\n", ATF_CALLS, ATPF_CALLS, fb); }
    for (int k = 0; k < 4; k++) { if (!PP_NTOK[k]) continue; double sum = 0; for (int p = 0; p < PP_N; p++) sum += PP_T[k][p];
        printf("PROF %s%s layers: %ld layer-tokens, %ld layer calls, total %.3f s\n", k >= 2 ? "one-token " : "", (k & 1) ? "attention" : "GDN", PP_NTOK[k], PP_CALLS[k], sum);
        for (int p = 0; p < PP_N; p++) if (PP_T[k][p] > 0) printf("PROF   %-32s %9.3f s  %5.1f%%  %.3f ms per layer-token\n", PP_NAMES[p], PP_T[k][p], 100 * PP_T[k][p] / sum, 1e3 * PP_T[k][p] / PP_NTOK[k]); } }
static void layer_tok(int il, float *res, int pos, const int *toks) {
    std::string p = LP(il);
    pp_begin(is_recr(il) ? 2 : 3);
    if (il == 1) {   // PLE: 16 table rows read from shard 2 in system RAM / page cache, then on the card
        uint64_t rows[16]; ple_rows(toks, pos, rows); const GTensor &tt = MD.T("per_layer_token_embd.weight"); const GFile &gf = MD.f[tt.shard - 1]; const size_t rb = 72;
        uint8_t raw[16 * 72]; for (int h = 0; h < 16; h++) if (pread(gf.fd, raw + h * rb, rb, tt.abs_off + rows[h] * rb) != (ssize_t)rb) { perror("pread ple"); exit(5); }
        CK(hipMemcpy(P_RAW, raw, sizeof raw, hipMemcpyHostToDevice));
        hipLaunchKernelGGL(k_iq4nl_rows, dim3(16), dim3(128), 0, 0, P_RAW, rb, 128, 16, P_emb);
        glin(p + "ple_key.weight", P_emb, P_key); glin(p + "ple_value.weight", P_emb, P_val);
        hipLaunchKernelGGL(k_rms2, dim3(4), dim3(256), 0, 0, P_key, 2048, FW(p + "ple_norm_key.weight"), 2048, P_kn, 2048, 2048, 1e-6f, 1.0f, 0);
        hipLaunchKernelGGL(k_rms2, dim3(4), dim3(256), 0, 0, res, 2048, FW(p + "ple_norm_query.weight"), 2048, P_qn, 2048, 2048, 1e-6f, 1.0f, 0);
        hipLaunchKernelGGL(k_ple_gate, dim3(1), dim3(64), 0, 0, P_kn, P_qn, P_gate, 1.0f / sqrtf(2048.0f));
        hipLaunchKernelGGL(k_ple_gated, dim3(32), dim3(256), 0, 0, P_val, P_gate, P_gated);
        hipLaunchKernelGGL(k_rms2, dim3(4), dim3(256), 0, 0, P_gated, 2048, FW(p + "ple_norm_conv.weight"), 2048, P_normd, 2048, 2048, 1e-6f, 1.0f, 0);
        hipLaunchKernelGGL(k_ple_conv, dim3(32), dim3(256), 0, 0, P_normd, PLE_HIST, (const uint16_t *)getW(p + "ple_conv1d.weight").d, P_co, G_MUT);
        hipLaunchKernelGGL(k_ple_add, dim3(32), dim3(256), 0, 0, res, P_gated, P_co);
    }
    pp_lap(PP_PLE);
    hc_mix(res, p + "hc_attn_norm.weight", p + "hc_attn_down_inject.weight", p + "hc_attn_up.weight", true, mixed1, inj1);
    pp_lap(PP_HC1);
    LState &s = ST[il];
    if (is_recr(il)) {
        pp_lap(PP_MIXIN);
        glin(p + "attn_qkv_gate.weight", mixed1, qkvz);
        hipLaunchKernelGGL(k_gdn_conv, dim3(32), dim3(256), 0, 0, qkvz, s.conv, FW(p + "ssm_conv1d.weight"), csil, G_MUT);
        hipLaunchKernelGGL(k_rms2, dim3(16), dim3(64), 0, 0, csil, 128, (const float *)nullptr, 0, gqn, 128, 128, 1e-6f / 128.0f, 1.0f / sqrtf(128.0f), 1);
        hipLaunchKernelGGL(k_rms2, dim3(16), dim3(64), 0, 0, csil + 2048, 128, (const float *)nullptr, 0, gkn, 128, 128, 1e-6f / 128.0f, 1.0f / sqrtf(128.0f), 1);
        hipLaunchKernelGGL(k_copy2d, dim3(1), dim3(256), 0, 0, csil + 4096, 4096, gvv, 4096, 4096);
        glin(p + "ssm_beta_alpha.weight", mixed1, gba);
        hipLaunchKernelGGL(k_gdn_bg, dim3(1), dim3(32), 0, 0, gba, FW(p + "ssm_dt.bias"), FW(p + "ssm_a"), gbeta, ggate);
        hipLaunchKernelGGL(k_gdn_delta, dim3(32), dim3(128), 0, 0, gqn, gkn, gvv, gbeta, ggate, s.ssm, gattn, 1.0f / sqrtf(128.0f), G_MUT);
        hipLaunchKernelGGL(k_gdn_gnorm, dim3(32), dim3(128), 0, 0, gattn, FW(p + "ssm_norm.weight"), qkvz, gfo, 1e-6f, G_MUT);
        pp_lap(PP_REC);
        glin(p + "ssm_out.weight", gfo, ao);
    } else {
        if (pos >= NCTX) { fprintf(stderr, "position %d over context %d\n", pos, NCTX); exit(7); }
        const int N = pos + 1, n_kv = ((N + 255) / 256) * 256, n_pool = N / 4, old_pool = pos / 4;
        const int npp = std::max(64, ((n_pool + 1 + 63) / 64) * 64); int n_top = std::min(npp, 512); if (G_MUT == 6) n_top -= 1;
        const float *cs = D_CS + (size_t)pos * 32, *sn = D_SN + (size_t)pos * 32;
        glin(p + "attn_q.weight", mixed1, qfull); glin(p + "attn_k.weight", mixed1, kproj); glin(p + "attn_v.weight", mixed1, vproj);
        pp_lap(PP_MIXIN);
        hipLaunchKernelGGL(k_rms2, dim3(16), dim3(64), 0, 0, qfull, 512, FW(p + "attn_q_norm.weight"), 0, aqn, 256, 256, 1e-6f, 1.0f, 0);
        hipLaunchKernelGGL(k_copy2d, dim3(16), dim3(256), 0, 0, qfull + 256, 512, agate, 256, 256);
        hipLaunchKernelGGL(k_rms2, dim3(2), dim3(64), 0, 0, kproj, 256, FW(p + "attn_k_norm.weight"), 0, akn, 256, 256, 1e-6f, 1.0f, 0);
        const int qpos = G_MUT == 4 ? pos + 1 : pos;
        hipLaunchKernelGGL(k_rope, dim3(16), dim3(32), 0, 0, aqn, 256, D_CS + (size_t)qpos * 32, D_SN + (size_t)qpos * 32); hipLaunchKernelGGL(k_rope, dim3(2), dim3(32), 0, 0, akn, 256, cs, sn);
        hipLaunchKernelGGL(k_f2h, dim3(2), dim3(256), 0, 0, akn, s.kc + (size_t)pos * 512, 512); hipLaunchKernelGGL(k_f2h, dim3(2), dim3(256), 0, 0, vproj, s.vc + (size_t)pos * 512, 512);
        glin(p + "indexer.k_proj.weight", mixed1, kraw);
        hipLaunchKernelGGL(k_f2h, dim3(1), dim3(128), 0, 0, kraw, s.ikr + (size_t)pos * 128, 128);
        if (n_pool > old_pool) hipLaunchKernelGGL(k_pool, dim3(1), dim3(128), 0, 0, s.ikr, old_pool, FW(p + "indexer.k_norm.weight"), 1e-6f, D_CS + (size_t)(4 * old_pool) * 32, D_SN + (size_t)(4 * old_pool) * 32, s.ipk, pnew);
        glin(p + "indexer.q_proj.weight", mixed1, iq);
        hipLaunchKernelGGL(k_rms2, dim3(4), dim3(64), 0, 0, iq, 128, FW(p + "indexer.q_norm.weight"), 0, iq, 128, 128, 1e-6f, 1.0f, 0);
        hipLaunchKernelGGL(k_rope, dim3(4), dim3(32), 0, 0, iq, 128, cs, sn);
        pp_lap(PP_APREP);
        hipLaunchKernelGGL(k_idx_score, dim3((npp + 63) / 64), dim3(64), 0, 0, iq, s.ipk, n_pool, npp, 1.0f / sqrtf(128.0f), score, G_MUT);
        hipLaunchKernelGGL(k_topk, dim3(1), dim3(1), 0, 0, score, npp, n_top, N, N - 1, aidx, atopk, akeep);
        const bool split = n_kv >= 512; const int nch = split ? 6 : 1, csz = split ? (n_kv + 5) / 6 : n_kv;
        hipLaunchKernelGGL(k_att_scores, dim3((16 * N + 63) / 64), dim3(64), 0, 0, aqn, s.kc, N, 1.0f / sqrtf(256.0f), sv);
        hipLaunchKernelGGL(k_att_chunk, dim3(16, nch), dim3(256), 0, 0, sv, s.vc, akeep, N, n_kv, N - 1, csz, nch, Mo, So, Acc, G_MUT);
        hipLaunchKernelGGL(k_att_reduce, dim3(16), dim3(256), 0, 0, Mo, So, Acc, nch, split ? 1 : 0, actx);
        hipLaunchKernelGGL(k_gate_mul, dim3(16), dim3(256), 0, 0, actx, agate, agated, 4096);
        pp_lap(PP_ATTN);
        glin(p + "attn_output.weight", agated, ao);
    }
    hipLaunchKernelGGL(k_hc_combine, dim3(32), dim3(256), 0, 0, res, ao, inj1, G_MUT);
    pp_lap(PP_MIXOUT);
    hc_mix(res, p + "hc_ffn_norm.weight", p + "hc_ffn_down_inject.weight", p + "hc_ffn_up.weight", true, mixed2, inj2);
    pp_lap(PP_HC2);
    glin(p + "ffn_gate_inp.weight", mixed2, flg);
    hipLaunchKernelGGL(k_route, dim3(1), dim3(1), 0, 0, flg, fprobs, ftk, fwn, G_MUT);
    pp_lap(PP_ROUTE);
    glin(p + "ffn_gate_exps.weight", mixed2, fg, 8, 0, ftk); glin(p + "ffn_up_exps.weight", mixed2, fu, 8, 0, ftk);
    hipLaunchKernelGGL(k_swiglu, dim3(16), dim3(256), 0, 0, fg, fu, fsw, 4096, G_MUT);
    glin(p + "ffn_down_exps.weight", fsw, fdn, 8, 512, ftk);
    hipLaunchKernelGGL(k_moe_sum, dim3(8), dim3(256), 0, 0, fdn, fwn, fmoe);
    pp_lap(PP_EXP);
    glin(p + "ffn_gate_shexp.weight", mixed2, fsg); glin(p + "ffn_up_shexp.weight", mixed2, fsu);
    hipLaunchKernelGGL(k_swiglu, dim3(2), dim3(256), 0, 0, fsg, fsu, fssw, 512, G_MUT == 9 ? 0 : G_MUT);
    glin(p + "ffn_down_shexp.weight", fssw, fsh); glin(p + "ffn_gate_inp_shexp.weight", mixed2, fsgl);
    hipLaunchKernelGGL(k_ffn_out, dim3(8), dim3(256), 0, 0, fmoe, fsh, fsgl, ffo, G_MUT);
    hipLaunchKernelGGL(k_hc_combine, dim3(32), dim3(256), 0, 0, res, ffo, inj2, G_MUT == 12 ? 0 : G_MUT);
    pp_lap(PP_SHEXP); pp_end(1);
}
static int G_MTP_VSNAP; static float *mtp_snap_conv(int, int); static float *mtp_snap_ssm(int, int); static float *mtp_snap_ple(int);
#include "span.inc"
static void head(const float *res, float *logits) {   // output hyper-connection mix + output norm-free lm head (as the reference's forward())
    hc_mix(res, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", false, O_mixed, nullptr);
    glin("output.weight", O_mixed, logits);
}
// ------------------------------------------------------------------ driver: tokens [p0,p1) through all 40 layers, layer-major
static double T_LAYER[40]; static long N_LAYER_TOK[40]; static bool P2_STEP = false;   // session 65
static int G_NOLSYNC = 0;   // session 44
static bool layer_sync_needed() { return !(G_NOLSYNC == 1 && RESIDENT && (G_PROF == 0 || G_PROF == 2)); }   // session 65: PROF=2 = no per-layer syncs
static std::string DUMP_DIR;
static void write_file(const std::string &path, const void *p, size_t n, bool append) { FILE *f = fopen(path.c_str(), append ? "ab" : "wb"); if (!f || fwrite(p, 1, n, f) != n) { perror(path.c_str()); exit(2); } fclose(f); }
static void run_span(const std::vector<int> &toks, int p0, int p1, float *R); // fwd
#include "mtp.inc"
static void run_span(const std::vector<int> &toks, int p0, int p1, float *R) {
    const int n = p1 - p0;
    for (int t = 0; t < n; t++) embed(toks[p0 + t], R + (size_t)t * 8192);
    if (G_PLEH == 1 && n == 1 && BATCH > 1) ple_prefetch(p0, toks.data());   // session 62
    if (n == 1 && P2_STEP) p2_begin_step();   // session 65 (PROF=2): event right after embed
    for (int il = 0; il < 40; il++) {
        if (!RESIDENT) load_prefix(LP(il));
        if (layer_sync_needed()) CK(hipDeviceSynchronize()); double t0 = now_s();   // session 44
        if (BATCH > 1) { for (int c = 0; c < n; c += BATCH) layer_span(il, R + (size_t)c * 8192, p0 + c, std::min(BATCH, n - c), toks.data()); }
        else for (int t = 0; t < n; t++) layer_tok(il, R + (size_t)t * 8192, p0 + t, toks.data());
        if (layer_sync_needed()) CK(hipDeviceSynchronize()); T_LAYER[il] += now_s() - t0;   // session 44: with NOLSYNC the post-layer sync is skipped only for resident weights; !RESIDENT keeps it (free_prefix) N_LAYER_TOK[il] += n;
        if (!DUMP_DIR.empty()) { std::vector<float> h((size_t)n * 8192); CK(hipMemcpy(h.data(), R, h.size() * 4, hipMemcpyDeviceToHost)); char b[64]; snprintf(b, sizeof b, "/q_l%02d.bin", il); write_file(DUMP_DIR + b, h.data(), h.size() * 4, p0 > 0); }
        if (!RESIDENT) free_prefix(LP(il));
    }
}
static void print_timing(const char *what) {
    double tg = 0, ta = 0; long ng = 0, na = 0; for (int il = 0; il < 40; il++) if (N_LAYER_TOK[il]) { if (is_recr(il)) { tg += T_LAYER[il]; ng += N_LAYER_TOK[il]; } else { ta += T_LAYER[il]; na += N_LAYER_TOK[il]; } }
    printf("TIMING %s: GDN layers %.3f ms per layer-token (%ld), attention layers %.3f ms per layer-token (%ld), weight upload %.1f s for %.2f GiB (%.2f GiB/s), card weights peak %.2f GiB\n",
           what, ng ? 1e3 * tg / ng : 0, ng, na ? 1e3 * ta / na : 0, na, T_LOAD, W_MOVED / 1073741824.0, T_LOAD > 0 ? W_MOVED / 1073741824.0 / T_LOAD : 0, W_PEAK / 1073741824.0);
}
// ------------------------------------------------------------------ files
static std::vector<float> rd_f32(const std::string &p) { FILE *h = fopen(p.c_str(), "rb"); if (!h) { perror(p.c_str()); exit(2); }
    fseek(h, 0, SEEK_END); long n = ftell(h); fseek(h, 0, SEEK_SET); std::vector<float> v(n / 4); if (fread(v.data(), 1, n, h) != (size_t)n) exit(2); fclose(h); return v; }
static std::vector<int> read_tokens(const std::string &path, const char *prefix) {   // whole file (no line-length limit); prefix line if given and present
    FILE *f = fopen(path.c_str(), "rb"); if (!f) { perror(path.c_str()); exit(2); } std::string s; char b[65536]; size_t k; while ((k = fread(b, 1, sizeof b, f)) > 0) s.append(b, k); fclose(f);
    size_t st = 0, en = s.size(); if (prefix) { size_t q = s.find(std::string(prefix) + " "); if (q != std::string::npos) { st = q + strlen(prefix); en = s.find('\n', st); if (en == std::string::npos) en = s.size(); } }
    std::vector<int> v; const char *p = s.c_str() + st, *e = s.c_str() + en; while (p < e) { char *q; long x = strtol(p, &q, 10); if (q == p) { p++; continue; } v.push_back((int)x); p = q; } return v; }
static std::string find_dump(const std::string &dir, const std::string &key) {   // file named <index>_<key>.bin
    DIR *d = opendir(dir.c_str()); if (!d) { perror(dir.c_str()); exit(2); } std::string want = "_" + key + ".bin", hit; struct dirent *e;
    while ((e = readdir(d))) { std::string n = e->d_name; if (n.size() > want.size() && n.compare(n.size() - want.size(), want.size(), want) == 0) hit = dir + "/" + n; } closedir(d); return hit; }
// ------------------------------------------------------------------ comparisons (rule: per token, scaled max <= 1e-4 and relative RMS <= 1e-4)
struct Cmp { double ws = 0, wr = 0; int wt = -1, over = 0, rows = 0; size_t exact = 0, n = 0; };
static Cmp cmp_rows(const float *g, const float *c, int T, int W) { Cmp r; r.rows = T;
    for (int t = 0; t < T; t++) { double mx = 0, mr = 0, se = 0, sr = 0; for (int i = 0; i < W; i++) { double a = g[(size_t)t * W + i], b = c[(size_t)t * W + i]; double d = fabs(a - b); if (!(d == d)) d = INFINITY; mx = std::max(mx, d); mr = std::max(mr, fabs(b)); se += d * d; sr += b * b; r.exact += a == b; r.n++; }
        double sc = mr > 0 ? mx / mr : mx, rr = sr > 0 ? sqrt(se / sr) : sqrt(se); if (sc > r.ws) { r.ws = sc; r.wt = t; } r.wr = std::max(r.wr, rr); if (!(sc <= 1e-4 && rr <= 1e-4)) r.over++; }
    return r; }
static void top5(const float *lg, int n, int *id, float *val) { for (int k = 0; k < 5; k++) { id[k] = -1; val[k] = -INFINITY; }
    for (int i = 0; i < n; i++) { float v = lg[i]; if (v > val[4] || (v == val[4] && (id[4] < 0 || i < id[4]))) { int k = 4; while (k > 0 && (v > val[k - 1] || (v == val[k - 1] && i < id[k - 1]))) { val[k] = val[k - 1]; id[k] = id[k - 1]; k--; } val[k] = v; id[k] = i; } } }
// ------------------------------------------------------------------ llama-perplexity KL code (tools/perplexity/perplexity.cpp, llama.cpp 7258196), copied
struct KLD { double sum_nll = 0, sum_nll2 = 0, sum_nll_base = 0, sum_nll_base2 = 0, sum_nll_nll_base = 0, sum_kld = 0, sum_kld2 = 0, sum_p_diff = 0, sum_p_diff2 = 0, sum_p_diff4 = 0; float max_p_diff = 0; size_t n_same_top = 0, count = 0; };
static std::pair<double, float> kl_row(int n_vocab, const float *logits, const uint16_t *base_log_prob, int tok, KLD &kld) {
    float max_logit = logits[0]; int imax = 0; for (int i = 1; i < n_vocab; ++i) if (logits[i] > max_logit) { max_logit = logits[i]; imax = i; }
    double sum_exp = 0.0; for (int i = 0; i < n_vocab; ++i) sum_exp += expf(logits[i] - max_logit);
    const float log_sum_exp = log(sum_exp); const float *d = (const float *)base_log_prob; const float scale = d[0], min_log_prob = d[1]; base_log_prob += 4;
    const float nll = max_logit + log_sum_exp - logits[tok]; kld.sum_nll += nll; kld.sum_nll2 += nll * nll;
    const float nll_base = -(scale * base_log_prob[tok] + min_log_prob); kld.sum_nll_base += nll_base; kld.sum_nll_base2 += nll_base * nll_base; kld.sum_nll_nll_base += nll * nll_base;
    max_logit += log_sum_exp; double sum = 0; int imax_base = -1; float p_log_base_max = 0;
    for (int i = 0; i < n_vocab; ++i) { const float p_log_base = scale * base_log_prob[i] + min_log_prob; if (i == 0 || p_log_base > p_log_base_max) { p_log_base_max = p_log_base; imax_base = i; }
        if (p_log_base > -16.f) { const float p_base = expf(p_log_base); sum += p_base * (p_log_base - logits[i] + max_logit); } }
    kld.sum_kld += sum; kld.sum_kld2 += sum * sum; ++kld.count; if (imax == imax_base) ++kld.n_same_top;
    const float p_base = expf(-nll_base), p = expf(-nll), p_diff = p - p_base; kld.sum_p_diff += p_diff; const double p_diff2 = p_diff * p_diff; kld.sum_p_diff2 += p_diff2; kld.sum_p_diff4 += p_diff2 * p_diff2; kld.max_p_diff = std::max(kld.max_p_diff, std::fabs(p_diff));
    return std::make_pair(sum, p_diff);
}
static std::pair<double, double> mean_unc(double sum, double sum2, size_t count) { if (count < 1) return {0., 0.}; double f = sum / count, df = sum2 / count - f * f; df = df > 0 && count > 10 ? sqrt(df / (count - 1)) : 0.; return {f, df}; }
static double covar(double a, double b, double ab, size_t c) { if (c < 10) return 0.0; double v = ab / c - (a / c) * (b / c); return v / (c - 1); }
static inline int ppl_nearest_int(float fval) { float val = fval + 12582912.f; int i; memcpy(&i, &val, sizeof(int)); return (i & 0x007fffff) - 0x00400000; }
static void ppl_encode(int n_vocab, const float *logits, uint16_t *lp) {   // = the reference's ppl_encode (perplexity.cpp's --save-all-logits encoding)
    float max_logit = logits[0], min_logit = logits[0]; for (int i = 1; i < n_vocab; ++i) { max_logit = std::max(max_logit, logits[i]); min_logit = std::min(min_logit, logits[i]); }
    min_logit = std::max(min_logit, max_logit - 16); double sum_exp = 0.0; for (int i = 0; i < n_vocab; ++i) sum_exp += expf(logits[i] - max_logit);
    const float log_sum_exp = log(sum_exp), min_log_prob = min_logit - max_logit - log_sum_exp, scale = (max_logit - min_logit) / 65535.f;
    float *d = (float *)lp; d[0] = scale; d[1] = min_log_prob; lp += 4;
    if (scale) { const float inv_scale = 1 / scale; for (int i = 0; i < n_vocab; ++i) lp[i] = logits[i] > min_logit ? ppl_nearest_int(inv_scale * (logits[i] - min_logit)) : 0; } else memset(lp, 0, n_vocab * sizeof(uint16_t));
}
// ------------------------------------------------------------------ modes
static int mode_teacher() {
    const char *td = getenv("DUMPS"), *rf = getenv("REF"), *tf = getenv("TOKENS"); if (!td || !tf) { fprintf(stderr, "teacher: need DUMPS (llama.cpp dump dir) and TOKENS; REF (CPU reference outputs dir) for the pass rule\n"); return 2; }
    std::vector<int> toks = read_tokens(tf, "TOKENS"); const int T = (int)toks.size(); std::string D = td;
    std::set<int> layers; if (getenv("LAYERS")) { std::string s = getenv("LAYERS"); size_t q = 0; while (q < s.size()) { size_t e = s.find(',', q); if (e == std::string::npos) e = s.size(); std::string a = s.substr(q, e - q); size_t m = a.find('-'); if (m != std::string::npos) { for (int i = atoi(a.c_str()); i <= atoi(a.c_str() + m + 1); i++) layers.insert(i); } else if (!a.empty()) layers.insert(atoi(a.c_str())); q = e + 1; } } else for (int i = 0; i < 40; i++) layers.insert(i);
    printf("teacher: %d tokens, layers %zu, dumps %s, ref %s, MUT=%d\n", T, layers.size(), td, rf ? rf : "(none)", G_MUT);
    float *R = dal<float>((size_t)T * 8192); int fails = 0, checked = 0;
    if (layers.count(0)) {   // token embedding vs the dump's hc_init (4 copies of the row)
        std::vector<float> hi = rd_f32(find_dump(D, "hc_init")); for (int t = 0; t < T; t++) embed(toks[t], R + (size_t)t * 8192); std::vector<float> g((size_t)T * 8192); CK(hipMemcpy(g.data(), R, g.size() * 4, hipMemcpyDeviceToHost));
        Cmp c = cmp_rows(g.data(), hi.data(), T, 8192); printf("EMBED tokens %d bit-exact %.1f%% worst scaled %.3e -> %s\n", T, 100.0 * c.exact / c.n, c.ws, c.exact == c.n ? "PASS" : "FAIL"); fails += c.exact != c.n; checked++; }
    for (int il : layers) {
        std::string inf = il == 0 ? find_dump(D, "hc_init") : find_dump(D, "l_last-" + std::to_string(il - 1)); if (inf.empty()) { fprintf(stderr, "no input dump for layer %d\n", il); return 2; }
        std::vector<float> in = rd_f32(inf); if ((int)(in.size() / 8192) != T) { fprintf(stderr, "layer %d input has %zu rows, want %d\n", il, in.size() / 8192, T); return 2; }
        CK(hipMemcpy(R, in.data(), in.size() * 4, hipMemcpyHostToDevice)); reset_layer(il);
        if (!RESIDENT) load_prefix(LP(il)); CK(hipDeviceSynchronize()); double t0 = now_s();
        if (BATCH > 1) { for (int c = 0; c < T; c += BATCH) layer_span(il, R + (size_t)c * 8192, c, std::min(BATCH, T - c), toks.data()); }
        else for (int t = 0; t < T; t++) layer_tok(il, R + (size_t)t * 8192, t, toks.data());
        CK(hipDeviceSynchronize()); double sec = now_s() - t0; T_LAYER[il] += sec; N_LAYER_TOK[il] += T; if (!RESIDENT) free_prefix(LP(il));
        std::vector<float> g((size_t)T * 8192); CK(hipMemcpy(g.data(), R, g.size() * 4, hipMemcpyDeviceToHost));
        if (!DUMP_DIR.empty()) { char b[64]; snprintf(b, sizeof b, "/t_l%02d.bin", il); write_file(DUMP_DIR + b, g.data(), g.size() * 4, false); }
        std::string verdict = "no-ref"; char rs[256] = "";
        if (rf) { char b[64]; snprintf(b, sizeof b, "/ref_l%02d.bin", il); std::vector<float> c = rd_f32(std::string(rf) + b);
            if (c.size() != g.size()) { fprintf(stderr, "ref layer %d size %zu, want %zu\n", il, c.size(), g.size()); return 2; }
            Cmp r = cmp_rows(g.data(), c.data(), T, 8192); verdict = r.over ? "FAIL" : "PASS"; fails += r.over > 0; checked++;
            snprintf(rs, sizeof rs, "vs CPU ref: worst scaled %.3e (token %d), worst relRMS %.3e, tokens over limit %d/%d, bit-exact %.1f%%", r.ws, r.wt, r.wr, r.over, T, 100.0 * r.exact / r.n); }
        std::string lf = find_dump(D, "l_last-" + std::to_string(il)); char ls[160] = "vs llama.cpp: (no dump)";
        if (!lf.empty()) { std::vector<float> l = rd_f32(lf); int lr = (int)(l.size() / 8192); Cmp r = cmp_rows(g.data() + (size_t)(T - lr) * 8192, l.data(), lr, 8192);
            snprintf(ls, sizeof ls, "vs llama.cpp (info, %d rows): worst scaled %.3e, worst relRMS %.3e", lr, r.ws, r.wr); }
        printf("LAYER %2d %-9s %s | %s | %s | %.1f ms/token\n", il, is_recr(il) ? "GDN" : "attention", verdict.c_str(), rs, ls, 1e3 * sec / T); fflush(stdout);
    }
    if (getenv("HEAD")) {   // output head on the last token from the llama.cpp l_last-39 dump, vs the CPU reference logits
        std::vector<float> l39 = rd_f32(find_dump(D, "l_last-39")); CK(hipMemcpy(R, l39.data() + l39.size() - 8192, 8192 * 4, hipMemcpyHostToDevice)); load_globals(); head(R, O_logits);
        std::vector<float> lg(248320); CK(hipMemcpy(lg.data(), O_logits, lg.size() * 4, hipMemcpyDeviceToHost)); int id[5]; float v[5]; top5(lg.data(), 248320, id, v);
        if (rf) { std::vector<float> c = rd_f32(std::string(rf) + "/ref_out_logits.bin"); Cmp r = cmp_rows(lg.data(), c.data(), 1, 248320); int ci[5]; float cv[5]; top5(c.data(), 248320, ci, cv);
            bool ok = !r.over && ci[0] == id[0]; fails += !ok; checked++; printf("HEAD %s: logits worst scaled %.3e relRMS %.3e bit-exact %.1f%%, top1 card %d cpu %d\n", ok ? "PASS" : "FAIL", r.ws, r.wr, 100.0 * r.exact / r.n, id[0], ci[0]); }
        std::string ro = find_dump(D, "result_output"); if (!ro.empty()) { std::vector<float> c = rd_f32(ro); int ci[5]; float cv[5]; top5(c.data(), 248320, ci, cv); Cmp r = cmp_rows(lg.data(), c.data(), 1, 248320); printf("HEAD vs llama.cpp (info): worst scaled %.3e, top1 card %d llama %d\n", r.ws, id[0], ci[0]); }
    }
    print_timing("teacher"); printf("OVERALL %s: %d of %d checks failed (MUT=%d)\n", fails ? "FAIL" : "PASS", fails, checked, G_MUT); return fails ? 1 : 0;
}
static int mode_ppl() {
    const char *bf = getenv("BASE"); if (!bf) { fprintf(stderr, "ppl: need BASE (a llama-perplexity _logits_ file; its tokens are used)\n"); return 2; }
    FILE *fb = fopen(bf, "rb"); if (!fb) { perror(bf); return 2; } char mg[8]; uint32_t n_ctx; int32_t n_vocab, n_chunk;
    if (fread(mg, 1, 8, fb) != 8 || memcmp(mg, "_logits_", 8) || fread(&n_ctx, 4, 1, fb) != 1 || fread(&n_vocab, 4, 1, fb) != 1 || fread(&n_chunk, 4, 1, fb) != 1) { fprintf(stderr, "ppl: %s is not a _logits_ file\n", bf); return 2; }
    if (n_vocab != 248320 || (int)n_ctx > NCTX) { fprintf(stderr, "ppl: base n_vocab %d n_ctx %u (engine context %d)\n", n_vocab, n_ctx, NCTX); return 2; }
    std::vector<int32_t> toks((size_t)n_ctx * n_chunk); if (fread(toks.data(), 4, toks.size(), fb) != toks.size()) { fprintf(stderr, "ppl: short token block\n"); return 2; }
    int chunks = getenv("CHUNKS") ? std::min(atoi(getenv("CHUNKS")), (int)n_chunk) : n_chunk; const int first = n_ctx / 2, nrow = n_ctx - 1 - first, nv = 2 * ((n_vocab + 1) / 2) + 4;
    FILE *fo = nullptr; if (getenv("OUT")) { fo = fopen(getenv("OUT"), "wb"); if (!fo) { perror(getenv("OUT")); return 2; }
        fwrite("_logits_", 1, 8, fo); fwrite(&n_ctx, 4, 1, fo); fwrite(&n_vocab, 4, 1, fo); int32_t cc = chunks; fwrite(&cc, 4, 1, fo); fwrite(toks.data(), 4, (size_t)n_ctx * chunks, fo); }
    printf("ppl: base %s, n_ctx %u, chunks %d of %d, scored per chunk %d, %s\n", bf, n_ctx, chunks, n_chunk, nrow, RESIDENT ? "weights resident" : "weights streamed per layer"); fflush(stdout);
    printf("chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              dp RMS            Same top p     seconds\n");
    float *R = dal<float>((size_t)n_ctx * 8192); std::vector<uint16_t> base((size_t)nrow * nv), enc(fo ? (size_t)nv : 0); std::vector<float> lg(n_vocab), kv, pdv; KLD kld;
    for (int c = 0; c < chunks; c++) {
        double t0 = now_s(); if (fread(base.data(), 2, base.size(), fb) != base.size()) { fprintf(stderr, "ppl: short base chunk %d\n", c); return 2; }
        reset_all(); std::vector<int> ct(toks.begin() + (size_t)c * n_ctx, toks.begin() + (size_t)(c + 1) * n_ctx); run_span(ct, 0, n_ctx, R); double t1 = now_s();
        load_globals();
        for (int i = 0; i < nrow; i++) { head(R + (size_t)(first + i) * 8192, O_logits); CK(hipMemcpy(lg.data(), O_logits, (size_t)n_vocab * 4, hipMemcpyDeviceToHost));
            auto r = kl_row(n_vocab, lg.data(), base.data() + (size_t)i * nv, ct[first + i + 1], kld); kv.push_back((float)r.first); pdv.push_back(r.second);
            if (fo) { ppl_encode(n_vocab, lg.data(), enc.data()); fwrite(enc.data(), 2, nv, fo); } }
        if (!RESIDENT) free_prefix("output");
        auto lp = mean_unc(kld.sum_nll, kld.sum_nll2, kld.count), lpb = mean_unc(kld.sum_nll_base, kld.sum_nll_base2, kld.count); double cov = covar(kld.sum_nll, kld.sum_nll_base, kld.sum_nll_nll_base, kld.count);
        auto kd = mean_unc(kld.sum_kld, kld.sum_kld2, kld.count), pm = mean_unc(kld.sum_p_diff2, kld.sum_p_diff4, kld.count); double pt = 1. * kld.n_same_top / kld.count;
        printf("%4d    %9.4lf ± %9.4lf    %10.5lf ± %10.5lf    %10.5lf ± %10.5lf    %6.3lf ± %6.3lf %%    %6.3lf ± %6.3lf %%   %.1f (layers %.1f, head %.1f)\n", c + 1, exp(lp.first), exp(lp.first) * lp.second,
               lp.first - lpb.first, sqrt(lp.second * lp.second + lpb.second * lpb.second - 2.0 * cov), kd.first, kd.second, 100.0 * sqrt(pm.first), 100.0 * 0.5 / sqrt(pm.first) * pm.second, 100.0 * pt, 100.0 * sqrt(pt * (1 - pt) / (kld.count - 1)),
               now_s() - t0, t1 - t0, now_s() - t1); fflush(stdout);
        print_timing("ppl so far");
    }
    if (fo) fclose(fo); fclose(fb);
    std::sort(kv.begin(), kv.end()); std::sort(pdv.begin(), pdv.end());
    auto pct = [](const std::vector<float> &v, float f) { if (f <= 0) return v.front(); if (f >= 1) return v.back(); float p = f * (v.size() - 1); size_t ip = (size_t)p; p -= ip; return (1 - p) * v[ip] + p * v[std::min(ip + 1, v.size() - 1)]; };
    auto lp = mean_unc(kld.sum_nll, kld.sum_nll2, kld.count), lpb = mean_unc(kld.sum_nll_base, kld.sum_nll_base2, kld.count); double cov = covar(kld.sum_nll, kld.sum_nll_base, kld.sum_nll_nll_base, kld.count);
    auto kd = mean_unc(kld.sum_kld, kld.sum_kld2, kld.count), pm = mean_unc(kld.sum_p_diff2, kld.sum_p_diff4, kld.count); double pt = 1. * kld.n_same_top / kld.count;
    printf("====== Perplexity statistics ======\nMean PPL(Q)                   : %10.6lf ± %10.6lf\nMean PPL(base)                : %10.6lf ± %10.6lf\n", exp(lp.first), exp(lp.first) * lp.second, exp(lpb.first), exp(lpb.first) * lpb.second);
    printf("Mean ln(PPL(Q)/PPL(base))     : %10.6lf ± %10.6lf\n", lp.first - lpb.first, sqrt(lp.second * lp.second + lpb.second * lpb.second - 2.0 * cov));
    printf("====== KL divergence statistics ======\nMean    KLD: %10.6lf ± %10.6lf\nMaximum KLD: %10.6f\n99.9%%   KLD: %10.6f\n99.0%%   KLD: %10.6f\nMedian  KLD: %10.6f\n", kd.first, kd.second, kv.back(), pct(kv, 0.999f), pct(kv, 0.99f), pct(kv, 0.5f));
    printf("====== Token probability statistics ======\nRMS dp    : %6.3lf %%\nSame top p: %6.3lf ± %5.3lf %%\nscored tokens %zu\n", 100.0 * sqrt(pm.first), 100.0 * pt, 100.0 * sqrt(pt * (1 - pt) / (kld.count - 1)), kld.count);
    print_timing("ppl"); return 0;
}
static int mode_gen() {
    const char *tf = getenv("TOKENS"); if (!tf) { fprintf(stderr, "gen: need TOKENS (prompt; a TOKENS line or plain ids), NGEN; REF_GEN optional (file with a GEN line = reference tokens)\n"); return 2; }
    std::vector<int> toks = read_tokens(tf, "TOKENS"); const int P = (int)toks.size(), NG = getenv("NGEN") ? atoi(getenv("NGEN")) : 8;
    std::vector<int> ref; if (getenv("REF_GEN")) ref = read_tokens(getenv("REF_GEN"), "GEN");
    if (P + NG > NCTX) { fprintf(stderr, "gen: prompt %d + %d over context %d\n", P, NG, NCTX); return 2; }
    printf("gen: prompt %d tokens, %d new tokens (greedy), %s\n", P, NG, RESIDENT ? "weights resident" : "weights streamed per layer (slow decode)"); fflush(stdout);
    float *R = dal<float>((size_t)P * 8192); std::vector<float> lg(248320); load_globals(); reset_all();
    if (G_MTP == 1) return mode_mtp_gen(toks, NG, ref, R);
    if (G_MTP == 2) return mode_mtp_test(toks, R);
    double t0 = now_s(); run_span(toks, 0, P, R); CK(hipDeviceSynchronize()); double tp = now_s() - t0; int same = 0, first_diff = -1; double TDEC_ = 0;
    for (int step = 0; step <= NG; step++) {
        double ts = now_s(); if (step > 0) { P2_STEP = (G_PROF == 2); run_span(toks, P + step - 1, P + step, R); P2_STEP = false; }
        double tl = now_s(); if (G_PROF == 1 && step > 0) CK(hipDeviceSynchronize());
        double th0 = now_s(); head(R + (size_t)(step == 0 ? P - 1 : 0) * 8192, O_logits); P2_STEP = false; if (G_PROF == 1 && step > 0) CK(hipDeviceSynchronize()); double th1 = now_s();
        CK(hipMemcpy(lg.data(), O_logits, lg.size() * 4, hipMemcpyDeviceToHost)); int id[5]; float v[5]; top5(lg.data(), 248320, id, v);
        if (G_PROF && step > 0) { PPD_LAYERS += tl - ts; PPD_HEAD += th1 - th0; PPD_HOST += now_s() - th1; PPD_STEPS++; }
        int rt = step < (int)ref.size() ? ref[step] : -1; if (rt >= 0) { if (rt == id[0]) same++; else if (first_diff < 0) first_diff = step; }
        const double tstep_ = step ? now_s() - ts : tp; if (step) TDEC_ += tstep_;
        printf("step %d token %d ref %d %s top5 %d:%.4f %d:%.4f %d:%.4f %d:%.4f %d:%.4f (%.4f s%s)\n", step, id[0], rt, rt < 0 ? "-" : (rt == id[0] ? "same" : "DIFF"), id[0], v[0], id[1], v[1], id[2], v[2], id[3], v[3], id[4], v[4], tstep_, step ? "" : ", prompt"); fflush(stdout);
        if (step > 0 && G_PROF == 2) { p2_end_step(); P2_WALL += now_s() - ts; P2_HOSTGAP += th0 - tl; }   // session 65: read once, after the blocking logits copy
        if (step < NG) toks.push_back(id[0]);
    }
    printf("gen: prompt %.4f s (%.2f tok/s), same as reference %d of %d (first difference at step %d; informational)\n", tp, P / tp, same, std::min(NG + 1, (int)ref.size()), first_diff);
    if (NG > 0) printf("gen: decode %d steps %.4f s total (%.3f tok/s, %.3f ms/step; includes head, logits copy and top5)\n", NG, TDEC_, NG / TDEC_, 1e3 * TDEC_ / NG);
    print_timing("gen"); pp_print(); ple_host_print(); rfprobe_report(); rfprobe2_report();
    if (G_PROF && PPD_STEPS) printf("PROF decode steps %ld: layers (incl. per-layer syncs) %.2f ms/step, head (output hc mix + lm head) %.2f ms/step, logits copy + top5 %.2f ms/step\n", PPD_STEPS, 1e3 * PPD_LAYERS / PPD_STEPS, 1e3 * PPD_HEAD / PPD_STEPS, 1e3 * PPD_HOST / PPD_STEPS);
    return 0;
}
#include "serve.inc"
int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s teacher|ppl|gen <shard1.gguf> <shard2.gguf>\n env: CTX, RESIDENT=1, MAX_GIB, MUT, DUMP_DIR; teacher: TOKENS DUMPS REF LAYERS HEAD; ppl: BASE CHUNKS OUT; gen: TOKENS NGEN REF_GEN\n", argv[0]); return 2; }
    if (argc >= 4 && std::string(argv[1]) == "cmp") {   // host only: q35e cmp <card file> <reference file> [width]; compares the first min(rows) rows
        int W = argc > 4 ? atoi(argv[4]) : 8192; std::vector<float> a = rd_f32(argv[2]), b = rd_f32(argv[3]); int T = (int)(std::min(a.size(), b.size()) / W); Cmp r = cmp_rows(a.data(), b.data(), T, W);
        printf("cmp %s vs %s: rows %d, worst scaled %.3e (row %d), worst relRMS %.3e, rows over 1e-4 %d, bit-exact %.4f%% -> %s\n", argv[2], argv[3], T, r.ws, r.wt, r.wr, r.over, 100.0 * r.exact / r.n, r.over ? "FAIL" : "PASS"); return r.over ? 1 : 0; }
    std::string mode = argv[1];
    const bool is_serve = (mode == "--serve" || mode == "serve");
    if (is_serve) {
        int pfd = dup(STDOUT_FILENO);
        if (pfd >= 0) { SERVE_OUT = fdopen(pfd, "w"); if (SERVE_OUT) setvbuf(SERVE_OUT, nullptr, _IOLBF, 0); dup2(STDERR_FILENO, STDOUT_FILENO); }
    }
    if (getenv("MUT")) G_MUT = atoi(getenv("MUT")); RESIDENT = getenv("RESIDENT") && atoi(getenv("RESIDENT")) == 1; if (getenv("DUMP_DIR")) DUMP_DIR = getenv("DUMP_DIR");
    MD.open_all(argv[2], argv[3]); TE_T = &MD.T("token_embd.weight"); TE_RB = g_type_bytes(TE_T->type, 2048);
    // context: what the mode needs, or CTX if larger
    int need_ctx = 64;
    if (mode == "teacher") need_ctx = (int)read_tokens(getenv("TOKENS") ? getenv("TOKENS") : "/dev/null", "TOKENS").size() + 1;
    else if (mode == "ppl") { FILE *f = getenv("BASE") ? fopen(getenv("BASE"), "rb") : nullptr; uint32_t nc = 0; if (f) { fseek(f, 8, SEEK_SET); if (fread(&nc, 4, 1, f) != 1) nc = 0; fclose(f); } need_ctx = (int)nc; }
    else if (mode == "gen") need_ctx = (int)read_tokens(getenv("TOKENS") ? getenv("TOKENS") : "/dev/null", "TOKENS").size() + (getenv("NGEN") ? atoi(getenv("NGEN")) : 8) + 1;
    else if (is_serve) {
        need_ctx = 25600;
        for (int i = 4; i + 1 < argc; i++) {
            if (std::string(argv[i]) == "--ctx" || std::string(argv[i]) == "--max-context") need_ctx = atoi(argv[i + 1]);
        }
    }
    else { fprintf(stderr, "unknown mode %s\n", mode.c_str()); return 2; }
    NCTX = std::max(need_ctx, getenv("CTX") ? atoi(getenv("CTX")) : 0); NCTX = ((NCTX + 255) / 256) * 256;
    // card memory needed (weights + cache/state + work buffers + activations + margin), checked against what is free
    G_MTP = getenv("MTP") ? atoi(getenv("MTP")) : 0;
    size_t maxlayer = 0, all = 0; for (int il = 0; il < (G_MTP ? 41 : 40); il++) { size_t b = prefix_bytes(LP(il)); maxlayer = std::max(maxlayer, b); all += b; }
    size_t wneed = RESIDENT ? all + globals_bytes() : maxlayer + globals_bytes();
    size_t act = (size_t)(is_serve ? (std::max(1, getenv("BATCH") ? atoi(getenv("BATCH")) : 0) + 1) : (mode == "ppl" ? NCTX : need_ctx)) * 8192 * 4;
    BATCH = getenv("BATCH") ? atoi(getenv("BATCH")) : 0; G_NOMM = getenv("NOMM") ? atoi(getenv("NOMM")) : 0; G_GROUP = (BATCH > 1 && getenv("GROUP")) ? atoi(getenv("GROUP")) : 0; G_PROF = getenv("PROF") ? atoi(getenv("PROF")) : 0; G_ATTB = (BATCH > 1 && getenv("ATTB")) ? atoi(getenv("ATTB")) : 0; G_HCB = (BATCH > 1 && getenv("HCB")) ? atoi(getenv("HCB")) : 0; G_GDNB = (BATCH > 1 && getenv("GDNB")) ? atoi(getenv("GDNB")) : 0; if (getenv("GDN_H0")) G_H0 = atoi(getenv("GDN_H0")); if (getenv("GDN_NH")) G_NH = atoi(getenv("GDN_NH")); if (getenv("GDN_RS")) G_RS = atoi(getenv("GDN_RS")); if (getenv("GDN_LDS")) G_LDS = atoi(getenv("GDN_LDS")); G_PLEB = (BATCH > 1 && getenv("PLEB")) ? atoi(getenv("PLEB")) : 0; G_SHB = (BATCH > 1 && getenv("SHB")) ? atoi(getenv("SHB")) : 0; G_ROUTEP = getenv("ROUTEP") ? atoi(getenv("ROUTEP")) : 0; G_MVF = getenv("MVF") ? atoi(getenv("MVF")) : 0; G_EXPF = getenv("EXPF") ? atoi(getenv("EXPF")) : 0; G_ATTF = getenv("ATTF") ? atoi(getenv("ATTF")) : 0; G_HCF = getenv("HCF") ? atoi(getenv("HCF")) : 0; G_MMF = getenv("MMF") ? atoi(getenv("MMF")) : 0; G_ATTPF = getenv("ATTPF") ? atoi(getenv("ATTPF")) : 0; G_ATTSF = getenv("ATTSF") ? atoi(getenv("ATTSF")) : 0; G_GRPF = getenv("GRPF") ? atoi(getenv("GRPF")) : 0; G_IDXF = getenv("IDXF") ? atoi(getenv("IDXF")) : 0; G_WVPF = getenv("WVPF") ? atoi(getenv("WVPF")) : 0; G_PLEF = getenv("PLEF") ? atoi(getenv("PLEF")) : 0; G_RTF = getenv("RTF") ? atoi(getenv("RTF")) : 0; G_APREPF = getenv("APREPF") ? atoi(getenv("APREPF")) : 0; G_Q8F = getenv("Q8F") ? atoi(getenv("Q8F")) : 0; G_MOUTF = getenv("MOUTF") ? atoi(getenv("MOUTF")) : 0; G_Q6GF = getenv("Q6GF") ? atoi(getenv("Q6GF")) : 0; G_HCDF = getenv("HCDF") ? atoi(getenv("HCDF")) : 0; G_HCRF = getenv("HCRF") ? atoi(getenv("HCRF")) : 0; G_EXPF2 = getenv("EXPF2") ? atoi(getenv("EXPF2")) : 0; G_MINF = getenv("MINF") ? atoi(getenv("MINF")) : 0; G_GDNF1 = getenv("GDNF1") ? atoi(getenv("GDNF1")) : 0; G_RTF1 = getenv("RTF1") ? atoi(getenv("RTF1")) : 0; G_APREPF1 = getenv("APREPF1") ? atoi(getenv("APREPF1")) : 0; G_WVF1 = getenv("WVF1") ? atoi(getenv("WVF1")) : 0; G_ATTSF1 = getenv("ATTSF1") ? atoi(getenv("ATTSF1")) : 0; G_Q8QF = getenv("Q8QF") ? atoi(getenv("Q8QF")) : 0; G_PROFQ = getenv("PROFQ") ? atoi(getenv("PROFQ")) : 0; G_Q8QD = getenv("Q8QD") ? atoi(getenv("Q8QD")) : 0; G_MVQ8F = getenv("MVQ8F") ? atoi(getenv("MVQ8F")) : 0; G_HCDW = getenv("HCDW") ? atoi(getenv("HCDW")) : 0; G_HCRF1 = getenv("HCRF1") ? atoi(getenv("HCRF1")) : 0; G_NOLSYNC = getenv("NOLSYNC") ? atoi(getenv("NOLSYNC")) : 0; G_HCUW = getenv("HCUW") ? atoi(getenv("HCUW")) : 0; G_ROUTEF2 = getenv("ROUTEF2") ? atoi(getenv("ROUTEF2")) : 0; G_EXPF3 = getenv("EXPF3") ? atoi(getenv("EXPF3")) : 0; G_RFUSE = getenv("RFUSE") ? atoi(getenv("RFUSE")) : 0; G_GDNW = getenv("GDNW") ? atoi(getenv("GDNW")) : 0; G_GDNF2 = getenv("GDNF2") ? atoi(getenv("GDNF2")) : 0; G_HCMQ = getenv("HCMQ") ? atoi(getenv("HCMQ")) : 0; G_MVS = getenv("MVS") ? atoi(getenv("MVS")) : 0; G_EXPF4 = getenv("EXPF4") ? atoi(getenv("EXPF4")) : 0; G_HCU = getenv("HCU") ? atoi(getenv("HCU")) : 0; G_APF = getenv("APF") ? atoi(getenv("APF")) : 0; G_PLEH = getenv("PLEH") ? atoi(getenv("PLEH")) : 0; G_PLEN = getenv("PLEN") ? atoi(getenv("PLEN")) : 0; G_HCRX = getenv("HCRX") ? atoi(getenv("HCRX")) : 0; G_SGF = getenv("SGF") ? atoi(getenv("SGF")) : 0; G_SHGU = getenv("SHGU") ? atoi(getenv("SHGU")) : 0; G_Q6M24 = getenv("Q6M24") ? atoi(getenv("Q6M24")) : 0; G_Q8PF = getenv("Q8PF") ? atoi(getenv("Q8PF")) : 0; G_Q6U = getenv("Q6U") ? atoi(getenv("Q6U")) : 0; G_WVG = getenv("WVG") ? atoi(getenv("WVG")) : 0; G_Q8QB = getenv("Q8QB") ? atoi(getenv("Q8QB")) : 0; G_Q8KB = getenv("Q8KB") ? atoi(getenv("Q8KB")) : 0; G_BF16B = getenv("BF16B") ? atoi(getenv("BF16B")) : 0; G_F32B = getenv("F32B") ? atoi(getenv("F32B")) : 0; G_RTB = getenv("RTB") ? atoi(getenv("RTB")) : 0; G_RMSB = getenv("RMSB") ? atoi(getenv("RMSB")) : 0; G_GDNCB = getenv("GDNCB") ? atoi(getenv("GDNCB")) : 0; G_WVSC = getenv("WVSC") ? atoi(getenv("WVSC")) : 0; G_KQS = getenv("KQS") ? atoi(getenv("KQS")) : 0; G_FA = getenv("FA") ? atoi(getenv("FA")) : 0; G_HEADW = getenv("HEADW") ? atoi(getenv("HEADW")) : 0; G_MVU = getenv("MVU") ? atoi(getenv("MVU")) : 0; G_SDU = getenv("SDU") ? atoi(getenv("SDU")) : 0; G_MWU = getenv("MWU") ? atoi(getenv("MWU")) : 0; G_GDNU = getenv("GDNU") ? atoi(getenv("GDNU")) : 0; G_RMSU = getenv("RMSU") ? atoi(getenv("RMSU")) : 0; G_RMSP = getenv("RMSP") ? atoi(getenv("RMSP")) : 0; G_EXPF5 = getenv("EXPF5") ? atoi(getenv("EXPF5")) : 0; G_EXPD = getenv("EXPD") ? atoi(getenv("EXPD")) : 0; G_RFPROBE = getenv("RFPROBE") ? atoi(getenv("RFPROBE")) : 0; if (getenv("HCRX_S0")) G_HCRX_S0 = std::min(2048, std::max(1, atoi(getenv("HCRX_S0")))); if (getenv("ATT_H0")) A_H0 = atoi(getenv("ATT_H0")); if (getenv("ATT_NH")) A_NH = atoi(getenv("ATT_NH")); G_APREPB = (BATCH > 1 && getenv("APREPB")) ? atoi(getenv("APREPB")) : 0; if (getenv("ATB")) ATB = std::max(1, atoi(getenv("ATB")));
    size_t need = wneed + state_bytes(NCTX) + scratch_bytes(NCTX) + mtp_bytes() + batch_bytes(BATCH) + (G_GROUP ? group_bytes(BATCH) : 0) + attnb_bytes(NCTX) + gdnb_bytes(BATCH) + aprepb_bytes(BATCH) + pleb_bytes(BATCH) + shb_bytes(BATCH) + act + ((size_t)256 << 20);
    int ndev = 0; CK(hipGetDeviceCount(&ndev)); hipDeviceProp_t pr; CK(hipGetDeviceProperties(&pr, 0));
    if (ndev != 1 || std::string(pr.gcnArchName).rfind("gfx906", 0) != 0) { fprintf(stderr, "refusing: need exactly one visible gfx906 device (use HIP_VISIBLE_DEVICES)\n"); return 3; }
    size_t fr, tot; CK(hipMemGetInfo(&fr, &tot));
    printf("q35e %s: device %s pci %02x:%02x free %.2f GiB; context %d; need about %.2f GiB (weights %.2f %s, cache+state %.3f, work %.3f, activations %.3f, margin 0.25)\n", mode.c_str(), pr.gcnArchName, pr.pciBusID, pr.pciDeviceID, fr / 1073741824.0, NCTX,
           need / 1073741824.0, wneed / 1073741824.0, RESIDENT ? "resident" : "largest layer + head", state_bytes(NCTX) / 1073741824.0, scratch_bytes(NCTX) / 1073741824.0, act / 1073741824.0); fflush(stdout);
    if (fr < need) { fprintf(stderr, "refusing: card has %.2f GiB free, this run needs about %.2f GiB\n", fr / 1073741824.0, need / 1073741824.0); return 3; }
    if (getenv("MAX_GIB") && need > (size_t)(atof(getenv("MAX_GIB")) * 1073741824.0)) { fprintf(stderr, "refusing: needs about %.2f GiB, over MAX_GIB=%s\n", need / 1073741824.0, getenv("MAX_GIB")); return 3; }
    alloc_state(); alloc_scratch(); if (G_MTP) alloc_mtp(); if (BATCH > 1) { alloc_batch(BATCH); if (G_GROUP) alloc_group(BATCH); if (G_ATTB) alloc_attnb(NCTX); if (G_GDNB) alloc_gdnb(BATCH); if (G_APREPB) alloc_aprepb(BATCH); if (G_PLEB) alloc_pleb(BATCH); if (G_SHB) alloc_shb(BATCH); printf("batch: chunks of %d tokens, batch buffers %.3f GiB, dense Q8_0 GEMM %s\n", BATCH, batch_bytes(BATCH) / 1073741824.0, G_NOMM ? "off (NOMM)" : "on"); if (G_GROUP) printf("experts grouped by expert (GROUP=1)\n"); }
    ple_map_init(); rope_table();
    if (RESIDENT) { double t0 = now_s(); for (int il = 0; il < (G_MTP ? 41 : 40); il++) load_prefix(LP(il)); load_globals(); CK(hipDeviceSynchronize()); printf("loaded %.2f GiB of weights in %.1f s\n", W_BYTES / 1073741824.0, now_s() - t0); if (G_Q8RP == 1) printf("Q8RP: repacked %ld Q8_0 tensors on the host in %.2f s\n", Q8RP_N, Q8RP_T); }
    int rc = is_serve ? mode_serve() : mode == "teacher" ? mode_teacher() : mode == "ppl" ? mode_ppl() : mode_gen();
    CK(hipMemGetInfo(&fr, &tot)); printf("end: card weights now %.2f GiB (peak %.2f), work+state buffers %.2f GiB, free %.2f GiB\n", W_BYTES / 1073741824.0, W_PEAK / 1073741824.0, S_BYTES / 1073741824.0, fr / 1073741824.0);
    return rc;
}

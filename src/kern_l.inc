// kern_l.inc - step 9b: the step-9a device code (engine2.hip lines 4-195 minus the CPU-reference declarations), shared by q35e.hip
#include "kern_base.inc"
#include "gmath.inc"   // step 9b: glibc-exact expf / log1pf on the card
#include <map>
#include <chrono>
#include <vector>
static int G_MUT = 0;
// ------------------------------------------------------------------ device math (bit-exact ports where the reference has its own code)
__device__ float v_expf_s(float x) {   // ggml_v_expf (AVX2) per lane
    const float r = 0x1.8p23f; float z = fmaf(x, 0x1.715476p+0f, r); float n = z - r;
    float b = fmaf(-n, 0x1.7f7d1cp-20f, fmaf(-n, 0x1.62e4p-1f, x));
    unsigned e = __float_as_uint(z) << 23; float k = __uint_as_float(e + __float_as_uint(1.0f));
    bool c = fabsf(n) > 126.0f; float u = b * b;
    float j = fmaf(fmaf(fmaf(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u, fmaf(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)), u, 0x1.ffffecp-1f * b);
    if (!c) return fmaf(j, k, k);
    unsigned g = (n <= 0.0f) ? 0x82000000u : 0u; float s1 = __uint_as_float(g + 0x7f000000u), s2 = __uint_as_float(e - g);
    if (fabsf(n) > 192.0f) return s1 * s1;
    return fmaf(s2, j, s2) * s1;
}
__device__ __forceinline__ float silu_s(float x) { return __fdiv_rn(x, 1.0f + v_expf_s(0.0f - x)); }
__device__ __forceinline__ float sigm(float x) { return __fdiv_rn(1.0f, 1.0f + g_expf(-x)); }          // g_expf = glibc expf bit for bit (gmath.inc)
__device__ __forceinline__ float softplus_s(float x) { return (x > 20.0f) ? x : g_log1pf(g_expf(x)); }
__device__ float vdot_f32(int n, const float *x, const float *y) {          // ggml_vec_dot_f32 order (4x8 accumulators)
    float s[4][8]; for (int j = 0; j < 4; j++) for (int l = 0; l < 8; l++) s[j][l] = 0.f;
    for (int i = 0; i < n; i += 32) for (int j = 0; j < 4; j++) for (int l = 0; l < 8; l++) s[j][l] = fmaf(x[i + j * 8 + l], y[i + j * 8 + l], s[j][l]);
    for (int l = 0; l < 8; l++) { s[0][l] += s[2][l]; s[1][l] += s[3][l]; } for (int l = 0; l < 8; l++) s[0][l] += s[1][l];
    float t0[4]; for (int j = 0; j < 4; j++) t0[j] = s[0][j] + s[0][4 + j]; return (t0[0] + t0[1]) + (t0[2] + t0[3]);
}
__device__ float vdot_f32h(int n, const float *x, const uint16_t *y) {
    float s[4][8]; for (int j = 0; j < 4; j++) for (int l = 0; l < 8; l++) s[j][l] = 0.f;
    for (int i = 0; i < n; i += 32) for (int j = 0; j < 4; j++) for (int l = 0; l < 8; l++) s[j][l] = fmaf(x[i + j * 8 + l], h2f(y[i + j * 8 + l]), s[j][l]);
    for (int l = 0; l < 8; l++) { s[0][l] += s[2][l]; s[1][l] += s[3][l]; } for (int l = 0; l < 8; l++) s[0][l] += s[1][l];
    float t0[4]; for (int j = 0; j < 4; j++) t0[j] = s[0][j] + s[0][4 + j]; return (t0[0] + t0[1]) + (t0[2] + t0[3]);
}
__constant__ int8_t KV_IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
// ------------------------------------------------------------------ generic small kernels
__global__ void k_rms2(const float *x, int xs, const float *w, int ws, float *y, int ys, int n, float eps, float post, int haspost) {
    const float *xr = x + (size_t)blockIdx.x * xs; float *yr = y + (size_t)blockIdx.x * ys; const float *wr = w ? w + (size_t)blockIdx.x * ws : nullptr;
    __shared__ float sc;
    if (threadIdx.x == 0) { double s = 0; for (int i = 0; i < n; i++) s += (double)(xr[i] * xr[i]); float mean = (float)(s / (double)n); sc = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads(); float scale = sc;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = wr ? (xr[i] * scale) * wr[i] : xr[i] * scale; if (haspost) v *= post; yr[i] = v; }
}
__global__ void k_copy2d(const float *x, int xs, float *y, int ys, int n) { for (int i = threadIdx.x; i < n; i += blockDim.x) y[(size_t)blockIdx.x * ys + i] = x[(size_t)blockIdx.x * xs + i]; }
__global__ void k_rope(float *x, int stride, const float *cs, const float *sn) {
    int j = threadIdx.x; if (j >= 32) return; float *h = x + (size_t)blockIdx.x * stride; float x0 = h[j], x1 = h[j + 32];
    h[j] = fmaf(x0, cs[j], -(x1 * sn[j])); h[j + 32] = fmaf(x0, sn[j], x1 * cs[j]);
}
__global__ void k_f2h(const float *x, uint16_t *y, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = f2h(x[i]); }
// ------------------------------------------------------------------ GDN (linear attention)
__global__ void k_gdn_conv(const float *qkvz, float *conv, const float *cw, float *csil, int mut) {
    int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= 8192) return;
    float sq[4] = {conv[c], conv[8192 + c], conv[16384 + c], qkvz[c]}; float s = 0.0f;
    for (int k = 0; k < 4; k++) { int kk = mut == 1 ? 3 - k : k; s = s + sq[k] * cw[(size_t)c * 4 + kk]; }
    csil[c] = silu_s(s); conv[c] = sq[1]; conv[8192 + c] = sq[2]; conv[16384 + c] = sq[3];
}
__global__ void k_gdn_bg(const float *ba, const float *dtb, const float *ssm_a, float *beta, float *gate) {
    int i = threadIdx.x; if (i >= 32) return; beta[i] = sigm(ba[i]); float sp = softplus_s(ba[32 + i] + dtb[i]); gate[i] = sp * ssm_a[i];
}
__global__ void k_gdn_delta(const float *qn, const float *kn, const float *vv, const float *beta, const float *gate, float *state, float *attn, float scale, int mut) {
    int hd = blockIdx.x, j = threadIdx.x; float *s = state + (size_t)hd * 16384 + (size_t)j * 128;
    const float *qd = qn + (hd % 16) * 128, *kd = kn + (hd % 16) * 128, *vd = vv + hd * 128;
    float bv = beta[hd], eg = mut == 2 ? 1.0f : g_expf(gate[hd]);
    float row[128]; for (int i = 0; i < 128; i++) row[i] = s[i] * eg;
    float d = (vd[j] - vdot_f32(128, row, kd)) * bv;
    for (int i = 0; i < 128; i++) { row[i] = fmaf(kd[i], d, row[i]); s[i] = row[i]; }
    attn[hd * 128 + j] = vdot_f32(128, row, qd) * scale;
}
__global__ void k_gdn_gnorm(const float *attn, const float *nw, const float *qkvz, float *fo, float eps, int mut) {
    int hd = blockIdx.x; const float *x = attn + hd * 128; __shared__ float sc;
    if (threadIdx.x == 0) { double s = 0; for (int i = 0; i < 128; i++) s += (double)(x[i] * x[i]); float mean = (float)(s / 128.0); sc = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads(); int zh = mut == 3 ? (hd + 1) % 32 : hd;
    for (int j = threadIdx.x; j < 128; j += blockDim.x) { float t = (x[j] * sc) * nw[j]; fo[hd * 128 + j] = t * sigm(qkvz[8192 + zh * 128 + j]); }
}
// ------------------------------------------------------------------ full attention + QSA
__global__ void k_pool(const uint16_t *ikr, int pp, const float *iknw, float eps, const float *cs, const float *sn, uint16_t *ipk, float *pnew) {
    __shared__ float s[128], o[128]; __shared__ float scl; int i = threadIdx.x;
    float v = h2f(ikr[(size_t)(4 * pp) * 128 + i]); for (int k = 1; k < 4; k++) v = v + h2f(ikr[(size_t)(4 * pp + k) * 128 + i]); v = v * 0.25f; s[i] = v; __syncthreads();
    if (i == 0) { double t = 0; for (int j = 0; j < 128; j++) t += (double)(s[j] * s[j]); float mean = (float)(t / 128.0); scl = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads(); o[i] = (s[i] * scl) * iknw[i]; __syncthreads();
    if (i < 32) { float x0 = o[i], x1 = o[i + 32]; float a = fmaf(x0, cs[i], -(x1 * sn[i])), b = fmaf(x0, sn[i], x1 * cs[i]); o[i] = a; o[i + 32] = b; }
    __syncthreads(); pnew[i] = o[i]; ipk[(size_t)pp * 128 + i] = f2h(o[i]);
}
__global__ void k_idx_score(const float *iq, const uint16_t *ipk, int nv, int npp, float wgt, float *score, int mut) {
    int pp = blockIdx.x * blockDim.x + threadIdx.x; if (pp >= npp) return; if (pp >= nv) { score[pp] = -INFINITY; return; }
    float s = 0.0f; for (int h = 0; h < 4; h++) { float qk = vdot_f32h(128, iq + h * 128, ipk + (size_t)pp * 128); float rl = mut == 5 ? qk : (qk > 0.0f ? qk : 0.0f); s = fmaf(rl, wgt, s); }
    score[pp] = s + 0.0f;
}
// std::partial_sort (libstdc++: __heap_select + __sort_heap) with comp(a,b) = sc[a] > sc[b], emulated step by step
__device__ __forceinline__ bool cg(const float *sc, int a, int b) { return sc[a] > sc[b]; }
__device__ void push_heap_(int *f, long hole, long top, int value, const float *sc) { long parent = (hole - 1) / 2; while (hole > top && cg(sc, f[parent], value)) { f[hole] = f[parent]; hole = parent; parent = (hole - 1) / 2; } f[hole] = value; }
__device__ void adjust_heap_(int *f, long hole, long len, int value, const float *sc) {
    long top = hole, sc2 = hole;
    while (sc2 < (len - 1) / 2) { sc2 = 2 * (sc2 + 1); if (cg(sc, f[sc2], f[sc2 - 1])) sc2--; f[hole] = f[sc2]; hole = sc2; }
    if ((len & 1) == 0 && sc2 == (len - 2) / 2) { sc2 = 2 * (sc2 + 1); f[hole] = f[sc2 - 1]; hole = sc2 - 1; }
    push_heap_(f, hole, top, value, sc);
}
__global__ void k_topk(const float *sc, int npp, int n_top, int N, int r, int *idx, int *topk, uint8_t *keep) {
    if (threadIdx.x || blockIdx.x) return;
    for (int j = 0; j < npp; j++) idx[j] = j;
    long len = n_top;
    if (len >= 2) { long parent = (len - 2) / 2; while (true) { int v = idx[parent]; adjust_heap_(idx, parent, len, v, sc); if (parent == 0) break; parent--; } }
    for (int i = n_top; i < npp; i++) if (cg(sc, idx[i], idx[0])) { int v = idx[i]; idx[i] = idx[0]; adjust_heap_(idx, 0, len, v, sc); }
    for (long m = len; m > 1;) { m--; int v = idx[m]; idx[m] = idx[0]; adjust_heap_(idx, 0, m, v, sc); }
    if (n_top > 1) { int t = idx[0]; idx[0] = idx[1]; idx[1] = t; }
    for (int j = 0; j < n_top; j++) topk[j] = idx[j];
    for (int c = 0; c < N; c++) keep[c] = 0;
    for (int j = 0; j < n_top; j++) { int pp = idx[j]; if (pp < 0 || pp >= npp || !(sc[pp] > -INFINITY)) continue; for (int k = 0; k < 4; k++) keep[4 * pp + k] = 1; }
    int n_tail = (r + 1) % 4; for (int k = 0; k < n_tail; k++) keep[r - k] = 1;
}
__global__ void k_att_scores(const float *qn, const uint16_t *kc, int N, float kq_scale, float *sv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= 16 * N) return; int hd = i / N, c = i % N, kvh = hd / 8;
    const uint16_t *kr = kc + (size_t)c * 512 + kvh * 256; const float *q = qn + hd * 256;
    float a[4][8]; for (int j = 0; j < 4; j++) for (int l = 0; l < 8; l++) a[j][l] = 0.f;
    for (int b = 0; b < 256; b += 32) for (int j = 0; j < 4; j++) for (int l = 0; l < 8; l++) a[j][l] = fmaf(h2f(kr[b + 8 * j + l]), q[b + 8 * j + l], a[j][l]);
    float acc[8]; for (int l = 0; l < 8; l++) acc[l] = (a[0][l] + a[1][l]) + (a[2][l] + a[3][l]);
    float rr[4]; for (int j = 0; j < 4; j++) rr[j] = acc[j] + acc[4 + j]; rr[0] += rr[2]; rr[1] += rr[3];
    float s = (rr[0] + rr[1]) * kq_scale; s += 0.0f; sv[i] = s;
}
__global__ void k_att_chunk(const float *sv, const uint16_t *vc, const uint8_t *keep, int N, int n_kv, int last, int cs, int nch, float *Mo, float *So, float *Acc, int mut) {
    int hd = blockIdx.x, ch = blockIdx.y, d = threadIdx.x, kvh = hd / 8, c0 = ch * cs, o = hd * nch + ch;
    if (c0 >= n_kv) { if (d == 0) { Mo[o] = -INFINITY; So[o] = -1.0f; } return; }
    int c1 = min(c0 + cs, n_kv), lim = mut == 7 ? last : last + 1; float M = -INFINITY, S = 0.0f, acc = 0.0f;
    for (int c = c0; c < c1 && c < lim; c++) {
        if (!keep[c]) continue; float s = sv[(size_t)hd * N + c]; float ms = 1.0f, vs = 1.0f;
        if (s > M) { float Mold = M; M = s; ms = g_expf(Mold - M); acc *= ms; } else vs = g_expf(s - M);
        acc = fmaf(h2f(vc[(size_t)c * 512 + kvh * 256 + d]), vs, acc); S = fmaf(S, ms, vs);
    }
    Acc[(size_t)o * 256 + d] = acc; if (d == 0) { Mo[o] = M; So[o] = S; }
}
__global__ void k_att_reduce(const float *Mo, const float *So, const float *Acc, int nch, int split, float *ctx) {
    int hd = blockIdx.x, d = threadIdx.x;
    if (!split) { float S = So[hd]; float inv = S == 0 ? 0.0f : __fdiv_rn(1.0f, S); ctx[hd * 256 + d] = Acc[(size_t)hd * 256 + d] * inv; return; }
    float Mf = -INFINITY, Sf = 0.0f, Vf = 0.0f;
    for (int ch = 0; ch < nch; ch++) { int o = hd * nch + ch; float Sc = So[o]; if (Sc < 0.0f || Sc == 0.0f) continue; float Mc = Mo[o];
        float Mn = fmaxf(Mf, Mc), so = g_expf(Mf - Mn), sn = g_expf(Mc - Mn); 
#ifndef REDUCE_UNFUSED   // fused combine is the default from 2026-12-16 12:30 PM PST (owner decision, lead I-20); -DREDUCE_UNFUSED = step-9b order
        Vf = fmaf(Vf, so, Acc[(size_t)o * 256 + d] * sn); Sf = fmaf(Sf, so, Sc * sn); Mf = Mn; }   // = llama.cpp CPU / reference REDUCE_MODE=1 (step 6)
#else
        Vf = Vf * so + Acc[(size_t)o * 256 + d] * sn; Sf = Sf * so + Sc * sn; Mf = Mn; }   // REDUCE_MODE=0 (unfused)
#endif

    if (Sf != 0.0f) { float inv = __fdiv_rn(1.0f, Sf); Vf *= inv; } ctx[hd * 256 + d] = Vf;
}
__global__ void k_gate_mul(const float *x, const float *g, float *y, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = x[i] * sigm(g[i]); }
// ------------------------------------------------------------------ MoE FFN
__global__ void k_route(const float *lg, float *probs, int *topk, float *wn, int mut) {
    if (threadIdx.x || blockIdx.x) return;
    float mx = -INFINITY; for (int i = 0; i < 256; i++) mx = (mx < lg[i]) ? lg[i] : mx;
    double sum = 0; for (int g = 0; g < 32; g++) { float v[8]; for (int l = 0; l < 8; l++) { v[l] = v_expf_s(lg[g * 8 + l] - mx); probs[g * 8 + l] = v[l]; } sum += (double)hsum8(v); }
    float inv = (float)(1.0 / sum); for (int i = 0; i < 256; i++) probs[i] *= inv;
    bool used[256]; for (int i = 0; i < 256; i++) used[i] = false;
    for (int k = 0; k < 8; k++) { int b = -1; for (int i = 0; i < 256; i++) if (!used[i] && (b < 0 || probs[i] > probs[b])) b = i; used[b] = true; topk[k] = b; }
    double sd = 0; for (int k = 0; k < 8; k++) sd += probs[topk[k]];
    float s = (float)sd; s = (s < 6.103515625e-5f) ? 6.103515625e-5f : s;
    for (int k = 0; k < 8; k++) wn[k] = mut == 8 ? probs[topk[k]] : __fdiv_rn(probs[topk[k]], s);
}
__global__ void k_swiglu(const float *g, const float *u, float *y, int n, int mut) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = mut == 9 ? silu_s(u[i]) * g[i] : silu_s(g[i]) * u[i]; }
__global__ void k_moe_sum(const float *dn, const float *wn, float *moe) { int j = blockIdx.x * blockDim.x + threadIdx.x; if (j >= 2048) return; float a = dn[j] * wn[0]; for (int k = 1; k < 8; k++) a = a + dn[k * 2048 + j] * wn[k]; moe[j] = a; }
__global__ void k_ffn_out(const float *moe, const float *sh, const float *sgl, float *out, int mut) { int j = blockIdx.x * blockDim.x + threadIdx.x; if (j >= 2048) return; float sgs = mut == 10 ? sgl[0] : sigm(sgl[0]); out[j] = moe[j] + sh[j] * sgs; }
// ------------------------------------------------------------------ hyper-connections
__global__ void k_hc_post(float *li, int nd, int nlo, int has_inj, float *lo, float *inj, int mut) {
    for (int i = threadIdx.x; i < nd; i += blockDim.x) { float v = mut == 11 ? li[i] : li[i] * 0.25f; li[i] = v; if (i < nlo) lo[i] = silu_s(v); else if (has_inj) inj[i - nlo] = v; }
}
__global__ void k_hc_mix(const float *xn, const float *gate, float *mixed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= 2048) return; float sum = 0.0f;
    for (int s = 0; s < 4; s++) sum = sum + xn[s * 2048 + i] * sigm(gate[s * 2048 + i]); mixed[i] = 0.25f * sum;
}
__global__ void k_hc_combine(float *res, const float *blk, const float *inj, int mut) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= 8192) return; int s = i / 2048; float w = mut == 12 ? sigm(inj[s]) : 2.0f * sigm(inj[s]); res[i] = blk[i % 2048] * w + res[i];
}
// ------------------------------------------------------------------ PLE (blk.1), embedding, output
__global__ void k_iq4nl_rows(const uint8_t *raw, size_t rb, int K, int nrows, float *out) {
    int r = blockIdx.x; for (int e = threadIdx.x; e < K; e += blockDim.x) { const uint8_t *b = raw + (size_t)r * rb + (e / 32) * 18; int j = e % 32; float d = h2f(rd16(b));
        int q = j < 16 ? (b[2 + j] & 0x0F) : (b[2 + j - 16] >> 4); out[(size_t)r * K + e] = d * (float)KV_IQ4NL[q]; }
}
__global__ void k_embed(const uint8_t *te, size_t rb, int tok, float *res) {
    for (int e = threadIdx.x; e < 2048; e += blockDim.x) { const uint8_t *b = te + (size_t)tok * rb + (e / 32) * 18; int j = e % 32; float d = h2f(rd16(b));
        int q = j < 16 ? (b[2 + j] & 0x0F) : (b[2 + j - 16] >> 4); float v = d * (float)KV_IQ4NL[q]; for (int s = 0; s < 4; s++) res[s * 2048 + e] = v; }
}
__global__ void k_ple_gate(const float *kn, const float *qn, float *gate, float invsq) {
    int s = threadIdx.x; if (s >= 4) return; double sd = 0; for (int i = 0; i < 2048; i++) sd += (double)(kn[s * 2048 + i] * qn[s * 2048 + i]);
    float sv = (float)sd * invsq; float a = fabsf(sv); a = (a < 1e-6f) ? 1e-6f : a; float mag = sqrtf(a); float sg = sv > 0 ? 1.0f : (sv < 0 ? -1.0f : 0.0f); gate[s] = sigm(sg * mag);
}
__global__ void k_ple_gated(const float *val, const float *gate, float *gated) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < 8192) gated[i] = val[i % 2048] * gate[i / 2048]; }
__global__ void k_ple_conv(const float *normd, float *hist, const uint16_t *wc, float *co, int mut) {
    int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= 8192) return; float pad[10]; for (int r = 0; r < 9; r++) pad[r] = hist[(size_t)r * 8192 + c]; pad[9] = normd[c];
    double sd = 0; for (int k = 0; k < 4; k++) { float w = h2f(wc[(size_t)c * 4 + k]); int row = mut == 13 ? 6 + k : 3 * k; sd += (double)(w * pad[row]); }
    co[c] = silu_s((float)sd); for (int r = 0; r < 9; r++) hist[(size_t)r * 8192 + c] = pad[r + 1];
}
__global__ void k_ple_add(float *hidden, const float *gated, const float *co) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < 8192) hidden[i] = hidden[i] + (gated[i] + co[i]); }
__global__ void k_argmax(const float *x, int n, int *out, int mut) {
    __shared__ float bv[1024]; __shared__ int bi[1024]; float v = -INFINITY; int id = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += 1024) if (x[i] > v || (x[i] == v && i < id)) { v = x[i]; id = i; }
    bv[threadIdx.x] = v; bi[threadIdx.x] = id; __syncthreads();
    for (int s = 512; s > 0; s >>= 1) { if (threadIdx.x < s) { float v2 = bv[threadIdx.x + s]; int i2 = bi[threadIdx.x + s]; if (v2 > bv[threadIdx.x] || (v2 == bv[threadIdx.x] && i2 < bi[threadIdx.x])) { bv[threadIdx.x] = v2; bi[threadIdx.x] = i2; } } __syncthreads(); }
    if (threadIdx.x == 0) out[0] = bi[0] + (mut == 15 ? 1 : 0);
}

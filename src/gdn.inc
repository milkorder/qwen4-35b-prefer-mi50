// gdn.inc - speed step (d), 2026-12-16: GDN (linear attention) recurrence batched over the chunk tokens. Env GDNB=1 (needs BATCH>1); n==1 keeps the per-token path.
// Every kernel is a copy of the per-token one (k_gdn_conv, k_rms2 on q/k heads, k_gdn_bg, k_gdn_delta, k_gdn_gnorm) with the token loop moved inside
// (conv, delta: sequential t loop per channel / per state row, state kept in registers and written back once) or into the grid (norms, gates).
// Same float ops in the same order per token, so results stay bit-identical. Head range: value heads G_H0 .. G_H0+G_NH-1 (default 0..31, all on one card);
// q/k head of value head hd is hd % 16 as in k_gdn_delta. Conv and q/k norms still cover all channels (not split yet).
static int G_GDNB = 0, G_H0 = 0, G_NH = 32, G_RS = 1, G_LDS = 0;   // G_LDS = env GDN_LDS: state rows in LDS (k_gdn_delta_lds), needs GDN_RS >= 2 (default 2)   // G_RS = env GDN_RS: row splits per head in k_gdn_delta_rs (1 = old k_gdn_delta_b)
static float *GB_csil, *GB_qkn, *GB_beta, *GB_gate, *GB_attn;
static size_t gdnb_bytes(int ch) { return (G_GDNB && ch > 1) ? (size_t)ch * (8192 + 4096 + 32 + 32 + 4096) * 4 : 0; }
static void alloc_gdnb(int ch) { size_t c = ch; GB_csil = dal<float>(c * 8192); GB_qkn = dal<float>(c * 4096); GB_beta = dal<float>(c * 32); GB_gate = dal<float>(c * 32); GB_attn = dal<float>(c * 4096); }
__global__ void k_gdn_conv_b(const float *qkvz, int n, float *conv, const float *cw, float *csil, int mut) {
    int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= 8192) return;
    float c0 = conv[c], c1 = conv[8192 + c], c2 = conv[16384 + c];
    for (int t = 0; t < n; t++) {
        float sq[4] = {c0, c1, c2, qkvz[(size_t)t * 12288 + c]}; float s = 0.0f;
        for (int k = 0; k < 4; k++) { int kk = mut == 1 ? 3 - k : k; s = s + sq[k] * cw[(size_t)c * 4 + kk]; }
        csil[(size_t)t * 8192 + c] = silu_s(s); c0 = sq[1]; c1 = sq[2]; c2 = sq[3];
    }
    conv[c] = c0; conv[8192 + c] = c1; conv[16384 + c] = c2;
}
// = k_rms2(x=csil, xs=128, w=null, n=128, haspost=1) on the 32 q+k rows of each token: block b -> token b/32, row b%32
__global__ void k_gdn_qknorm_b(const float *csil, float *qkn, float eps, float post) {
    const int t = blockIdx.x / 32, r = blockIdx.x % 32; const float *xr = csil + (size_t)t * 8192 + (size_t)r * 128; float *yr = qkn + (size_t)t * 4096 + (size_t)r * 128;
    __shared__ float sc;
    if (threadIdx.x == 0) { double s = 0; for (int i = 0; i < 128; i++) s += (double)(xr[i] * xr[i]); float mean = (float)(s / (double)128); sc = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads(); float scale = sc;
    for (int i = threadIdx.x; i < 128; i += blockDim.x) { float v = xr[i] * scale; v *= post; yr[i] = v; }
}
__global__ void k_gdn_bg_b(const float *ba, const float *dtb, const float *ssm_a, float *beta, float *gate, int h0, int nh) {
    const int t = blockIdx.x, i = h0 + threadIdx.x; if (threadIdx.x >= nh || i >= 32) return; const float *b = ba + (size_t)t * 64;
    beta[t * 32 + i] = sigm(b[i]); float sp = softplus_s(b[32 + i] + dtb[i]); gate[t * 32 + i] = sp * ssm_a[i];
}
// row-split version of k_gdn_delta_b: block = head x row-split, blockDim.x = 128/rs threads, thread = one state row j. Same per-row math and order.
__global__ void k_gdn_delta_rs(const float *qkn, const float *csil, const float *beta, const float *gate, int n, float *state, float *attn, float scale, int mut, int h0, int rs) {
    int hd = h0 + blockIdx.x / rs, j = (blockIdx.x % rs) * blockDim.x + threadIdx.x; float *s = state + (size_t)hd * 16384 + (size_t)j * 128;
    float row[128]; for (int i = 0; i < 128; i++) row[i] = s[i];
    for (int t = 0; t < n; t++) {
        const float *qd = qkn + (size_t)t * 4096 + (hd % 16) * 128, *kd = qkn + (size_t)t * 4096 + 2048 + (hd % 16) * 128, *vd = csil + (size_t)t * 8192 + 4096 + hd * 128;
        float bv = beta[t * 32 + hd], eg = mut == 2 ? 1.0f : g_expf(gate[t * 32 + hd]);
        for (int i = 0; i < 128; i++) row[i] = row[i] * eg;
        float d = (vd[j] - vdot_f32(128, row, kd)) * bv;
        for (int i = 0; i < 128; i++) row[i] = fmaf(kd[i], d, row[i]);
        attn[(size_t)t * 4096 + hd * 128 + j] = vdot_f32(128, row, qd) * scale;
    }
    for (int i = 0; i < 128; i++) s[i] = row[i];
}
// LDS version (2026-12-16 session 9): block = head x row-split (rs >= 2), blockDim.x = R = 128/rs threads, thread = one state row j.
// The thread's state row lives in LDS (row stride 129 floats to spread banks) instead of a register array that spilled to scratch;
// the token's k and q head vectors are staged in LDS. Same per-row ops in the same order (row*eg, vdot_f32, fmaf, vdot_f32) -> bit-identical.
// Dynamic LDS = (R*129 + 256) * 4 bytes (rs=2: 33,280 B; rs=4: 17,536 B).
__global__ __launch_bounds__(128) void k_gdn_delta_lds(const float *qkn, const float *csil, const float *beta, const float *gate, int n, float *state, float *attn, float scale, int mut, int h0, int rs) {
    extern __shared__ float sm[]; const int R = blockDim.x; float *K = sm + R * 129, *Q = K + 128;
    const int hd = h0 + blockIdx.x / rs, jl = threadIdx.x, j = (blockIdx.x % rs) * R + jl;
    float *g = state + (size_t)hd * 16384 + (size_t)j * 128; float *r = sm + jl * 129;
    for (int i = 0; i < 128; i++) r[i] = g[i];
    for (int t = 0; t < n; t++) {
        const float *qd = qkn + (size_t)t * 4096 + (hd % 16) * 128, *kd = qkn + (size_t)t * 4096 + 2048 + (hd % 16) * 128, *vd = csil + (size_t)t * 8192 + 4096 + hd * 128;
        for (int i = jl; i < 128; i += R) { K[i] = kd[i]; Q[i] = qd[i]; }
        __syncthreads();
        float bv = beta[t * 32 + hd], eg = mut == 2 ? 1.0f : g_expf(gate[t * 32 + hd]);
        for (int i = 0; i < 128; i++) r[i] = r[i] * eg;
        float d = (vd[j] - vdot_f32(128, r, K)) * bv;
        for (int i = 0; i < 128; i++) r[i] = fmaf(K[i], d, r[i]);
        attn[(size_t)t * 4096 + hd * 128 + j] = vdot_f32(128, r, Q) * scale;
        __syncthreads();
    }
    for (int i = 0; i < 128; i++) g[i] = r[i];
}
__global__ void k_gdn_delta_b(const float *qkn, const float *csil, const float *beta, const float *gate, int n, float *state, float *attn, float scale, int mut, int h0) {
    int hd = h0 + blockIdx.x, j = threadIdx.x; float *s = state + (size_t)hd * 16384 + (size_t)j * 128;
    float row[128]; for (int i = 0; i < 128; i++) row[i] = s[i];
    for (int t = 0; t < n; t++) {
        const float *qd = qkn + (size_t)t * 4096 + (hd % 16) * 128, *kd = qkn + (size_t)t * 4096 + 2048 + (hd % 16) * 128, *vd = csil + (size_t)t * 8192 + 4096 + hd * 128;
        float bv = beta[t * 32 + hd], eg = mut == 2 ? 1.0f : g_expf(gate[t * 32 + hd]);
        for (int i = 0; i < 128; i++) row[i] = row[i] * eg;
        float d = (vd[j] - vdot_f32(128, row, kd)) * bv;
        for (int i = 0; i < 128; i++) row[i] = fmaf(kd[i], d, row[i]);
        attn[(size_t)t * 4096 + hd * 128 + j] = vdot_f32(128, row, qd) * scale;
    }
    for (int i = 0; i < 128; i++) s[i] = row[i];
}
__global__ void k_gdn_gnorm_b(const float *attn, const float *nw, const float *qkvz, float *fo, float eps, int mut, int h0) {
    const int hd = h0 + blockIdx.x; const size_t t = blockIdx.y; attn += t * 4096; qkvz += t * 12288; fo += t * 4096;
    const float *x = attn + hd * 128; __shared__ float sc;
    if (threadIdx.x == 0) { double s = 0; for (int i = 0; i < 128; i++) s += (double)(x[i] * x[i]); float mean = (float)(s / 128.0); sc = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads(); int zh = mut == 3 ? (hd + 1) % 32 : hd;
    for (int j = threadIdx.x; j < 128; j += blockDim.x) { float tt = (x[j] * sc) * nw[j]; fo[hd * 128 + j] = tt * sigm(qkvz[8192 + zh * 128 + j]); }
}
#include "gdnl2.inc"   // session 70
#include "gdnl3.inc"
#include "gdnl4.inc"
#include "gdnl5.inc"   // session 83
#include "gdncb.inc"   // session 93
#include "gdnu.inc"   // session 102
// session 33 (2026-12-16): GDNF1=1 also routes decode (n == 1) through gdn_batched. The old one-token path ran 7 launches per GDN layer
// (k_gdn_conv, 2x k_rms2 q/k, k_copy2d v, k_gdn_bg, k_gdn_delta, k_gdn_gnorm); k_gdn_delta = 32 blocks x 128 threads with the 128-float state
// row in a register array that spills (64 VGPR, 528 B scratch, occupancy 4) and ignored G_H0/G_NH. gdn_batched with n = 1 = 5 launches;
// delta = k_gdn_delta_lds (GDN_LDS=1, GDN_RS=4: 128 blocks x 32 threads, row in LDS, 61 VGPR, 0 scratch). Same per-element ops in the same
// order (conv sum, rms2 q/k norms, beta/gate, row*eg, vdot, fmaf, vdot, gnorm) -> bit-identical; honours G_H0/G_NH.
static int G_GDNF1 = 0;
static void gdn_batched(LState &s, const std::string &p, int n, int il = -1) {
    if (G_GDNF2 == 1 && n == 1) { hipLaunchKernelGGL(k_gdn_pre1, dim3(65), dim3(128), 0, 0, B_qkvz, s.conv, FW(p + "ssm_conv1d.weight"), GB_csil, GB_qkn, 1e-6f / 128.0f, 1.0f / sqrtf(128.0f), B_gba, FW(p + "ssm_dt.bias"), FW(p + "ssm_a"), GB_beta, GB_gate, G_H0, G_NH, G_MUT); pp_lap(PP_G_BG); } else {   // session 53
    if (G_MTP_VSNAP && (n == 3 || n == 4) && il >= 0) {
        for (int t = 0; t < n; t++) {
            hipLaunchKernelGGL(k_gdn_conv, dim3(32), dim3(256), 0, 0, B_qkvz + (size_t)t * 12288, s.conv, FW(p + "ssm_conv1d.weight"), GB_csil + (size_t)t * 8192, G_MUT);
            if (t < n - 1) CK(hipMemcpyAsync(mtp_snap_conv(t, il), s.conv, 3 * 8192 * 4, hipMemcpyDeviceToDevice, G_STR));
        }
    } else
    if (G_GDNCB == 1) hipLaunchKernelGGL(k_gdn_conv_bw, dim3(32), dim3(256), 0, 0, B_qkvz, n, s.conv, FW(p + "ssm_conv1d.weight"), GB_csil, G_MUT); else   // session 93
    hipLaunchKernelGGL(k_gdn_conv_b, dim3(32), dim3(256), 0, 0, B_qkvz, n, s.conv, FW(p + "ssm_conv1d.weight"), GB_csil, G_MUT);
    if (n == 1) pp_lap(PP_G_CONV);   // session 53 sub-laps (PROF only)
    hipLaunchKernelGGL(k_gdn_qknorm_b, dim3(32 * n), dim3(64), 0, 0, GB_csil, GB_qkn, 1e-6f / 128.0f, 1.0f / sqrtf(128.0f));
    if (n == 1) pp_lap(PP_G_QKN);
    if (G_GDNW == 3 && n == 1) { if (!GW_EG) GW_EG = dal<float>(32); hipLaunchKernelGGL(k_gdn_bg_e, dim3(1), dim3(32), 0, 0, B_gba, FW(p + "ssm_dt.bias"), FW(p + "ssm_a"), GB_beta, GB_gate, GW_EG, G_H0, G_NH, G_MUT); } else   // session 53
    hipLaunchKernelGGL(k_gdn_bg_b, dim3(n), dim3(32), 0, 0, B_gba, FW(p + "ssm_dt.bias"), FW(p + "ssm_a"), GB_beta, GB_gate, G_H0, G_NH);
    if (n == 1) pp_lap(PP_G_BG); }   // session 53 (end of GDNF2 else)
    if (G_MTP_VSNAP && n == 3 && il >= 0) {
        hipLaunchKernelGGL((k_gdn_delta_lu_vsnap<3>), dim3(G_NH * 16), dim3(64), 0, 0, GB_qkn, GB_csil, GB_beta, GB_gate, s.ssm, mtp_snap_ssm(0, il), mtp_snap_ssm(1, il), (float *)nullptr, GB_attn, 1.0f / sqrtf(128.0f), G_MUT, G_H0);
    } else if (G_MTP_VSNAP && n == 4 && il >= 0) {
        hipLaunchKernelGGL((k_gdn_delta_lu_vsnap<4>), dim3(G_NH * 16), dim3(64), 0, 0, GB_qkn, GB_csil, GB_beta, GB_gate, s.ssm, mtp_snap_ssm(0, il), mtp_snap_ssm(1, il), mtp_snap_ssm(2, il), GB_attn, 1.0f / sqrtf(128.0f), G_MUT, G_H0);
    } else
    if (G_GDNW == 2 && n == 1) hipLaunchKernelGGL(k_gdn_delta_w2<1>, dim3(G_NH * 16), dim3(256), 0, 0, GB_qkn, GB_csil, GB_beta, GB_gate, (const float *)nullptr, s.ssm, GB_attn, 1.0f / sqrtf(128.0f), G_MUT, G_H0); else   // session 53
    if (G_GDNW == 3 && n == 1) hipLaunchKernelGGL(k_gdn_delta_w2<2>, dim3(G_NH * 16), dim3(256), 0, 0, GB_qkn, GB_csil, GB_beta, GB_gate, (const float *)GW_EG, s.ssm, GB_attn, 1.0f / sqrtf(128.0f), G_MUT, G_H0); else   // session 53
    if (G_GDNW == 1 && n == 1) hipLaunchKernelGGL(k_gdn_delta_w, dim3(G_NH * 16), dim3(256), 0, 0, GB_qkn, GB_csil, GB_beta, GB_gate, s.ssm, GB_attn, 1.0f / sqrtf(128.0f), G_MUT, G_H0); else   // session 52
    if (G_LDS == 5 && n > 1) gdn_l5_launch(n, GB_qkn, GB_csil, GB_beta, GB_gate, s.ssm, GB_attn, 1.0f / sqrtf(128.0f), G_MUT, G_H0, G_NH); else
    if (G_LDS == 4 && n > 1) gdn_l4_launch(n, GB_qkn, GB_csil, GB_beta, GB_gate, s.ssm, GB_attn, 1.0f / sqrtf(128.0f), G_MUT, G_H0, G_NH); else   // session 83 (prefill only)
    if (G_LDS == 3 && n > 1) hipLaunchKernelGGL(k_gdn_delta_l3, dim3(G_NH * 16), dim3(256), 0, 0, GB_qkn, GB_csil, GB_beta, GB_gate, n, s.ssm, GB_attn, 1.0f / sqrtf(128.0f), G_MUT, G_H0); else   // session 71 (prefill only; n == 1 falls to k_gdn_delta_lds below)
    if (G_GDNU == 1 && n == 1 && G_LDS && G_RS == 4 && !((uintptr_t)s.ssm & 15)) hipLaunchKernelGGL(k_gdn_delta_lu, dim3(G_NH * 4), dim3(32), 0, 0, GB_qkn, GB_csil, GB_beta, GB_gate, n, s.ssm, GB_attn, 1.0f / sqrtf(128.0f), G_MUT, G_H0); else   // session 102
    if (G_LDS == 2 && G_RS == 4) hipLaunchKernelGGL(k_gdn_delta_lds2, dim3(G_NH * 4), dim3(32), (size_t)(32 * 129 + 512) * 4, 0, GB_qkn, GB_csil, GB_beta, GB_gate, n, s.ssm, GB_attn, 1.0f / sqrtf(128.0f), G_MUT, G_H0); else   // session 70
    if (G_LDS) { const int rs = (G_RS >= 2 && G_RS <= 64 && 128 % G_RS == 0) ? G_RS : 2, R = 128 / rs;
        hipLaunchKernelGGL(k_gdn_delta_lds, dim3(G_NH * rs), dim3(R), (size_t)(R * 129 + 256) * 4, 0, GB_qkn, GB_csil, GB_beta, GB_gate, n, s.ssm, GB_attn, 1.0f / sqrtf(128.0f), G_MUT, G_H0, rs); }
    else
    if (G_RS > 1 && 128 % G_RS == 0 && G_RS <= 128) hipLaunchKernelGGL(k_gdn_delta_rs, dim3(G_NH * G_RS), dim3(128 / G_RS), 0, 0, GB_qkn, GB_csil, GB_beta, GB_gate, n, s.ssm, GB_attn, 1.0f / sqrtf(128.0f), G_MUT, G_H0, G_RS);
    else
    hipLaunchKernelGGL(k_gdn_delta_b, dim3(G_NH), dim3(128), 0, 0, GB_qkn, GB_csil, GB_beta, GB_gate, n, s.ssm, GB_attn, 1.0f / sqrtf(128.0f), G_MUT, G_H0);
    if (n == 1) pp_lap(PP_G_DELTA);
    if (G_MOUTF == 2 && n > 1 && G_H0 == 0 && G_NH == 32 && getW(p + "ssm_out.weight").t->type == 8 && !G_NOMM) { hipLaunchKernelGGL(k_gdn_gnorm_bq, dim3(G_NH, n), dim3(128), 0, 0, GB_attn, FW(p + "ssm_norm.weight"), B_qkvz, BA_D0, BA_Q, 1e-6f, G_MUT, G_H0); BA_PREQ = B_gfo; } else
    hipLaunchKernelGGL(k_gdn_gnorm_b, dim3(G_NH, n), dim3(128), 0, 0, GB_attn, FW(p + "ssm_norm.weight"), B_qkvz, B_gfo, 1e-6f, G_MUT, G_H0);
    CK(hipGetLastError());
}

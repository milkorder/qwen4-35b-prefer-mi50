// gdnw.inc - speed session 52 (2026-12-17): decode (n == 1) GDN delta-rule recurrence, env GDNW=1.
// Before (GDNF1=1, GDN_LDS=1, GDN_RS=4): k_gdn_delta_lds = 128 blocks x 32 threads (64 half-waves on 240 SIMDs), one thread per state row:
// it copies its 128-float row global -> LDS with 128 scalar loads at a 512-byte stride between threads, then runs row*eg, vdot_f32, fmaf,
// vdot_f32 serially over 128 elements from LDS, then copies the row back. 61 VGPR, occupancy 4, 2 barriers per token.
// vdot_f32 (kern_l.inc, ggml order) = 32 accumulators s[c] (c = j*8 + l), accumulator c is the fmaf chain over elements c, c+32, c+64, c+96
// in that order, then s[0][l] += s[2][l]; s[1][l] += s[3][l] (c += c+16 for c < 16), s[0][l] += s[1][l] (c += c+8 for c < 8),
// t0[j] = s0[j] + s0[4+j] (c < 4), result (t0[0] + t0[1]) + (t0[2] + t0[3]).
// k_gdn_delta_w: 32 lanes per state row, lane c holds row elements c, c+32, c+64, c+96 in registers (coalesced 128-byte loads/stores).
// row*eg elementwise; lane c's accumulator = the same 4-step fmaf chain; the tree is done with __shfl in exactly the order above
// (same operands per add; float add is commutative), every lane gets the same dot; d = (v[j] - dot) * beta; row = fmaf(k, d, row)
// elementwise; output dot the same way, * scale. Same per-row ops in the same order -> bit-identical. Block = 256 threads = 8 rows,
// 16 blocks per value head, heads G_H0 .. G_H0 + G_NH - 1 (q/k head = hd % 16 as before). Decode only (n == 1).
static int G_GDNW = 0;
__device__ __forceinline__ float gdnw_red(float s, int base, int c) {
    const float a = s + __shfl(s, base + ((c + 16) & 31));   // valid on c < 16: s[0][l] += s[2][l], s[1][l] += s[3][l]
    const float b = a + __shfl(a, base + ((c + 8) & 31));    // valid on c < 8:  s[0][l] += s[1][l]
    const float t = b + __shfl(b, base + ((c + 4) & 31));    // valid on c < 4:  t0[j] = s0[j] + s0[4 + j]
    const float T0 = __shfl(t, base), T1 = __shfl(t, base + 1), T2 = __shfl(t, base + 2), T3 = __shfl(t, base + 3);
    return (T0 + T1) + (T2 + T3);
}
__global__ __launch_bounds__(256) void k_gdn_delta_w(const float *qkn, const float *csil, const float *beta, const float *gate, float *state, float *attn, float scale, int mut, int h0) {
    const int lane = threadIdx.x & 63, base = lane & 32, c = lane & 31;
    const int hd = h0 + blockIdx.x / 16, j = (blockIdx.x % 16) * 8 + (threadIdx.x >> 5);
    float *g = state + (size_t)hd * 16384 + (size_t)j * 128;
    const float *qd = qkn + (hd % 16) * 128, *kd = qkn + 2048 + (hd % 16) * 128, *vd = csil + 4096 + hd * 128;
    float r0 = g[c], r1 = g[c + 32], r2 = g[c + 64], r3 = g[c + 96];
    const float k0 = kd[c], k1 = kd[c + 32], k2 = kd[c + 64], k3 = kd[c + 96];
    const float q0 = qd[c], q1 = qd[c + 32], q2 = qd[c + 64], q3 = qd[c + 96];
    const float bv = beta[hd], eg = mut == 2 ? 1.0f : g_expf(gate[hd]);
    r0 = r0 * eg; r1 = r1 * eg; r2 = r2 * eg; r3 = r3 * eg;
    float s = 0.f; s = fmaf(r0, k0, s); s = fmaf(r1, k1, s); s = fmaf(r2, k2, s); s = fmaf(r3, k3, s);
    const float d = (vd[j] - gdnw_red(s, base, c)) * bv;
    r0 = fmaf(k0, d, r0); r1 = fmaf(k1, d, r1); r2 = fmaf(k2, d, r2); r3 = fmaf(k3, d, r3);
    float o = 0.f; o = fmaf(r0, q0, o); o = fmaf(r1, q1, o); o = fmaf(r2, q2, o); o = fmaf(r3, q3, o);
    const float out = gdnw_red(o, base, c) * scale;
    if (c == 0) attn[hd * 128 + j] = out;
    g[c] = r0; g[c + 32] = r1; g[c + 64] = r2; g[c + 96] = r3;
}

// session 53 (2026-12-17): GDNW=2 / GDNW=3 variants of k_gdn_delta_w for the head-gate exp (g_expf is __noinline__ glibc-exact double math):
//  GDNW=2: lane 0 of each wave calls g_expf(gate[hd]) and the value is broadcast with __shfl (same value; one call per wave still runs once per wave).
//  GDNW=3: k_gdn_bg_e (decode bg kernel) also writes eg[i] = mut == 2 ? 1 : g_expf(gate[i]) from the same float it stores in gate[i];
//          the delta kernel reads eg[hd] (32 g_expf calls per layer instead of one per wave). Same float in, same function -> same eg.
template <int EGM>
__global__ __launch_bounds__(256) void k_gdn_delta_w2(const float *qkn, const float *csil, const float *beta, const float *gate, const float *egb, float *state, float *attn, float scale, int mut, int h0) {
    const int lane = threadIdx.x & 63, base = lane & 32, c = lane & 31;
    const int hd = h0 + blockIdx.x / 16, j = (blockIdx.x % 16) * 8 + (threadIdx.x >> 5);
    float *g = state + (size_t)hd * 16384 + (size_t)j * 128;
    const float *qd = qkn + (hd % 16) * 128, *kd = qkn + 2048 + (hd % 16) * 128, *vd = csil + 4096 + hd * 128;
    float r0 = g[c], r1 = g[c + 32], r2 = g[c + 64], r3 = g[c + 96];
    const float k0 = kd[c], k1 = kd[c + 32], k2 = kd[c + 64], k3 = kd[c + 96];
    const float q0 = qd[c], q1 = qd[c + 32], q2 = qd[c + 64], q3 = qd[c + 96];
    const float bv = beta[hd];
    float eg;
    if (EGM == 1) { float e0 = 0.f; if (lane == 0) e0 = mut == 2 ? 1.0f : g_expf(gate[hd]); eg = __shfl(e0, 0); }
    else eg = egb[hd];
    r0 = r0 * eg; r1 = r1 * eg; r2 = r2 * eg; r3 = r3 * eg;
    float s = 0.f; s = fmaf(r0, k0, s); s = fmaf(r1, k1, s); s = fmaf(r2, k2, s); s = fmaf(r3, k3, s);
    const float d = (vd[j] - gdnw_red(s, base, c)) * bv;
    r0 = fmaf(k0, d, r0); r1 = fmaf(k1, d, r1); r2 = fmaf(k2, d, r2); r3 = fmaf(k3, d, r3);
    float o = 0.f; o = fmaf(r0, q0, o); o = fmaf(r1, q1, o); o = fmaf(r2, q2, o); o = fmaf(r3, q3, o);
    const float out = gdnw_red(o, base, c) * scale;
    if (c == 0) attn[hd * 128 + j] = out;
    g[c] = r0; g[c + 32] = r1; g[c + 64] = r2; g[c + 96] = r3;
}
// = k_gdn_bg_b (n == 1) + eg; same expressions for beta and gate
__global__ void k_gdn_bg_e(const float *ba, const float *dtb, const float *ssm_a, float *beta, float *gate, float *eg, int h0, int nh, int mut) {
    const int i = h0 + threadIdx.x; if (threadIdx.x >= nh || i >= 32) return; const float *b = ba;
    beta[i] = sigm(b[i]); float sp = softplus_s(b[32 + i] + dtb[i]); const float gv = sp * ssm_a[i]; gate[i] = gv; eg[i] = mut == 2 ? 1.0f : g_expf(gv);
}
static float *GW_EG = nullptr;

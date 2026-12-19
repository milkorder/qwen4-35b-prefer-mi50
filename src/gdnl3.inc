// gdnl3.inc - speed session 71 (2026-12-17): PREFILL (n > 1) GDN delta recurrence with the state row in registers, env GDN_LDS=3.
// k_gdn_delta_lds (GDN_LDS=1): one thread per 128-float state row in LDS, 4 serial 128-element loops per token, 4,096 threads total.
// k_gdn_delta_l3: 32 lanes per row (2 rows per wave, 8 rows per 256-thread block, 16 blocks per head); lane c keeps row[c], row[c+32],
// row[c+64], row[c+96] in 4 VGPRs for the whole token chunk. vdot_f32 (ggml 4x8 order) keeps 32 running sums indexed by element % 32 and
// chains them over i = 0, 32, 64, 96 starting from 0.f: lane c's fmaf(r_k, K[c + 32k], acc) chain IS running sum c. The fixed tail
// (s0 += s2, s1 += s3 -> a[c] + a[c+16]; s0 += s1 -> + a[c+8]; t0[j] = a[j] + a[j+4]; (t0+t1) + (t2+t3)) is done with xor shuffles
// 16, 8, 4, 1, 2 inside each 32-lane half (float add is commutative, association unchanged). row*eg, d = (v - dot) * beta,
// fmaf(K, d, row), dot(row, Q) * scale: same operands and order -> bit-identical. Next token's K/Q/v/beta/gate are prefetched into registers.
// n == 1 (decode) keeps k_gdn_delta_lds. Honours G_H0 / G_NH (h0 + blockIdx.x / 16).
static __device__ __forceinline__ float gdn_l3_red(float a) {
    a = a + __shfl_xor(a, 16, 32); a = a + __shfl_xor(a, 8, 32); a = a + __shfl_xor(a, 4, 32); a = a + __shfl_xor(a, 1, 32); a = a + __shfl_xor(a, 2, 32);
    return a;
}
__global__ __launch_bounds__(256) void k_gdn_delta_l3(const float *qkn, const float *csil, const float *beta, const float *gate, int n, float *state, float *attn, float scale, int mut, int h0) {
    const int hd = h0 + blockIdx.x / 16, c = threadIdx.x & 31, j = (blockIdx.x % 16) * 8 + (threadIdx.x >> 5), hq = (hd % 16) * 128;
    float *g = state + (size_t)hd * 16384 + (size_t)j * 128;
    float r0 = g[c], r1 = g[c + 32], r2 = g[c + 64], r3 = g[c + 96];
    float k0 = 0, k1 = 0, k2 = 0, k3 = 0, q0 = 0, q1 = 0, q2 = 0, q3 = 0, pv = 0, pb = 0, pg = 0;
    if (n > 0) { const float *kd = qkn + 2048 + hq, *qd = qkn + hq;
        k0 = kd[c]; k1 = kd[c + 32]; k2 = kd[c + 64]; k3 = kd[c + 96]; q0 = qd[c]; q1 = qd[c + 32]; q2 = qd[c + 64]; q3 = qd[c + 96];
        pv = csil[4096 + hd * 128 + j]; pb = beta[hd]; pg = gate[hd]; }
    for (int t = 0; t < n; t++) {
        const float K0 = k0, K1 = k1, K2 = k2, K3 = k3, Q0 = q0, Q1 = q1, Q2 = q2, Q3 = q3, vv = pv, bv = pb, gt = pg;
        if (t + 1 < n) { const float *kd = qkn + (size_t)(t + 1) * 4096 + 2048 + hq, *qd = qkn + (size_t)(t + 1) * 4096 + hq;
            k0 = kd[c]; k1 = kd[c + 32]; k2 = kd[c + 64]; k3 = kd[c + 96]; q0 = qd[c]; q1 = qd[c + 32]; q2 = qd[c + 64]; q3 = qd[c + 96];
            pv = csil[(size_t)(t + 1) * 8192 + 4096 + hd * 128 + j]; pb = beta[(t + 1) * 32 + hd]; pg = gate[(t + 1) * 32 + hd]; }
        const float eg = mut == 2 ? 1.0f : g_expf(gt);
        r0 = r0 * eg; r1 = r1 * eg; r2 = r2 * eg; r3 = r3 * eg;
        float a = fmaf(r0, K0, 0.f); a = fmaf(r1, K1, a); a = fmaf(r2, K2, a); a = fmaf(r3, K3, a);
        a = gdn_l3_red(a);
        const float d = (vv - a) * bv;
        r0 = fmaf(K0, d, r0); r1 = fmaf(K1, d, r1); r2 = fmaf(K2, d, r2); r3 = fmaf(K3, d, r3);
        float o = fmaf(r0, Q0, 0.f); o = fmaf(r1, Q1, o); o = fmaf(r2, Q2, o); o = fmaf(r3, Q3, o);
        o = gdn_l3_red(o);
        if (c == 0) attn[(size_t)t * 4096 + hd * 128 + j] = o * scale;
    }
    g[c] = r0; g[c + 32] = r1; g[c + 64] = r2; g[c + 96] = r3;
}

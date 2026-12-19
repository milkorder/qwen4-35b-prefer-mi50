// gdnl4.inc - speed session 83 (2026-12-17): PREFILL (n > 1) GDN delta recurrence, 16 lanes per state row, env GDN_LDS=4.
// Audit of k_gdn_delta_l3 (GDN_LDS=3): 32 lanes per row, 2048 waves per layer-chunk, 47 VGPR -> 5 waves/SIMD -> only 300 of its 512
// 256-thread blocks fit on 60 CUs at once, and every block walks the whole token chunk serially, so the launch runs in two rounds
// (300 blocks, then 212). Per token per wave: 1 g_expf call (s_swappc), 10 dependent ds_bpermute shuffles each followed by a wait,
// 11 global loads, 52 VALU / 55 SALU.
// k_gdn_delta_l4: 16 lanes per row (4 rows per wave, 16 rows per block, 8 blocks per head -> 256 blocks / 1024 waves). Lane c keeps row elements
// c + 16m (m = 0..7). vdot_f32's running sum c (elements c, c+32, c+64, c+96) and running sum c+16 (c+16, c+48, c+80, c+112) are both kept
// by lane c with the same fmaf chains from 0.f; the l3 tail's first step a[c] + a[c+16] (xor 16) becomes the in-lane add sA + sB, then the
// same xor 8, 4, 1, 2 shuffles inside the 16 lanes. row * eg, d = (v - dot) * beta, fmaf(K, d, row), dot(row, Q) * scale unchanged ->
// bit-identical. Next token's K / v / beta / gate are prefetched; this token's Q is loaded at the start of the token (used only at its end).
// The head-gate exp is taken out of the loop: k_gdn_eg computes eg = (mut == 2 ? 1.0f : g_expf(gate)) once per (token, head) into GL4_eg
// (same function, same float in -> same eg); without this the g_expf call (__noinline__) forced 11 VGPR spills at the 48-VGPR cap.
// __launch_bounds__(256, 5) so all 256 blocks are resident in one round. Honours G_H0 / G_NH (h0 + blockIdx.x / 8). n == 1 keeps k_gdn_delta_lds.
static float *GL4_eg = nullptr; static int GL4_cap = 0;
__global__ void k_gdn_eg(const float *gate, float *eg, int cnt, int mut) { const int i = blockIdx.x * 256 + threadIdx.x; if (i < cnt) eg[i] = mut == 2 ? 1.0f : g_expf(gate[i]); }
static __device__ __forceinline__ float gdn_l4_red(float a) {
    a = a + __shfl_xor(a, 8, 16); a = a + __shfl_xor(a, 4, 16); a = a + __shfl_xor(a, 1, 16); a = a + __shfl_xor(a, 2, 16);
    return a;
}
__global__ __launch_bounds__(256, 5) void k_gdn_delta_l4(const float *qkn, const float *csil, const float *beta, const float *egv, int n, float *state, float *attn, float scale, int mut, int h0) {
    const int hd = h0 + blockIdx.x / 8, c = threadIdx.x & 15, j = (blockIdx.x % 8) * 16 + (threadIdx.x >> 4), hq = (hd % 16) * 128;
    float r[8], k[8];
    { const float *g = state + (size_t)hd * 16384 + (size_t)j * 128;
#pragma unroll
      for (int m = 0; m < 8; m++) { r[m] = g[c + 16 * m]; k[m] = 0.0f; } }
    int ia = hd * 128 + j;                                // attn index, advanced by 4096 per token
    float pv = 0, pb = 0, pg = 0;
    int iq = hq + c, iv = 4096 + hd * 128 + j;            // this token's Q index (+ 2048: K) and v index, advanced by 4096 / 8192 per token
    if (n > 0) {
#pragma unroll
        for (int m = 0; m < 8; m++) k[m] = qkn[iq + 2048 + 16 * m];
        pv = csil[iv]; pb = beta[hd]; pg = egv[hd]; }
    for (int t = 0; t < n; t++) {
        float K[8], Q[8]; const float vv = pv, bv = pb, eg = pg;
#pragma unroll
        for (int m = 0; m < 8; m++) { K[m] = k[m]; Q[m] = qkn[iq + 16 * m]; }
        iq += 4096; iv += 8192;
        if (t + 1 < n) { const int ib = (t + 1) * 32 + hd;
#pragma unroll
            for (int m = 0; m < 8; m++) k[m] = qkn[iq + 2048 + 16 * m];
            pv = csil[iv]; pb = beta[ib]; pg = egv[ib]; }
#pragma unroll
        for (int m = 0; m < 8; m++) r[m] = r[m] * eg;
        float sa = fmaf(r[0], K[0], 0.f); sa = fmaf(r[2], K[2], sa); sa = fmaf(r[4], K[4], sa); sa = fmaf(r[6], K[6], sa);   // running sum c
        float sb = fmaf(r[1], K[1], 0.f); sb = fmaf(r[3], K[3], sb); sb = fmaf(r[5], K[5], sb); sb = fmaf(r[7], K[7], sb);   // running sum c + 16
        const float a = gdn_l4_red(sa + sb);
        const float d = (vv - a) * bv;
#pragma unroll
        for (int m = 0; m < 8; m++) r[m] = fmaf(K[m], d, r[m]);
        float oa = fmaf(r[0], Q[0], 0.f); oa = fmaf(r[2], Q[2], oa); oa = fmaf(r[4], Q[4], oa); oa = fmaf(r[6], Q[6], oa);
        float ob = fmaf(r[1], Q[1], 0.f); ob = fmaf(r[3], Q[3], ob); ob = fmaf(r[5], Q[5], ob); ob = fmaf(r[7], Q[7], ob);
        const float o = gdn_l4_red(oa + ob);
        if (c == 0) attn[ia] = o * scale;
        ia += 4096;
    }
    { const int hd2 = h0 + blockIdx.x / 8, j2 = (blockIdx.x % 8) * 16 + (threadIdx.x >> 4);
      float *g = state + (size_t)hd2 * 16384 + (size_t)j2 * 128 + (threadIdx.x & 15);
#pragma unroll
      for (int m = 0; m < 8; m++) g[16 * m] = r[m]; }
}
static void gdn_l4_launch(int n, const float *qkn, const float *csil, const float *beta, const float *gate, float *state, float *attn, float scale, int mut, int h0, int nh) {
    if (n * 32 > GL4_cap) { GL4_cap = n * 32; GL4_eg = dal<float>((size_t)GL4_cap); }
    hipLaunchKernelGGL(k_gdn_eg, dim3((n * 32 + 255) / 256), dim3(256), 0, 0, gate, GL4_eg, n * 32, mut);
    hipLaunchKernelGGL(k_gdn_delta_l4, dim3(nh * 8), dim3(256), 0, 0, qkn, csil, beta, GL4_eg, n, state, attn, scale, mut, h0);
}

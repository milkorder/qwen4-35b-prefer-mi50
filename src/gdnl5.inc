// gdnl5.inc - speed session 120 (2026-12-17): PREFILL (n > 1) GDN delta recurrence, env GDN_LDS=5.
// k_gdn_delta_l5 = k_gdn_delta_l4 (gdnl4.inc, S83) with 8-token LDS staging of Q, K, V, beta, eg:
//  - In l4, all 16 rows in a block redundantly loaded identical Q[0..7], K[0..7], beta, eg from global memory
//    (19 global_load_dword/token/thread -> 152 global loads per 8 tokens) and spilled 2 VGPRs keeping k[8] prefetched.
//  - In l5, every 8 tokens all 256 threads cooperatively stage Q[8][128]+K[8][128] via just 2 coalesced float4 loads/thread,
//    V[8][16] via 1 coalesced float load on tid<128, and beta[8]/eg[8] on tid<8 (total LDS = 8,768 B -> 7 blocks/CU).
//  - Inner 8-token loop has ZERO global loads (100% LDS broadcast reads), freeing k[8] VGPRs -> 0 spills and higher occupancy.
//  - Exact same lane-to-element mapping (c + 16*m), fmaf chains, gdn_l4_red xor shuffles, and G_H0/G_NH -> bit-identical.
__global__ __launch_bounds__(256, 5) void k_gdn_delta_l5(
        const float *__restrict__ qkn, const float *__restrict__ csil,
        const float *__restrict__ beta, const float *__restrict__ egv,
        int n, float *__restrict__ state, float *__restrict__ attn,
        float scale, int mut, int h0) {
    const int tid = threadIdx.x;
    const int hd = h0 + blockIdx.x / 8;
    const int j0 = (blockIdx.x % 8) * 16;
    const int jr = tid >> 4;
    const int c = tid & 15;
    const int j = j0 + jr;
    const int hq = (hd % 16) * 128;

    __shared__ float QKS[8][256];
    __shared__ float VS[8][16];
    __shared__ float BS[8];
    __shared__ float EGS[8];

    float r[8];
    {
        const float *g = state + (size_t)hd * 16384 + (size_t)j * 128;
#pragma unroll
        for (int m = 0; m < 8; m++) r[m] = g[c + 16 * m];
    }

    int ia = hd * 128 + j;
    for (int t0 = 0; t0 < n; t0 += 8) {
        const int tn = (n - t0 < 8) ? (n - t0) : 8;
        // Stage 8 tokens of Q (128 floats) and K (128 floats) = 512 float4s across 256 threads (2 float4/thread)
#pragma unroll
        for (int pass = 0; pass < 2; pass++) {
            const int idx = pass * 256 + tid;
            const int tt = idx >> 6;
            const int kh = (idx >> 5) & 1;
            const int f4 = (idx & 31) * 4;
            if (tt < tn) {
                const float4 v4 = *(const float4 *)(qkn + (size_t)(t0 + tt) * 4096 + hq + kh * 2048 + f4);
                *(float4 *)(&QKS[tt][kh * 128 + f4]) = v4;
            }
        }
        if (tid < 128) {
            const int tt = tid >> 4;
            const int rr = tid & 15;
            if (tt < tn) VS[tt][rr] = csil[(size_t)(t0 + tt) * 8192 + 4096 + hd * 128 + j0 + rr];
        }
        if (tid < 8 && tid < tn) {
            const int ib = (t0 + tid) * 32 + hd;
            BS[tid] = beta[ib];
            EGS[tid] = egv[ib];
        }
        __syncthreads();

        for (int tt = 0; tt < tn; tt++) {
            const float vv = VS[tt][jr];
            const float bv = BS[tt];
            const float eg = EGS[tt];
            float K[8];
#pragma unroll
            for (int m = 0; m < 8; m++) {
                r[m] = r[m] * eg;
                K[m] = QKS[tt][128 + c + 16 * m];
            }
            float sa = fmaf(r[0], K[0], 0.f); sa = fmaf(r[2], K[2], sa); sa = fmaf(r[4], K[4], sa); sa = fmaf(r[6], K[6], sa);
            float sb = fmaf(r[1], K[1], 0.f); sb = fmaf(r[3], K[3], sb); sb = fmaf(r[5], K[5], sb); sb = fmaf(r[7], K[7], sb);
            const float a = gdn_l4_red(sa + sb);
            const float d = (vv - a) * bv;
            float Q[8];
#pragma unroll
            for (int m = 0; m < 8; m++) {
                r[m] = fmaf(K[m], d, r[m]);
                Q[m] = QKS[tt][c + 16 * m];
            }
            float oa = fmaf(r[0], Q[0], 0.f); oa = fmaf(r[2], Q[2], oa); oa = fmaf(r[4], Q[4], oa); oa = fmaf(r[6], Q[6], oa);
            float ob = fmaf(r[1], Q[1], 0.f); ob = fmaf(r[3], Q[3], ob); ob = fmaf(r[5], Q[5], ob); ob = fmaf(r[7], Q[7], ob);
            const float o = gdn_l4_red(oa + ob);
            if (c == 0) attn[ia] = o * scale;
            ia += 4096;
        }
        __syncthreads();
    }

    {
        float *g = state + (size_t)hd * 16384 + (size_t)j * 128 + c;
#pragma unroll
        for (int m = 0; m < 8; m++) g[16 * m] = r[m];
    }
}

static void gdn_l5_launch(int n, const float *qkn, const float *csil, const float *beta, const float *gate, float *state, float *attn, float scale, int mut, int h0, int nh) {
    if (n * 32 > GL4_cap) { GL4_cap = n * 32; GL4_eg = dal<float>((size_t)GL4_cap); }
    hipLaunchKernelGGL(k_gdn_eg, dim3((n * 32 + 255) / 256), dim3(256), 0, 0, gate, GL4_eg, n * 32, mut);
    hipLaunchKernelGGL(k_gdn_delta_l5, dim3(nh * 8), dim3(256), 0, 0, qkn, csil, beta, GL4_eg, n, state, attn, scale, mut, h0);
}

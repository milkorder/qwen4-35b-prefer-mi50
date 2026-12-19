// gdnl2.inc - speed session 70 (2026-12-17): prefill GDN recurrence with next-token prefetch, env GDN_LDS=2 (needs GDN_RS=4, R = 32).
// k_gdn_delta_lds (GDN_LDS=1) per token: stage K/Q (4 loads per thread, each followed by a full wait), barrier, load beta + gate, g_expf,
// load v[j], math, store attn + wait for the store, barrier -> ~6 serial global-memory round trips per token, the math itself is short.
// k_gdn_delta_lds2: the NEXT token's 4 K + 4 Q floats, v[j], beta and gate are loaded into registers at the start of the current token,
// written into the other half of a double-buffered K/Q LDS area after the current token's math, then ONE barrier per token.
// The state row r[] and every per-element op (row*eg, vdot_f32(r, K), fmaf(K, d, r), vdot_f32(r, Q) * scale) are unchanged in operands and
// order; eg is the same g_expf(gate) (or 1.0f for mut 2) -> bit-identical.
static __device__ __forceinline__ void gdn_l2_sync() {   // barrier that orders LDS only (does not wait for the attn global stores)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__global__ __launch_bounds__(32) void k_gdn_delta_lds2(const float *qkn, const float *csil, const float *beta, const float *gate, int n, float *state, float *attn, float scale, int mut, int h0) {
    extern __shared__ float sm[]; float *KQ = sm + 32 * 129;   // 2 x (K[128], Q[128])
    const int hd = h0 + blockIdx.x / 4, jl = threadIdx.x, j = (blockIdx.x % 4) * 32 + jl, hq = (hd % 16) * 128;
    float *g = state + (size_t)hd * 16384 + (size_t)j * 128; float *r = sm + jl * 129;
    for (int i = 0; i < 128; i++) r[i] = g[i];
    float pk[4], pq[4], pv = 0.0f, pb = 0.0f, pg = 0.0f;
    if (n > 0) {
#pragma unroll
        for (int c = 0; c < 4; c++) { pk[c] = qkn[2048 + hq + jl + 32 * c]; pq[c] = qkn[hq + jl + 32 * c]; }
        pv = csil[4096 + hd * 128 + j]; pb = beta[hd]; pg = gate[hd];
#pragma unroll
        for (int c = 0; c < 4; c++) { KQ[jl + 32 * c] = pk[c]; KQ[128 + jl + 32 * c] = pq[c]; }
    }
    float eg = mut == 2 ? 1.0f : g_expf(pg);
    __syncthreads();
    for (int t = 0; t < n; t++) {
        const float vcur = pv, bv = pb;
        if (t + 1 < n) { const size_t o = (size_t)(t + 1) * 4096;
#pragma unroll
            for (int c = 0; c < 4; c++) { pk[c] = qkn[o + 2048 + hq + jl + 32 * c]; pq[c] = qkn[o + hq + jl + 32 * c]; }
            pv = csil[(size_t)(t + 1) * 8192 + 4096 + hd * 128 + j]; pb = beta[(t + 1) * 32 + hd]; pg = gate[(t + 1) * 32 + hd]; }
        const float *K = KQ + (t & 1) * 256, *Q = K + 128;
        for (int i = 0; i < 128; i++) r[i] = r[i] * eg;
        float d = (vcur - vdot_f32(128, r, K)) * bv;
        for (int i = 0; i < 128; i++) r[i] = fmaf(K[i], d, r[i]);
        attn[(size_t)t * 4096 + hd * 128 + j] = vdot_f32(128, r, Q) * scale;
        if (t + 1 < n) { float *Kn = KQ + ((t + 1) & 1) * 256;
#pragma unroll
            for (int c = 0; c < 4; c++) { Kn[jl + 32 * c] = pk[c]; Kn[128 + jl + 32 * c] = pq[c]; }
            eg = mut == 2 ? 1.0f : g_expf(pg); }
        gdn_l2_sync();
    }
    for (int i = 0; i < 128; i++) g[i] = r[i];
}

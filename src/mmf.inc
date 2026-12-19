// mmf.inc - 2026-12-16 session 17: remove per-token launch loops left in the batched (prefill) expert / shared-expert paths. Env MMF=1, n > 1 only.
// Found by reading the code: in a 512-token chunk, experts_grouped launched k_swiglu and k_moe_sum once PER TOKEN (2 x 512 launches per layer),
// and glin_b fell back to one k_mv_f launch PER TOKEN for the F32 N == 1 shared-expert gate (ffn_gate_inp_shexp, 2048 -> 1), because k_mm_f32
// only covers N != 1. At 4k that is about 3 x 4,096 x 40 = ~490k tiny launches.
// New: one launch per layer-chunk for each (grid gets a token dimension). Each token runs exactly the same code and float order as before
// (k_swiglu_b = k_swiglu per token; k_moe_sum_b = k_moe_sum; k_mv_f1_b = k_mv_f's N == 1 F32 branch), so results stay bit-identical.
static int G_MMF = 0;
__global__ void k_moe_sum_b(const float *dn, const float *wn, float *moe) {
    const size_t t = blockIdx.y; int j = blockIdx.x * blockDim.x + threadIdx.x; if (j >= 2048) return;
    dn += t * 16384; wn += t * 8; moe += t * 2048;
    float a = dn[j] * wn[0]; for (int k = 1; k < 8; k++) a = a + dn[k * 2048 + j] * wn[k]; moe[j] = a;
}
__global__ void k_mv_f1_b(const uint8_t *W, int K, const float *X, float *Y) {   // F32 weight with N == 1; one block per token
    const int t = blockIdx.x, tid = threadIdx.x; __shared__ float S[32];
    const float *wf = (const float *)W; const float *x = X + (size_t)t * K;
    if (tid < 32) { int j = tid >> 3, l = tid & 7; float a = 0; for (int i = 0; i < K; i += 32) a = fmaf(wf[i + j * 8 + l], x[i + j * 8 + l], a); S[tid] = a; }
    __syncthreads();
    if (tid == 0) { float s0[8]; for (int l = 0; l < 8; l++) { float a0 = S[l] + S[16 + l], a1 = S[8 + l] + S[24 + l]; s0[l] = a0 + a1; }
        float t0[4]; for (int j = 0; j < 4; j++) t0[j] = s0[j] + s0[4 + j]; Y[t] = (t0[0] + t0[1]) + (t0[2] + t0[3]); }
}
__global__ void k_swiglu_mb(const float *g, const float *u, float *y, int n, int mut) {   // = k_swiglu_b (shb.inc is included after grp.inc)
    const size_t t = blockIdx.y; int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { size_t o = t * n + i; y[o] = mut == 9 ? silu_s(u[o]) * g[o] : silu_s(g[o]) * u[o]; }
}

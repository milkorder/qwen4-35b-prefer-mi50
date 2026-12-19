// shb.inc - 2026-12-16 session 11: shared-expert tail batched over the chunk tokens. Env SHB=1 (needs BATCH>1); n==1 keeps the per-token launches.
// The four shared-expert projections were already batched (glin_b); the remaining per-token launches were k_swiglu, k_ffn_out and k_hc_combine.
// Batched copies move the token into the grid; same elementwise ops -> bit-identical. k_ffn_out wrote the single-token scratch ffo, so the batched
// version writes a per-token buffer SHB_ffo (n x 2048).
static int G_SHB = 0; static float *SHB_ffo;
static size_t shb_bytes(int ch) { return (G_SHB && ch > 1) ? (size_t)ch * 2048 * 4 : 0; }
static void alloc_shb(int ch) { SHB_ffo = dal<float>((size_t)ch * 2048); }
__global__ void k_swiglu_b(const float *g, const float *u, float *y, int n, int mut) {   // n = elements per token
    const size_t t = blockIdx.y; int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { size_t o = t * n + i; y[o] = mut == 9 ? silu_s(u[o]) * g[o] : silu_s(g[o]) * u[o]; }
}
__global__ void k_ffn_out_b(const float *moe, const float *sh, const float *sgl, float *out, int mut) {
    const size_t t = blockIdx.y; int j = blockIdx.x * blockDim.x + threadIdx.x; if (j >= 2048) return; float sgs = mut == 10 ? sgl[t] : sigm(sgl[t]);
    out[t * 2048 + j] = moe[t * 2048 + j] + sh[t * 2048 + j] * sgs;
}
__global__ void k_hc_combine_b(float *res, const float *blk, const float *inj, int mut) {
    const size_t t = blockIdx.y; int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= 8192) return; int s = i / 2048;
    float w = mut == 12 ? sigm(inj[t * 4 + s]) : 2.0f * sigm(inj[t * 4 + s]); res[t * 8192 + i] = blk[t * 2048 + i % 2048] * w + res[t * 8192 + i];
}

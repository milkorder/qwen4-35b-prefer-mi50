// hc.inc - speed step (f), 2026-12-16: hyper-connection mixes batched across the chunk tokens. Same per-token math and same order as the
// per-token launches in hc_mix_b (k_rms2 per stream, k_hc_post, k_hc_mix); only the launch grid changes, so results stay bit-identical.
// Enabled with env HCB=1 (needs BATCH>1). Per-token elementwise ops only; no head/expert ranges involved.
static int G_HCB = 0;
__global__ void k_rms2_b(const float *x, int xs, const float *w, int ws, float *y, int ys, int n, float eps, float post, int haspost, int per) {
    const int stm = blockIdx.x % per;   // stream index within the token; weights are per stream
    const float *xr = x + (size_t)blockIdx.x * xs; float *yr = y + (size_t)blockIdx.x * ys; const float *wr = w ? w + (size_t)stm * ws : nullptr;
    __shared__ float sc;
    if (threadIdx.x == 0) { double s = 0; for (int i = 0; i < n; i++) s += (double)(xr[i] * xr[i]); float mean = (float)(s / (double)n); sc = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads(); float scale = sc;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = wr ? (xr[i] * scale) * wr[i] : xr[i] * scale; if (haspost) v *= post; yr[i] = v; }
}
__global__ void k_hc_post_b(float *li, int nd, int nlo, int has_inj, float *lo, float *inj, int mut) {
    li += (size_t)blockIdx.x * nd; lo += (size_t)blockIdx.x * nlo; if (has_inj) inj += (size_t)blockIdx.x * 4;
    for (int i = threadIdx.x; i < nd; i += blockDim.x) { float v = mut == 11 ? li[i] : li[i] * 0.25f; li[i] = v; if (i < nlo) lo[i] = silu_s(v); else if (has_inj) inj[i - nlo] = v; }
}
__global__ void k_hc_mix_b(const float *xn, const float *gate, float *mixed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= 2048) return; const size_t t = blockIdx.y;
    xn += t * 8192; gate += t * 8192; mixed += t * 2048; float sum = 0.0f;
    for (int s = 0; s < 4; s++) sum = sum + xn[s * 2048 + i] * sigm(gate[s * 2048 + i]); mixed[i] = 0.25f * sum;
}

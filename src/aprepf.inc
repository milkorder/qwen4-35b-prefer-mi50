// aprepf.inc - speed session 25 (2026-12-16): attention prep, env APREPF=1 (0 = old aprep_batched path).
// 1) the two BF16 indexer projections (indexer.k_proj 2048 -> 128, indexer.q_proj 2048 -> 512) use k_mm_bf16_t (session 23: one 256-thread block per
//    (output row, 32 tokens), same 8-lane fmaf chains and hsum8 as k_mm_bf16) instead of k_mm_bf16 (one 64-thread block per (row, token), 8 threads work).
// 2) head range A_H0 / A_NH (attn.inc, default 0 / 16 = all heads) applied to the q-head prep (q norm, gate split, q rope) and, for the KV heads
//    touched by those q heads (kv head = q head / 8), to k norm, k rope and the k/v cache writes. Buffers keep the full-model layout, only this card's
//    heads are computed. The indexer (1 k head, 4 q heads, shared by all heads) is not split. With 0/16 every launch is the old one.
static int G_APREPF = 0;
__global__ void k_mm_bf16_t(const uint16_t *W, int N, int K, const float *X, int T, float *out);   // defined in plef.inc (included later)
// ranged copies: block b -> token b / per, local head b % per -> head h0 + that
__global__ void k_rms2_bt_r(const float *x, int xs, const float *w, int ws, float *y, int ys, int n, float eps, int per, int in_tok, int tin, int tout, int h0) {
    const int t = blockIdx.x / per, r = h0 + blockIdx.x % per;
    const float *xr = x + (size_t)t * tin + (size_t)r * xs; float *yr = y + (size_t)t * tout + (size_t)r * ys; const float *wr = w ? w + (size_t)r * ws : nullptr;
    __shared__ float sc;
    if (threadIdx.x == 0) { double s = 0; for (int i = 0; i < n; i++) s += (double)(xr[i] * xr[i]); float mean = (float)(s / (double)n); sc = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads(); float scale = sc;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = wr ? (xr[i] * scale) * wr[i] : xr[i] * scale; yr[i] = v; }
}
__global__ void k_gate_split_b_r(const float *qf, float *ag, int h0, int nh) {
    const int t = blockIdx.x / nh, h = h0 + blockIdx.x % nh; const float *x = qf + (size_t)t * 8192 + (size_t)h * 512 + 256; float *y = ag + (size_t)t * 4096 + (size_t)h * 256;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) y[i] = x[i];
}
__global__ void k_rope_b_r(float *x, int stride, int per, int tok, const float *CS, const float *SN, int pos0, int qoff, int h0) {
    int j = threadIdx.x; if (j >= 32) return; const int t = blockIdx.x / per, h = h0 + blockIdx.x % per; const int pos = pos0 + t + qoff;
    float *hh = x + (size_t)t * tok + (size_t)h * stride; const float *cs = CS + (size_t)pos * 32, *sn = SN + (size_t)pos * 32;
    float x0 = hh[j], x1 = hh[j + 32];
    hh[j] = fmaf(x0, cs[j], -(x1 * sn[j])); hh[j + 32] = fmaf(x0, sn[j], x1 * cs[j]);
}
// cache rows: only KV heads [k0, k0 + nk) of the 512-wide row (2 KV heads x 256)
__global__ void k_f2h_rows_b_r(const float *x, uint16_t *cache, int pos0, int k0, int nk) {
    const int t = blockIdx.y; const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < nk * 256) { const int o = k0 * 256 + i; cache[(size_t)(pos0 + t) * 512 + o] = f2h(x[(size_t)t * 512 + o]); }
}
// Session 167: small-n BF16 matvec k_mv_bf16_sn<T> (bf16b2.inc), env BF16SN=1 (default) / BF16SN=0 (old k_mm_bf16_t16).
static int G_BF16SN = -1;
static inline bool bf16sn_on(int n) { if (G_BF16SN < 0) G_BF16SN = getenv("BF16SN") ? atoi(getenv("BF16SN")) : 1; return G_BF16SN != 0 && sn3_on(n); }
static void glin_bf16_aprep(const std::string &name, const float *X, float *Y, int n) {
    DW &w = getW(name);
    if (bf16sn_on(n) && G_BF16B == 2 && G_APREPF == 1 && w.t->type == 30 && w.N != 1 && w.K == 2048 && w.N % 16 == 0 && !(((uintptr_t)w.d | (uintptr_t)X) & 15)) {
        if (n == 2) hipLaunchKernelGGL((k_mv_bf16_sn<2>), dim3(w.N), dim3(256), 0, 0, (const uint16_t *)w.d, w.N, w.K, X, Y);
        else if (n == 3) hipLaunchKernelGGL((k_mv_bf16_sn<3>), dim3(w.N), dim3(256), 0, 0, (const uint16_t *)w.d, w.N, w.K, X, Y);
        else hipLaunchKernelGGL((k_mv_bf16_sn<4>), dim3(w.N), dim3(256), 0, 0, (const uint16_t *)w.d, w.N, w.K, X, Y);
        CK(hipGetLastError()); return; }
    if (G_BF16B == 2 && G_APREPF == 1 && w.t->type == 30 && w.N != 1 && w.K <= 2048 && w.N % 16 == 0 && w.K % 64 == 0) { hipLaunchKernelGGL(k_mm_bf16_t16, dim3(w.N / 16, (n + 31) / 32), dim3(256), 0, 0, (const uint16_t *)w.d, w.N, w.K, X, n, Y); CK(hipGetLastError()); return; }   // session 119
    if (G_BF16B == 1 && G_APREPF == 1 && w.t->type == 30 && w.N != 1 && w.K <= 2048 && w.N % 4 == 0 && w.K % 8 == 0) { hipLaunchKernelGGL(k_mm_bf16_t4, dim3(w.N / 4, (n + 31) / 32), dim3(256), 0, 0, (const uint16_t *)w.d, w.N, w.K, X, n, Y); CK(hipGetLastError()); return; }   // session 89
    if (G_APREPF == 1 && w.t->type == 30 && w.N != 1 && w.K <= 2048) { hipLaunchKernelGGL(k_mm_bf16_t, dim3(w.N, (n + 31) / 32), dim3(256), 0, 0, (const uint16_t *)w.d, w.N, w.K, X, n, Y); CK(hipGetLastError()); return; }
    glin_bf16_b(name, X, Y, n);
}

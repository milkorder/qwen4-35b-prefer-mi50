// attpf.inc - 2026-12-16 session 18: parallel QSA top-k for batched prefill attention, env ATTPF=1, used when n > 1 (decode keeps ATTF).
// k_topk_b runs ONE thread per token (heap partial sort of the token's pooled-key scores through global memory, then N serial keep[] writes).
// k_topk_fb = k_topk_f (attnf.inc, session 15) with one 1024-thread block per token of the sub-batch: same rank counting, same strict-cut rule,
// same exact serial fallback (per token) on a finite tie at the cut, so keep[] is byte-identical. Head range A_H0/A_NH is not involved here
// (the selection is per token, shared by all heads); the score/chunk/reduce kernels after it keep their head range.
static int G_ATTPF = 0;
__global__ __launch_bounds__(1024) void k_topk_fb(const float *SC, size_t scs, int *IDX, int *TOPK, uint8_t *KEEP, int keeps, int pos0, int mut, int *fb) {
    const int t = blockIdx.x; const APar a = apar(pos0 + t, mut); const int npp = a.npp, n_top = a.n_top, N = a.N, tid = threadIdx.x;
    SC += (size_t)t * scs; IDX += (size_t)t * scs; TOPK += (size_t)t * 512; KEEP += (size_t)t * keeps;
    __shared__ float S[8192]; __shared__ uint8_t SEL[8192]; __shared__ int AMB;
    if (tid == 0) AMB = 0;
    for (int j = tid; j < npp; j += 1024) S[j] = SC[j];
    __syncthreads();
    for (int p = tid; p < npp; p += 1024) { const float v = S[p]; int g = 0, e = 0;
        for (int j = 0; j < npp; j++) { const float w = S[j]; g += w > v ? 1 : 0; e += w == v ? 1 : 0; }
        bool sel = false; if (g + e <= n_top) sel = true; else if (g < n_top && v > -INFINITY) AMB = 1;
        SEL[p] = (sel && v > -INFINITY) ? 1 : 0; }
    __syncthreads();
    if (AMB) {   // exact old path (k_topk_b body for this token)
        if (tid) return; atomicAdd(fb, 1);
        const float *sc = SC; int *idx = IDX, *topk = TOPK; uint8_t *keep = KEEP; const int r = N - 1;
        for (int j = 0; j < npp; j++) idx[j] = j;
        long len = n_top;
        if (len >= 2) { long parent = (len - 2) / 2; while (true) { int v = idx[parent]; adjust_heap_(idx, parent, len, v, sc); if (parent == 0) break; parent--; } }
        for (int i = n_top; i < npp; i++) if (cg(sc, idx[i], idx[0])) { int v = idx[i]; idx[i] = idx[0]; adjust_heap_(idx, 0, len, v, sc); }
        for (long m = len; m > 1;) { m--; int v = idx[m]; idx[m] = idx[0]; adjust_heap_(idx, 0, m, v, sc); }
        if (n_top > 1) { int tt = idx[0]; idx[0] = idx[1]; idx[1] = tt; }
        for (int j = 0; j < n_top; j++) topk[j] = idx[j];
        for (int c = 0; c < N; c++) keep[c] = 0;
        for (int j = 0; j < n_top; j++) { int pp = idx[j]; if (pp < 0 || pp >= npp || !(sc[pp] > -INFINITY)) continue; for (int k = 0; k < 4; k++) keep[4 * pp + k] = 1; }
        int n_tail = (r + 1) % 4; for (int k = 0; k < n_tail; k++) keep[r - k] = 1;
        return;
    }
    const int n_tail = N % 4;
    for (int c = tid; c < N; c += 1024) { const int pp = c >> 2; KEEP[c] = ((c >= N - n_tail) || (pp < npp && SEL[pp])) ? 1 : 0; }
}

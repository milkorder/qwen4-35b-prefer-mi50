// attnf.inc - 2026-12-16 session 15: parallel QSA top-k for single-token decode attention, env ATTF=1, used only when n == 1.
// Old k_topk_b runs on ONE thread: a heap partial sort of ~npp pooled-key scores (npp ~1,088 at 4k) through global memory, then N serial keep[] writes.
// New: one block of 1024 threads; each pooled key counts how many scores are greater (g) and equal (e). With a strict cut (no tie at the n_top
// boundary) the selected set is exactly the n_top largest, which is what the heap selects, so keep[] is byte-identical. If a finite score ties at
// the cut, the set would depend on the heap's order, so thread 0 runs the exact old serial code instead (counted in ATF_FB, printed under PROF).
// keep[] is the only output read later (AB_topk / AB_idx are scratch, never read), so the fast path does not write them.
static int G_ATTF = 0;
__global__ __launch_bounds__(1024) void k_topk_f(const float *SC, int *IDX, int *TOPK, uint8_t *KEEP, int pos, int mut, int *fb) {
    const APar a = apar(pos, mut); const int npp = a.npp, n_top = a.n_top, N = a.N, tid = threadIdx.x;
    __shared__ float S[8192]; __shared__ uint8_t SEL[8192]; __shared__ int AMB;
    if (tid == 0) AMB = 0;
    for (int j = tid; j < npp; j += 1024) S[j] = SC[j];
    __syncthreads();
    for (int p = tid; p < npp; p += 1024) { const float v = S[p]; int g = 0, e = 0;
        for (int j = 0; j < npp; j++) { const float w = S[j]; g += w > v ? 1 : 0; e += w == v ? 1 : 0; }
        bool sel = false; if (g + e <= n_top) sel = true; else if (g < n_top && v > -INFINITY) AMB = 1;
        SEL[p] = (sel && v > -INFINITY) ? 1 : 0; }
    __syncthreads();
    if (AMB) {   // exact old path (k_topk_b body, t = 0)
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

// wvpf.inc - speed session 22 (2026-12-16): prefill weighted V, env WVPF=1 (0 = k_att_chunk_b).
// k_att_chunk_b: one block per (head, chunk, token); all 256 threads (one per value dim) walk the chunk serially and each repeats the same
// online-softmax update (M, S, g_expf) for every kept cell -> 256x redundant exp work on one long dependent chain.
// k_att_chunk_w, same grid / outputs, per tile of 256 cells:
//  1. thread = cell: kept flag + score; block scan gives (a) the running max of kept scores BEFORE the cell = exactly the M the serial loop
//     holds when it reaches that cell (max is order-free), (b) the kept count -> compacted, order-preserving kept list.
//  2. each kept cell computes its own (ms, vs) once with the serial loop's exact expressions:
//     s > M_before ? (ms = g_expf(M_before - s), vs = 1) : (ms = 1, vs = g_expf(s - M_before)).
//  3. thread = value dim: over the kept list in cell order, acc = acc * ms; acc = fmaf(v, vs, acc); S = fmaf(S, ms, vs).
//     (acc * 1.0f == acc exactly, so the unconditional multiply equals the serial loop's "only when the max changed" multiply.)
//  Final M = running max after the chunk, same as the serial loop. Head range h0 / grid A_NH unchanged.
static int G_WVPF = 0;
__global__ __launch_bounds__(256) void k_att_chunk_w(const float *SV, size_t svs, const uint16_t *vc, const uint8_t *KEEP, int keeps, int pos0, int h0, float *MO, float *SO, float *ACC, int mut) {
    const int t = blockIdx.z, hl = blockIdx.x, hd = h0 + hl, ch = blockIdx.y, d = threadIdx.x, kvh = hd / 8; const APar a = apar(pos0 + t, mut); if (ch >= a.nch) return;
    const float *sv = SV + (size_t)t * svs; const uint8_t *keep = KEEP + (size_t)t * keeps; float *Mo = MO + (size_t)t * 96, *So = SO + (size_t)t * 96, *Acc = ACC + (size_t)t * 96 * 256;
    const int N = a.N, n_kv = a.n_kv, last = a.N - 1, cs = a.csz, c0 = ch * cs, o = hl * a.nch + ch;
    if (c0 >= n_kv) { if (d == 0) { Mo[o] = -INFINITY; So[o] = -1.0f; } return; }
    const int lim = mut == 7 ? last : last + 1; const int cend = min(min(c0 + cs, n_kv), lim);
    __shared__ float SMX[256]; __shared__ int SCN[256]; __shared__ float WMS[256], WVS[256]; __shared__ int WC[256];
    float M = -INFINITY, S = 0.0f, acc = 0.0f;
    const uint16_t *vbase = vc + (size_t)kvh * 256 + d;
    for (int cb = c0; cb < cend; cb += 256) {
        const int c = cb + d; const bool kp = c < cend && keep[c]; const float s = kp ? sv[(size_t)hl * N + c] : -INFINITY;
        SMX[d] = s; SCN[d] = kp ? 1 : 0; __syncthreads();
        for (int off = 1; off < 256; off <<= 1) {
            const float xa = d >= off ? SMX[d - off] : -INFINITY; const int xb = d >= off ? SCN[d - off] : 0; __syncthreads();
            if (xa > SMX[d]) SMX[d] = xa; SCN[d] += xb; __syncthreads(); }
        const float pm = d ? SMX[d - 1] : -INFINITY; const float Mb = pm > M ? pm : M;
        if (kp) { float ms, vs; if (s > Mb) { ms = g_expf(Mb - s); vs = 1.0f; } else { ms = 1.0f; vs = g_expf(s - Mb); }
            const int k = SCN[d] - 1; WMS[k] = ms; WVS[k] = vs; WC[k] = c; }
        const float tm = SMX[255]; const int nk = SCN[255]; if (tm > M) M = tm;
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < nk; k++) { const float ms = WMS[k], vs = WVS[k];   // unrolled so the V loads issue ahead of the acc chain
            acc = acc * ms; acc = fmaf(h2f(vbase[(size_t)WC[k] * 512]), vs, acc); S = fmaf(S, ms, vs); }
        __syncthreads();
    }
    Acc[(size_t)o * 256 + d] = acc; if (d == 0) { Mo[o] = M; So[o] = S; }
}

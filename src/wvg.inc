// wvg.inc - speed session 79 (2026-12-17): prefill weighted V with one block per KV-head group (8 query heads), env WVG=1 (n > 1 only).
// k_att_chunk_w (wvpf.inc) runs one block per (query head, chunk, token); the 8 query heads of a KV head use the SAME kept-cell list (keep[] is
// per token) and the SAME V rows, so every V row of a kept cell is loaded 8 times (once per head block).
// k_att_chunk_g: one block per (KV-head group of 8 heads, chunk, token). The kept-cell count scan and compacted list are built once; then for
// each head in turn the running-max scan and that head's (ms, vs) per kept cell are computed with k_att_chunk_w's exact code; then thread = value
// dim walks the kept list ONCE, loading each V value once and doing, for each of the 8 heads, the same acc = acc * ms; acc = fmaf(v, vs, acc);
// S = fmaf(S, ms, vs) in the same cell order. Per head every value, every op and the op order are unchanged -> bit-identical outputs (Mo, So, Acc).
// __launch_bounds__(256, 3): without it 85 VGPRs (= 2 waves/SIMD); LDS 19,456 B allows 3 blocks/CU.
// Needs A_H0 % 8 == 0 and A_NH % 8 == 0 (else k_att_chunk_w); decode (n == 1) keeps k_att_chunk_w (8x fewer blocks would starve one token).
static int G_WVG = 0;
__global__ __launch_bounds__(256, 3) void k_att_chunk_g(const float *SV, size_t svs, const uint16_t *vc, const uint8_t *KEEP, int keeps, int pos0, int h0, float *MO, float *SO, float *ACC, int mut) {
    const int t = blockIdx.z, hl0 = blockIdx.x * 8, hd0 = h0 + hl0, ch = blockIdx.y, d = threadIdx.x, kvh = hd0 / 8; const APar a = apar(pos0 + t, mut); if (ch >= a.nch) return;
    const float *sv = SV + (size_t)t * svs; const uint8_t *keep = KEEP + (size_t)t * keeps; float *Mo = MO + (size_t)t * 96, *So = SO + (size_t)t * 96, *Acc = ACC + (size_t)t * 96 * 256;
    const int N = a.N, n_kv = a.n_kv, last = a.N - 1, cs = a.csz, c0 = ch * cs, nch = a.nch;
    if (c0 >= n_kv) { if (d < 8) { Mo[(hl0 + d) * nch + ch] = -INFINITY; So[(hl0 + d) * nch + ch] = -1.0f; } return; }
    const int lim = mut == 7 ? last : last + 1; const int cend = min(min(c0 + cs, n_kv), lim);
    __shared__ float SMX[256]; __shared__ int SCN[256]; __shared__ float WMS[8][256], WVS[8][256]; __shared__ int WC[256];
    float M[8], S[8], acc[8];
#pragma unroll
    for (int hh = 0; hh < 8; hh++) { M[hh] = -INFINITY; S[hh] = 0.0f; acc[hh] = 0.0f; }
    const uint16_t *vbase = vc + (size_t)kvh * 256 + d;
    for (int cb = c0; cb < cend; cb += 256) {
        const int c = cb + d; const bool kp = c < cend && keep[c];
        SCN[d] = kp ? 1 : 0; __syncthreads();
        for (int off = 1; off < 256; off <<= 1) { const int xb = d >= off ? SCN[d - off] : 0; __syncthreads(); SCN[d] += xb; __syncthreads(); }
        const int kidx = SCN[d] - 1, nk = SCN[255]; if (kp) WC[kidx] = c;
#pragma unroll
        for (int hh = 0; hh < 8; hh++) {
            const float s = kp ? sv[(size_t)(hl0 + hh) * N + c] : -INFINITY;
            SMX[d] = s; __syncthreads();
            for (int off = 1; off < 256; off <<= 1) { const float xa = d >= off ? SMX[d - off] : -INFINITY; __syncthreads(); if (xa > SMX[d]) SMX[d] = xa; __syncthreads(); }
            const float pm = d ? SMX[d - 1] : -INFINITY; const float Mb = pm > M[hh] ? pm : M[hh];
            if (kp) { float ms, vs; if (s > Mb) { ms = g_expf(Mb - s); vs = 1.0f; } else { ms = 1.0f; vs = g_expf(s - Mb); } WMS[hh][kidx] = ms; WVS[hh][kidx] = vs; }
            const float tm = SMX[255]; if (tm > M[hh]) M[hh] = tm;
            __syncthreads();
        }
#pragma unroll 2
        for (int k = 0; k < nk; k++) { const float v = h2f(vbase[(size_t)WC[k] * 512]);
#pragma unroll
            for (int hh = 0; hh < 8; hh++) { const float ms = WMS[hh][k], vs = WVS[hh][k]; acc[hh] = acc[hh] * ms; acc[hh] = fmaf(v, vs, acc[hh]); S[hh] = fmaf(S[hh], ms, vs); } }
        __syncthreads();
    }
#pragma unroll
    for (int hh = 0; hh < 8; hh++) { const int o = (hl0 + hh) * nch + ch; Acc[(size_t)o * 256 + d] = acc[hh]; if (d == 0) { Mo[o] = M[hh]; So[o] = S[hh]; } }
}

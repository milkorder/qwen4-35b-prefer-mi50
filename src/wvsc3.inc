// wvsc3.inc - speed session 123 (2026-12-17): env WVSC=3 (needs WVG=1 path conditions).
// k_att_chunk_s3 = k_att_chunk_s (wvsc.inc, S94) with pure VALU/issue cleanup (keeps uncompressed WMS/WVS, unroll 2, 3 barriers):
//  1) Eliminate redundant S[8] across 255 of 256 threads: only d < 8 maintains scalar Sh for head d (wave-uniformly skipped by waves 1..3),
//     cutting 16 VALU (8 FMAs x 2) per unroll-2 inner k-loop iteration and freeing 7 VGPRs (81 -> ~74 VGPR, 0 spills).
//  2) __restrict__ qualifiers on all pointer args to avoid unnecessary alias checks / reloads.
// Exact same g_expf inputs, ms/vs floats, cell order, acc/S fmaf order, and A_H0/A_NH head-range parameters -> bit-identical.
__global__ __launch_bounds__(256, 3) void k_att_chunk_s3(
        const float *__restrict__ SV, size_t svs, const uint16_t *__restrict__ vc,
        const uint8_t *__restrict__ KEEP, int keeps, int pos0, int h0,
        float *__restrict__ MO, float *__restrict__ SO, float *__restrict__ ACC, int mut) {
    const int t = blockIdx.z, hl0 = blockIdx.x * 8, hd0 = h0 + hl0, ch = blockIdx.y, d = threadIdx.x, kvh = hd0 / 8;
    const APar a = apar(pos0 + t, mut); if (ch >= a.nch) return;
    const float *__restrict__ sv = SV + (size_t)t * svs;
    const uint8_t *__restrict__ keep = KEEP + (size_t)t * keeps;
    float *__restrict__ Mo = MO + (size_t)t * 96, *__restrict__ So = SO + (size_t)t * 96, *__restrict__ Acc = ACC + (size_t)t * 96 * 256;
    const int N = a.N, n_kv = a.n_kv, last = a.N - 1, cs = a.csz, c0 = ch * cs, nch = a.nch;
    if (c0 >= n_kv) { if (d < 8) { Mo[(hl0 + d) * nch + ch] = -INFINITY; So[(hl0 + d) * nch + ch] = -1.0f; } return; }
    const int lim = mut == 7 ? last : last + 1; const int cend = min(min(c0 + cs, n_kv), lim);
    const int lane = d & 63, w = d >> 6;
    __shared__ float WMS[8][256], WVS[8][256]; __shared__ int WC[256]; __shared__ float WT[8][4]; __shared__ int WN[4];
    float M[8], acc[8];
#pragma unroll
    for (int hh = 0; hh < 8; hh++) { M[hh] = -INFINITY; acc[hh] = 0.0f; }
    float Sh = 0.0f;
    const uint16_t *__restrict__ vbase = vc + (size_t)kvh * 256 + d;
    for (int cb = c0; cb < cend; cb += 256) {
        const int c = cb + d; const bool kp = c < cend && keep[c];
        const unsigned long long bm = __ballot(kp); const int pre = __popcll(bm & ((1ull << lane) - 1ull));
        if (lane == 0) WN[w] = __popcll(bm);
        float sx[8], px[8];
#pragma unroll
        for (int hh = 0; hh < 8; hh++) {
            const float s = kp ? sv[(size_t)(hl0 + hh) * N + c] : -INFINITY; sx[hh] = s; float v = s;
#pragma unroll
            for (int off = 1; off < 64; off <<= 1) { const float o = __shfl_up(v, off); if (lane >= off && o > v) v = o; }
            const float e = __shfl_up(v, 1); px[hh] = lane ? e : -INFINITY;
            if (lane == 63) WT[hh][w] = v;
        }
        __syncthreads();
        int base = 0, nk = 0;
#pragma unroll
        for (int ww = 0; ww < 4; ww++) { const int cn = WN[ww]; if (ww < w) base += cn; nk += cn; }
        const int kidx = base + pre; if (kp) WC[kidx] = c;
#pragma unroll
        for (int hh = 0; hh < 8; hh++) {
            float pm = px[hh], tm = -INFINITY;
#pragma unroll
            for (int ww = 0; ww < 4; ww++) { const float x = WT[hh][ww]; if (ww < w && x > pm) pm = x; if (x > tm) tm = x; }
            const float s = sx[hh]; const float Mb = pm > M[hh] ? pm : M[hh];
            if (kp) { float ms, vs; if (s > Mb) { ms = g_expf(Mb - s); vs = 1.0f; } else { ms = 1.0f; vs = g_expf(s - Mb); } WMS[hh][kidx] = ms; WVS[hh][kidx] = vs; }
            if (tm > M[hh]) M[hh] = tm;
        }
        __syncthreads();
#pragma unroll 2
        for (int k = 0; k < nk; k++) {
            const float v = h2f(vbase[(size_t)WC[k] * 512]);
#pragma unroll
            for (int hh = 0; hh < 8; hh++) {
                const float ms = WMS[hh][k], vs = WVS[hh][k];
                acc[hh] = acc[hh] * ms;
                acc[hh] = fmaf(v, vs, acc[hh]);
            }
        }
        if (d < 8) {
#pragma unroll 4
            for (int k = 0; k < nk; k++) Sh = fmaf(Sh, WMS[d][k], WVS[d][k]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int hh = 0; hh < 8; hh++) { const int o = (hl0 + hh) * nch + ch; Acc[(size_t)o * 256 + d] = acc[hh]; if (d == 0) Mo[o] = M[hh]; }
    if (d < 8) So[(hl0 + d) * nch + ch] = Sh;
}

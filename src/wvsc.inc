// wvsc.inc - speed session 94 (2026-12-17): env WVSC=1 (needs WVG=1 path conditions). Prefill weighted V: k_att_chunk_s = k_att_chunk_g (wvg.inc)
// with the two LDS Hillis-Steele scans per 256-cell tile replaced by wave-level scans. k_att_chunk_g's ISA: 162 barriers per tile (kept-count
// scan 16 + per head 18 x 8) for 256 cells; s87 trace 0.443 s, 640 calls at 4k.
// - kept-cell index: __ballot + popcount inside each wave + the counts of earlier waves (exact integers, same kidx / nk / WC[] as the scan).
// - running max per head: inclusive max scan inside the wave with __shfl_up (6 steps, op "if (o > v) v = o"), the wave's exclusive prefix,
//   then the totals of earlier waves from LDS. pm = max of the scores of the tile's earlier cells (non-kept = -INF), tm = max of the whole tile:
//   the same SET of values as the old scan, and max picks one of them, so pm / tm / Mb are the same floats (scores have no NaN; a +0 / -0 tie
//   could only swap the sign of a zero max, which gives the same ms / vs).
// Everything after (ms / vs with g_expf, the accumulate loop over the kept list, the cell order, Mo / So / Acc writes) is k_att_chunk_g's code.
// 3 barriers per tile. Grid and head-range parameters unchanged (h0 = A_H0, A_NH / 8 groups).
static int G_WVSC = 0;
__global__ __launch_bounds__(256, 3) void k_att_chunk_s(const float *SV, size_t svs, const uint16_t *vc, const uint8_t *KEEP, int keeps, int pos0, int h0, float *MO, float *SO, float *ACC, int mut) {
    const int t = blockIdx.z, hl0 = blockIdx.x * 8, hd0 = h0 + hl0, ch = blockIdx.y, d = threadIdx.x, kvh = hd0 / 8; const APar a = apar(pos0 + t, mut); if (ch >= a.nch) return;
    const float *sv = SV + (size_t)t * svs; const uint8_t *keep = KEEP + (size_t)t * keeps; float *Mo = MO + (size_t)t * 96, *So = SO + (size_t)t * 96, *Acc = ACC + (size_t)t * 96 * 256;
    const int N = a.N, n_kv = a.n_kv, last = a.N - 1, cs = a.csz, c0 = ch * cs, nch = a.nch;
    if (c0 >= n_kv) { if (d < 8) { Mo[(hl0 + d) * nch + ch] = -INFINITY; So[(hl0 + d) * nch + ch] = -1.0f; } return; }
    const int lim = mut == 7 ? last : last + 1; const int cend = min(min(c0 + cs, n_kv), lim);
    const int lane = d & 63, w = d >> 6;
    __shared__ float WMS[8][256], WVS[8][256]; __shared__ int WC[256]; __shared__ float WT[8][4]; __shared__ int WN[4];
    float M[8], S[8], acc[8];
#pragma unroll
    for (int hh = 0; hh < 8; hh++) { M[hh] = -INFINITY; S[hh] = 0.0f; acc[hh] = 0.0f; }
    const uint16_t *vbase = vc + (size_t)kvh * 256 + d;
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
        for (int k = 0; k < nk; k++) { const float v = h2f(vbase[(size_t)WC[k] * 512]);
#pragma unroll
            for (int hh = 0; hh < 8; hh++) { const float ms = WMS[hh][k], vs = WVS[hh][k]; acc[hh] = acc[hh] * ms; acc[hh] = fmaf(v, vs, acc[hh]); S[hh] = fmaf(S[hh], ms, vs); } }
        __syncthreads();
    }
#pragma unroll
    for (int hh = 0; hh < 8; hh++) { const int o = (hl0 + hh) * nch + ch; Acc[(size_t)o * 256 + d] = acc[hh]; if (d == 0) { Mo[o] = M[hh]; So[o] = S[hh]; } }
}

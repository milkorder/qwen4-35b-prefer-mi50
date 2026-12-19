// wvsc2.inc - speed session 121 (2026-12-17): env WVSC=2 (needs WVG=1 path conditions).
// k_att_chunk_s2 = k_att_chunk_s (wvsc.inc, S94) with five strictly bit-exact occupancy / LDS / memory cleanups:
//  1) Sign-bit pack (ms, vs) into one float W[8][256] (8,192 B vs 16,384 B): since one of (ms, vs) is always 1.0f and the other
//     is g_expf(<=0) >= +0.0f (sign bit 0), setting bit 31 flags "ms = val, vs = 1.0f" and clearing bit 31 flags "ms = 1.0f, vs = val".
//     Total LDS drops 17,552 B (3 blocks/CU) -> 9,360 B (6 blocks/CU), and halves inner-loop LDS reads.
//  2) Early block-uniform skip when nk == 0 (empty 256-cell sparse tile): skips all 8 sv loads, 56 shuffles, g_expf, and k loop.
//  3) Eliminate redundant S[8] across 255/256 threads: only d < 8 maintains scalar Sh for head d (wave-uniformly skipped by waves 1..3),
//     freeing 7 VGPRs and cutting inner-loop VALU.
//  4) Two-half (4+4 head) scan frees 8 more VGPRs -> <= 64 VGPRs (4 waves/SIMD, 0 spills, +33% occupancy).
//  5) 1-step V-cache prefetch (uint16_t vn) in the inner k loop to overlap global V load latency with 8-head FMA math.
// Exact same g_expf inputs, ms/vs floats, cell order, acc/S fmaf order, and A_H0/A_NH head-range parameters -> bit-identical.
__global__ __launch_bounds__(256, 4) void k_att_chunk_s2(
        const float *__restrict__ SV, size_t svs, const uint16_t *__restrict__ vc,
        const uint8_t *__restrict__ KEEP, int keeps, int pos0, int h0,
        float *__restrict__ MO, float *__restrict__ SO, float *__restrict__ ACC, int mut) {
    const int t = blockIdx.z, hl0 = blockIdx.x * 8, hd0 = h0 + hl0, ch = blockIdx.y, d = threadIdx.x, kvh = hd0 / 8;
    const APar a = apar(pos0 + t, mut);
    if (ch >= a.nch) return;
    const float *sv = SV + (size_t)t * svs;
    const uint8_t *keep = KEEP + (size_t)t * keeps;
    float *Mo = MO + (size_t)t * 96, *So = SO + (size_t)t * 96, *Acc = ACC + (size_t)t * 96 * 256;
    const int N = a.N, n_kv = a.n_kv, last = a.N - 1, cs = a.csz, c0 = ch * cs, nch = a.nch;
    if (c0 >= n_kv) {
        if (d < 8) { Mo[(hl0 + d) * nch + ch] = -INFINITY; So[(hl0 + d) * nch + ch] = -1.0f; }
        return;
    }
    const int lim = mut == 7 ? last : last + 1;
    const int cend = min(min(c0 + cs, n_kv), lim);
    const int lane = d & 63, w = d >> 6;

    __shared__ float W[8][256];
    __shared__ int WC[256];
    __shared__ float WT[4][4];
    __shared__ int WN[4];

    float M[8], acc[8];
#pragma unroll
    for (int hh = 0; hh < 8; hh++) { M[hh] = -INFINITY; acc[hh] = 0.0f; }
    float Sh = 0.0f;

    const uint16_t *vbase = vc + (size_t)kvh * 256 + d;
    for (int cb = c0; cb < cend; cb += 256) {
        const int c = cb + d;
        const bool kp = c < cend && keep[c];
        const unsigned long long bm = __ballot(kp);
        const int pre = __popcll(bm & ((1ull << lane) - 1ull));
        if (lane == 0) WN[w] = __popcll(bm);
        __syncthreads();

        int base = 0, nk = 0;
#pragma unroll
        for (int ww = 0; ww < 4; ww++) { const int cn = WN[ww]; if (ww < w) base += cn; nk += cn; }
        if (nk == 0) { __syncthreads(); continue; }
        const int kidx = base + pre;
        if (kp) WC[kidx] = c;

        // Process 8 heads in two 4-head halves to keep VGPRs <= 64 (4 waves/SIMD, 0 spills)
#pragma unroll
        for (int hb = 0; hb < 8; hb += 4) {
            float sx[4], px[4];
#pragma unroll
            for (int h = 0; h < 4; h++) {
                const float s = kp ? sv[(size_t)(hl0 + hb + h) * N + c] : -INFINITY;
                sx[h] = s;
                float v = s;
#pragma unroll
                for (int off = 1; off < 64; off <<= 1) { const float o = __shfl_up(v, off); if (lane >= off && o > v) v = o; }
                const float e = __shfl_up(v, 1);
                px[h] = lane ? e : -INFINITY;
                if (lane == 63) WT[h][w] = v;
            }
            __syncthreads();
#pragma unroll
            for (int h = 0; h < 4; h++) {
                const int hh = hb + h;
                float pm = px[h], tm = -INFINITY;
#pragma unroll
                for (int ww = 0; ww < 4; ww++) { const float x = WT[h][ww]; if (ww < w && x > pm) pm = x; if (x > tm) tm = x; }
                const float s = sx[h];
                const float Mb = pm > M[hh] ? pm : M[hh];
                if (kp) {
                    float packed;
                    if (s > Mb) {
                        const float ms = g_expf(Mb - s);
                        packed = __uint_as_float(__float_as_uint(ms) | 0x80000000u);
                    } else {
                        packed = g_expf(s - Mb);
                    }
                    W[hh][kidx] = packed;
                }
                if (tm > M[hh]) M[hh] = tm;
            }
            __syncthreads();
        }

        // Accumulate V with 1-step V-cache prefetch; wave 0 lanes d<8 maintain Sh
        uint16_t vh = vbase[(size_t)WC[0] * 512];
        for (int k = 0; k < nk; k++) {
            const uint16_t vh_next = (k + 1 < nk) ? vbase[(size_t)WC[k + 1] * 512] : 0;
            const float v = h2f(vh);
            vh = vh_next;
#pragma unroll
            for (int hh = 0; hh < 8; hh++) {
                const float wval = W[hh][k];
                const bool is_ms = (__float_as_int(wval) < 0);
                const float val = fabsf(wval);
                const float ms = is_ms ? val : 1.0f;
                const float vs = is_ms ? 1.0f : val;
                acc[hh] = acc[hh] * ms;
                acc[hh] = fmaf(v, vs, acc[hh]);
            }
            if (d < 8) {
                const float wval = W[d][k];
                const bool is_ms = (__float_as_int(wval) < 0);
                const float val = fabsf(wval);
                const float ms = is_ms ? val : 1.0f;
                const float vs = is_ms ? 1.0f : val;
                Sh = fmaf(Sh, ms, vs);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hh = 0; hh < 8; hh++) {
        const int o = (hl0 + hh) * nch + ch;
        Acc[(size_t)o * 256 + d] = acc[hh];
        if (d == 0) Mo[o] = M[hh];
    }
    if (d < 8) So[(hl0 + d) * nch + ch] = Sh;
}

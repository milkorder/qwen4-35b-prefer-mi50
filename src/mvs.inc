// mvs.inc - speed session 55 (2026-12-17): decode large-N Q8_0 matvec (HCUW=2 glin branch: qkv_gate 2048->12288, attn_q 2048->8192)
// with the weights staged through LDS by wide coalesced loads, env MVS=1.
// k_mv_q8_0r8 (S32/S47): lane (row rr, chain l) reads its 4 weight bytes of every 34-byte block with 16-bit loads plus the block scale
// and the activation dword -> about 3-4 vector-memory instructions per block per lane, each one touching 8 different rows.
// ISA (S54 build): 18 global_load_dword + 10 global_load_ushort + 1 dwordx4 per 8-block unrolled body. Hypothesis (unproven): the
// instruction / cache-line count, not DRAM bandwidth, caps it at ~333 GB/s.
// k_mv_q8_0s: same grid and lane mapping (4 waves x 8 rows, 8 chain lanes per row). Each wave copies its 8 rows' next 16 blocks
// (8 x 544 bytes, 16-byte aligned because rb = K*34/32 is a multiple of 16 when K % 512 == 0) with global dwordx4 loads into its own
// LDS slice, plus the 16 activation blocks (512 bytes) and 16 activation scales; next chunk is prefetched into registers while the current
// chunk is computed. Per block the math is the same expression in the same order as k_mv_q8_0r8:
// s = sdot4(weight bytes 4l..4l+3, act bytes 4l..4l+3); D = h2f(weight d) * h2f(act d); acc = fmaf(D, (float)s, acc); then the same hsum8.
static int G_MVS = 0;
__global__ __launch_bounds__(256) void k_mv_q8_0s(const uint8_t *W, size_t rb, int N, int K, const uint16_t *yd, const int8_t *yq, float *out) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, rr = lane >> 3, l = lane & 7;
    const int n0 = (blockIdx.x * 4 + wv) * 8, n = n0 + rr; const bool ok = n < N;
    __shared__ uint4 SW4[4][8 * 34]; __shared__ uint4 SX4[4][32]; __shared__ uint16_t SD[4][16];
    const int nb = K >> 5;
    uint4 v[5], xv = make_uint4(0, 0, 0, 0); uint16_t dv = 0;
#pragma unroll
    for (int k = 0; k < 5; k++) v[k] = make_uint4(0, 0, 0, 0);
    auto gload = [&](int c0) {
#pragma unroll
        for (int k = 0; k < 5; k++) { const int t = lane + 64 * k;
            if (t < 272) { const int r = t / 34, o = t - r * 34; int rn = n0 + r; rn = rn < N ? rn : N - 1;
                v[k] = *(const uint4 *)(W + (size_t)rn * rb + (size_t)c0 * 34 + (size_t)o * 16); } }
        if (lane < 32) xv = *(const uint4 *)(yq + (size_t)c0 * 32 + lane * 16);
        if (lane < 16) dv = yd[c0 + lane];
    };
    gload(0);
    float acc = 0;
    for (int c0 = 0; c0 < nb; c0 += 16) {
        __syncthreads();   // previous chunk's LDS reads finished
#pragma unroll
        for (int k = 0; k < 5; k++) { const int t = lane + 64 * k; if (t < 272) SW4[wv][t] = v[k]; }
        if (lane < 32) SX4[wv][lane] = xv;
        if (lane < 16) SD[wv][lane] = dv;
        __syncthreads();
        if (c0 + 16 < nb) gload(c0 + 16);
        const uint8_t *sw = (const uint8_t *)SW4[wv] + rr * 544; const int8_t *sx = (const int8_t *)SX4[wv]; const uint16_t *sd = SD[wv];
#pragma unroll
        for (int b = 0; b < 16; b++) {
            const int s = __builtin_amdgcn_sdot4((int)ld4a2(sw + b * 34 + 2 + 4 * l), *(const int *)(sx + b * 32 + 4 * l), 0, false);
            const float D = h2f(*(const uint16_t *)(sw + b * 34)) * h2f(sd[b]);
            acc = fmaf(D, (float)s, acc);
        }
    }
    float A[8]; for (int k = 0; k < 8; k++) A[k] = __shfl(acc, rr * 8 + k);
    if (l == 0 && ok) out[n] = hsum8(A);
}
// session 56 (MVS=2): N == 2048 decode Q8_0 glin matvecs (gdn_out ssm_out 4096->2048, attn_output 4096->2048, ffn_down_shexp 512->2048),
// previously k_mv_q8_0f (MVF=3, ~214 GB/s). k_mv_q8_0s2<RPW>: RPW rows per wave, 4 waves per block (RPW = 2 -> 8 rows/block, 256 blocks
// for N = 2048). Each wave stages its RPW rows' next 16 blocks (RPW x 544 B) into LDS with global dwordx4 loads; the 16 activation blocks
// (512 B) and 16 scales are staged once per block (threads 0..31 / 64..79). Next chunk prefetched into registers. Lanes with row slot
// rr >= RPW compute a duplicate of row rr & (RPW - 1) and never write. Per block: the same s = sdot4, D = h2f(wd) * h2f(xd),
// acc = fmaf(D, (float)s, acc) chain in block order and the same hsum8 as k_mv_q8_0f / k_mv_q8_0r8 -> bit-identical.
template <int RPW> __global__ __launch_bounds__(256) void k_mv_q8_0s2(const uint8_t *W, size_t rb, int N, int K, const uint16_t *yd, const int8_t *yq, float *out) {
    constexpr int NW = RPW * 34, NS = (NW + 63) / 64;
    const int tid = threadIdx.x, wv = tid >> 6, lane = tid & 63, rr = lane >> 3, l = lane & 7, rc = rr & (RPW - 1);
    const int n0 = (blockIdx.x * 4 + wv) * RPW, n = n0 + rr; const bool ok = rr < RPW && n < N;
    __shared__ uint4 SW4[4][NW]; __shared__ uint4 SX4[32]; __shared__ uint16_t SD[16];
    const int nb = K >> 5;
    uint4 v[NS], xv = make_uint4(0, 0, 0, 0); uint16_t dv = 0;
#pragma unroll
    for (int k = 0; k < NS; k++) v[k] = make_uint4(0, 0, 0, 0);
    auto gload = [&](int c0) {
#pragma unroll
        for (int k = 0; k < NS; k++) { const int t = lane + 64 * k;
            if (t < NW) { const int r = t / 34, o = t - r * 34; int rn = n0 + r; rn = rn < N ? rn : N - 1;
                v[k] = *(const uint4 *)(W + (size_t)rn * rb + (size_t)c0 * 34 + (size_t)o * 16); } }
        if (tid < 32) xv = *(const uint4 *)(yq + (size_t)c0 * 32 + tid * 16);
        else if (tid >= 64 && tid < 80) dv = yd[c0 + tid - 64];
    };
    gload(0);
    float acc = 0;
    for (int c0 = 0; c0 < nb; c0 += 16) {
        __syncthreads();
#pragma unroll
        for (int k = 0; k < NS; k++) { const int t = lane + 64 * k; if (t < NW) SW4[wv][t] = v[k]; }
        if (tid < 32) SX4[tid] = xv; else if (tid >= 64 && tid < 80) SD[tid - 64] = dv;
        __syncthreads();
        if (c0 + 16 < nb) gload(c0 + 16);
        const uint8_t *sw = (const uint8_t *)SW4[wv] + rc * 544; const int8_t *sx = (const int8_t *)SX4;
#pragma unroll
        for (int b = 0; b < 16; b++) {
            const int s = __builtin_amdgcn_sdot4((int)ld4a2(sw + b * 34 + 2 + 4 * l), *(const int *)(sx + b * 32 + 4 * l), 0, false);
            const float D = h2f(*(const uint16_t *)(sw + b * 34)) * h2f(SD[b]);
            acc = fmaf(D, (float)s, acc);
        }
    }
    float A[8]; for (int k = 0; k < 8; k++) A[k] = __shfl(acc, rr * 8 + k);
    if (l == 0 && ok) out[n] = hsum8(A);
}
// session 57 (MVS=3): gdn_out (ssm_out 4096->2048) and attn_o (attn_output 4096->2048) only: N == 2048, K % 2048 == 0 (shared_down untouched).
// k_mv_q8_0s3<RPW, CB>: RPW rows per wave, 4 waves per block, CB-block chunks, so each wave keeps RPW x CB x 34 B = 4,352 B of weights in
// flight per chunk like S55 (RPW = 8, CB = 16). Activation chunk (CB x 32 B) + CB scales staged once per block. Next chunk prefetched into
// registers. Same per-block expression and order as k_mv_q8_0f / k_mv_q8_0r8 (sdot4, D = h2f(wd) * h2f(xd), fmaf chain, hsum8).
template <int RPW, int CB> __global__ __launch_bounds__(256) void k_mv_q8_0s3(const uint8_t *W, size_t rb, int N, int K, const uint16_t *yd, const int8_t *yq, float *out) {
    constexpr int RU = CB * 34 / 16, NW = RPW * RU, NS = (NW + 63) / 64, XU = CB * 2;
    const int tid = threadIdx.x, wv = tid >> 6, lane = tid & 63, rr = lane >> 3, l = lane & 7, rc = rr & (RPW - 1);
    const int n0 = (blockIdx.x * 4 + wv) * RPW, n = n0 + rr; const bool ok = rr < RPW && n < N;
    __shared__ uint4 SW4[4][NW]; __shared__ uint4 SX4[XU]; __shared__ uint16_t SD[CB];
    const int nb = K >> 5;
    uint4 v[NS], xv = make_uint4(0, 0, 0, 0); uint16_t dv = 0;
#pragma unroll
    for (int k = 0; k < NS; k++) v[k] = make_uint4(0, 0, 0, 0);
    auto gload = [&](int c0) {
#pragma unroll
        for (int k = 0; k < NS; k++) { const int t = lane + 64 * k;
            if (t < NW) { const int r = t / RU, o = t - r * RU; int rn = n0 + r; rn = rn < N ? rn : N - 1;
                v[k] = *(const uint4 *)(W + (size_t)rn * rb + (size_t)c0 * 34 + (size_t)o * 16); } }
        if (tid < XU) xv = *(const uint4 *)(yq + (size_t)c0 * 32 + tid * 16);
        else if (tid >= 128 && tid < 128 + CB) dv = yd[c0 + tid - 128];
    };
    gload(0);
    float acc = 0;
    for (int c0 = 0; c0 < nb; c0 += CB) {
        __syncthreads();
#pragma unroll
        for (int k = 0; k < NS; k++) { const int t = lane + 64 * k; if (t < NW) SW4[wv][t] = v[k]; }
        if (tid < XU) SX4[tid] = xv; else if (tid >= 128 && tid < 128 + CB) SD[tid - 128] = dv;
        __syncthreads();
        if (c0 + CB < nb) gload(c0 + CB);
        const uint8_t *sw = (const uint8_t *)SW4[wv] + rc * (CB * 34); const int8_t *sx = (const int8_t *)SX4;
#pragma unroll
        for (int b = 0; b < CB; b++) {
            const int s = __builtin_amdgcn_sdot4((int)ld4a2(sw + b * 34 + 2 + 4 * l), *(const int *)(sx + b * 32 + 4 * l), 0, false);
            const float D = h2f(*(const uint16_t *)(sw + b * 34)) * h2f(SD[b]);
            acc = fmaf(D, (float)s, acc);
        }
    }
    float A[8]; for (int k = 0; k < 8; k++) A[k] = __shfl(acc, rr * 8 + k);
    if (l == 0 && ok) out[n] = hsum8(A);
}
template __global__ void k_mv_q8_0s3<2, 64>(const uint8_t *, size_t, int, int, const uint16_t *, const int8_t *, float *);
template __global__ void k_mv_q8_0s3<4, 32>(const uint8_t *, size_t, int, int, const uint16_t *, const int8_t *, float *);
// session 58 (MVS=4): gdn_out / attn_o (N == 2048, K % 2048 == 0) with k_mv_q8_0f's grid and work split but wide loads.
// k_mv_q8_0w: 1 row per wave, 4 waves per block (512 blocks = 2,048 waves for N = 2048), 64-block chunks. Each wave copies its row's chunk
// (2,176 B = 136 uint4) into LDS with global dwordx4 loads; the activation chunk (2 KB + 64 scales) is staged once per block; next chunk is
// prefetched into registers. Then, as in k_mv_q8_0f, all 64 lanes compute the chunk's 512 sdot4 values (t = b*8 + l) and the 64 block
// products D = h2f(wd) * h2f(xd) (same expressions), park them in LDS (the sdot values overwrite the wave's own weight slice after a barrier),
// and lanes 0..7 run the same 8 fmaf chains over the blocks in order; A[] + hsum8 as k_mv_q8_0f -> bit-identical.
__global__ __launch_bounds__(256) void k_mv_q8_0w(const uint8_t *W, size_t rb, int N, int K, const uint16_t *yd, const int8_t *yq, float *out) {
    const int tid = threadIdx.x, wv = tid >> 6, lane = tid & 63; int n = blockIdx.x * 4 + wv; const bool ok = n < N; if (!ok) n = N - 1;
    __shared__ uint4 SW4[4][136]; __shared__ uint4 SX4[128]; __shared__ uint16_t SXD[64]; __shared__ float D[4][64]; __shared__ float A[4][8];
    const uint8_t *row = W + (size_t)n * rb; const int nb = K >> 5;
    uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0, v2 = v0, xv = v0; uint16_t dv = 0;
    auto gload = [&](int c0) {
        const uint4 *src = (const uint4 *)(row + (size_t)c0 * 34);
        v0 = src[lane]; v1 = src[lane + 64]; if (lane < 8) v2 = src[lane + 128];
        if (tid < 128) xv = *(const uint4 *)(yq + (size_t)c0 * 32 + tid * 16);
        else if (tid < 192) dv = yd[c0 + tid - 128];
    };
    gload(0);
    float acc = 0;
    for (int c0 = 0; c0 < nb; c0 += 64) {
        __syncthreads();   // previous chunk's chain reads of SW4 / D finished
        SW4[wv][lane] = v0; SW4[wv][lane + 64] = v1; if (lane < 8) SW4[wv][lane + 128] = v2;
        if (tid < 128) SX4[tid] = xv; else if (tid < 192) SXD[tid - 128] = dv;
        __syncthreads();
        if (c0 + 64 < nb) gload(c0 + 64);
        const uint8_t *sw = (const uint8_t *)SW4[wv]; const int8_t *sx = (const int8_t *)SX4;
        int s[8];
#pragma unroll
        for (int k = 0; k < 8; k++) { const int t = lane + 64 * k, b = t >> 3, l = t & 7;
            s[k] = __builtin_amdgcn_sdot4((int)ld4a2(sw + b * 34 + 2 + 4 * l), *(const int *)(sx + b * 32 + 4 * l), 0, false); }
        const float dd = h2f(*(const uint16_t *)(sw + lane * 34)) * h2f(SXD[lane]);
        __syncthreads();   // all reads of the weight slice done before it is overwritten
        int *S = (int *)SW4[wv];
#pragma unroll
        for (int k = 0; k < 8; k++) S[lane + 64 * k] = s[k];
        D[wv][lane] = dd;
        __syncthreads();
        if (lane < 8) for (int b = 0; b < 64; b++) acc = fmaf(D[wv][b], (float)S[b * 8 + lane], acc);
    }
    if (lane < 8) A[wv][lane] = acc;
    __syncthreads();
    if (lane == 0 && ok) out[n] = hsum8(A[wv]);
}
// session 60 (HCU=1): decode hc up (hc_attn_up / hc_ffn_up, Q8_0 K = 256 -> N = 8192, 2 per layer) in hc_fast1, previously k_mv_q8_0r8
// (HCUW=1/2: 23 VGPR, 16-bit weight loads, each wave instruction touching 8 rows). K = 256 -> 8 blocks per row, rb = 272 B, so the 32 rows of
// a block are 8,704 contiguous bytes. k_mv_q8_0u: same grid (N / 32 blocks) and lane mapping (wave = 8 rows x 8 chain lanes); each wave copies
// its 8 rows (2,176 B = 136 uint4) with global dwordx4 loads into LDS in one go (single chunk, no prefetch), the 8 activation blocks (256 B) and
// 8 scales are staged once per block, one barrier, then lane (rr, l) runs the same chain over b = 0..7: s = sdot4(w bytes 4l.., x bytes 4l..),
// D = h2f(wd) * h2f(xd), acc = fmaf(D, (float)s, acc), and the same hsum8 -> bit-identical to k_mv_q8_0r8 / k_mv_q8_0f.
static int G_HCU = 0;
__global__ __launch_bounds__(256) void k_mv_q8_0u(const uint8_t *W, int N, const uint16_t *yd, const int8_t *yq, float *out) {
    const int tid = threadIdx.x, wv = tid >> 6, lane = tid & 63, rr = lane >> 3, l = lane & 7;
    const int n0 = (blockIdx.x * 4 + wv) * 8, n = n0 + rr;   // host: N % 32 == 0
    __shared__ uint4 SW4[4][136]; __shared__ uint4 SX4[16]; __shared__ uint16_t SD[8];
    const uint4 *src = (const uint4 *)(W + (size_t)n0 * 272);
    SW4[wv][lane] = src[lane]; SW4[wv][lane + 64] = src[lane + 64]; if (lane < 8) SW4[wv][lane + 128] = src[lane + 128];
    if (tid < 16) SX4[tid] = ((const uint4 *)yq)[tid]; else if (tid >= 64 && tid < 72) SD[tid - 64] = yd[tid - 64];
    __syncthreads();
    const uint8_t *sw = (const uint8_t *)SW4[wv] + rr * 272; const int8_t *sx = (const int8_t *)SX4;
    float acc = 0;
#pragma unroll
    for (int b = 0; b < 8; b++) {
        const int s = __builtin_amdgcn_sdot4((int)ld4a2(sw + b * 34 + 2 + 4 * l), *(const int *)(sx + b * 32 + 4 * l), 0, false);
        const float D = h2f(*(const uint16_t *)(sw + b * 34)) * h2f(SD[b]);
        acc = fmaf(D, (float)s, acc);
    }
    float A[8]; for (int k = 0; k < 8; k++) A[k] = __shfl(acc, rr * 8 + k);
    if (l == 0 && n < N) out[n] = hsum8(A);
}

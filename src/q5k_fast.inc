// q5k_fast.inc - Session 145 (2026-12-17): fast Q5_K x Q8_K sdot4 matvec (n=1..4) and tiled GEMM (n>4)
// Used ONLY for dense Q5_K (ty == 13) projections when G_Q5KF != 0 (auto-enabled when G_MTP != 0; 0 when MTP=0).
// Trunk dense projections are Q8_0/F32/BF16, so MTP=0 never calls this file and stays 100% bit-identical to q35e_fa2_2048.

static int G_Q5KF = -1;
static inline bool q5kf_on() {
    if (G_Q5KF < 0) G_Q5KF = getenv("Q5KF") ? atoi(getenv("Q5KF")) : (G_MTP != 0 ? 1 : 0);
    return G_Q5KF != 0;
}

static float *Q5B_DK = nullptr; static int8_t *Q5B_Q = nullptr; static int16_t *Q5B_BS = nullptr; static int Q5B_CAP = 0;
static void q5k_ensure(int nsb) {
    if (nsb <= Q5B_CAP) return;
    int cap = std::max(nsb, 16384);
    if (Q5B_DK) { CK(hipFree(Q5B_DK)); CK(hipFree(Q5B_Q)); CK(hipFree(Q5B_BS)); }
    Q5B_DK = dal<float>(cap); Q5B_Q = dal<int8_t>((size_t)cap * 256); Q5B_BS = dal<int16_t>((size_t)cap * 16);
    Q5B_CAP = cap;
}

// Parallel Q8_K superblock quantizer (1 block of 256 threads per 256-float superblock), identical math to k_e_quant8k
__global__ __launch_bounds__(256) void k_q5k_quant8k(const float *x, float *d, int8_t *q, int16_t *bs) {
    const int b = blockIdx.x, t = threadIdx.x, idx = b * 256 + t, lane = t & 63, wv = t >> 6;
    const float v = x[idx];
    const float ax = fabsf(v);
    float ca = ax > 0.0f ? ax : 0.0f; int ci = ax > 0.0f ? t : (1 << 20);
    for (int m = 1; m < 64; m <<= 1) {
        const float oa = __shfl_xor(ca, m); const int oi = __shfl_xor(ci, m);
        if (oa > ca || (oa == ca && oi < ci)) { ca = oa; ci = oi; }
    }
    __shared__ float SA[4]; __shared__ int SI[4]; __shared__ float SV[256];
    SV[t] = v; if (lane == 0) { SA[wv] = ca; SI[wv] = ci; }
    __syncthreads();
    float ba = SA[0]; int bi = SI[0];
    for (int k = 1; k < 4; k++) if (SA[k] > ba || (SA[k] == ba && SI[k] < bi)) { ba = SA[k]; bi = SI[k]; }
    int8_t *qb = q + (size_t)b * 256;
    if (!(ba > 0.0f)) { qb[t] = 0; if (t < 16) bs[b * 16 + t] = 0; if (t == 0) d[b] = 0.0f; return; }
    const float mx = SV[bi]; const float iscale = __fdiv_rn(-127.0f, mx);
    const int8_t qq = (int8_t)min(127, nearest_int(iscale * v)); qb[t] = qq;
    int s = (int)qq; for (int m = 1; m < 16; m <<= 1) s += __shfl_xor(s, m);
    if ((t & 15) == 0) bs[b * 16 + (t >> 4)] = (int16_t)s;
    if (t == 0) d[b] = __fdiv_rn(1.0f, iscale);
}

// Helper: unpack one Q5_K superblock at xb for lane l in [0..7]
__device__ __forceinline__ void q5k_unpack_sb(const uint8_t *xb, int l,
                                              uint32_t lo4[4], uint32_t hi4[4], int sc0[4], int sc1[4],
                                              int &ma_l, int &mb_l, float &dw, float &dmw) {
    dw = h2f(rd16(xb)); dmw = h2f(rd16(xb + 2));
    const uint32_t s0w = *(const uint32_t *)(xb + 4), s1w = *(const uint32_t *)(xb + 8), s2w = *(const uint32_t *)(xb + 12);
    uint8_t sb[12];
#pragma unroll
    for (int k = 0; k < 4; k++) { sb[k] = (uint8_t)(s0w >> (8 * k)); sb[4 + k] = (uint8_t)(s1w >> (8 * k)); sb[8 + k] = (uint8_t)(s2w >> (8 * k)); }
    const uint32_t qhw = *(const uint32_t *)(xb + 16 + 4 * l);
    const uint8_t *qs = xb + 48;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const uint32_t w = *(const uint32_t *)(qs + j * 32 + 4 * l);
        lo4[j] = (w & 0x0F0F0F0Fu) | (((qhw >> (2 * j)) & 0x01010101u) << 4);
        hi4[j] = ((w >> 4) & 0x0F0F0F0Fu) | (((qhw >> (2 * j + 1)) & 0x01010101u) << 4);
        int mn0, mn1; scale_min_k4(sb, 2 * j, sc0[j], mn0); scale_min_k4(sb, 2 * j + 1, sc1[j], mn1);
    }
    ma_l = 0; mb_l = 0;
    if (l < 4) { int sa, sbb; scale_min_k4(sb, 2 * l, sa, ma_l); scale_min_k4(sb, 2 * l + 1, sbb, mb_l); }
}

// 1A. Small-n (T=1..4) Q5_K matvec for small N (N <= 512): 1 row per block (64 threads for nb<=8, 256 threads for nb>8).
template <int T, int NTH>
__global__ __launch_bounds__(NTH) void k_mv_q5_k_mw(const uint8_t *W, size_t rb, int N, int K,
                                                    const float *yd, const int8_t *yq, const int16_t *ybs, float *out) {
    const int n = blockIdx.x, tid = threadIdx.x, nb = K >> 8;
    const int sb_g = tid >> 3, l = tid & 7, nbg = NTH >> 3;
    const uint8_t *row = W + (size_t)n * rb;
    float acc[T];
#pragma unroll
    for (int j = 0; j < T; j++) acc[j] = 0.0f;
    for (int sb = sb_g; sb < nb; sb += nbg) {
        uint32_t lo4[4], hi4[4]; int sc0[4], sc1[4], ma_l, mb_l; float dw, dmw;
        q5k_unpack_sb(row + (size_t)sb * 176, l, lo4, hi4, sc0, sc1, ma_l, mb_l, dw, dmw);
#pragma unroll
        for (int j = 0; j < T; j++) {
            const float ydj = yd[(size_t)j * nb + sb];
            const int8_t *q8 = yq + ((size_t)j * nb + sb) * 256;
            const int16_t *bs = ybs + ((size_t)j * nb + sb) * 16;
            int sumi = 0;
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int xl = *(const int *)(q8 + q * 64 + 4 * l);
                const int xh = *(const int *)(q8 + q * 64 + 32 + 4 * l);
                sumi += sc0[q] * __builtin_amdgcn_sdot4((int)lo4[q], xl, 0, false)
                      + sc1[q] * __builtin_amdgcn_sdot4((int)hi4[q], xh, 0, false);
            }
            int pr = (l < 4) ? (ma_l * ((int)bs[4 * l] + (int)bs[4 * l + 1]) + mb_l * ((int)bs[4 * l + 2] + (int)bs[4 * l + 3])) : 0;
            pr += __shfl_xor(pr, 1); pr += __shfl_xor(pr, 2);
            acc[j] = fmaf(dw * ydj, (float)sumi, acc[j]);
            if (l == 0) acc[j] = fmaf(-dmw * ydj, (float)pr, acc[j]);
        }
    }
    const int lane = tid & 63, wv = tid >> 6;
    __shared__ float SW[T][4];
#pragma unroll
    for (int j = 0; j < T; j++) {
        for (int m = 32; m > 0; m >>= 1) acc[j] += __shfl_xor(acc[j], m);
        if (NTH == 64) { if (tid == 0) out[(size_t)j * N + n] = acc[j]; }
        else { if (lane == 0) SW[j][wv] = acc[j]; }
    }
    if (NTH > 64) {
        __syncthreads();
        if (tid < T) out[(size_t)tid * N + n] = SW[tid][0] + SW[tid][1] + SW[tid][2] + SW[tid][3];
    }
}

// 1B. Small-n (T=1..4) Q5_K matvec for N > 512: SBG superblock-groups x 8 lanes per row (LPR = 8, 16, or 64).
template <int T, int SBG>
__global__ __launch_bounds__(256) void k_mv_q5_k_n(const uint8_t *W, size_t rb, int N, int K,
                                                   const float *yd, const int8_t *yq, const int16_t *ybs, float *out) {
    constexpr int LPR = SBG * 8, RPB = 256 / LPR;
    const int r_in_blk = threadIdx.x / LPR, lr = threadIdx.x % LPR, n = blockIdx.x * RPB + r_in_blk, nb = K >> 8;
    if (n >= N) return;
    const int sb_g = lr >> 3, l = lr & 7;
    const uint8_t *row = W + (size_t)n * rb;
    float acc[T];
#pragma unroll
    for (int j = 0; j < T; j++) acc[j] = 0.0f;
    for (int sb = sb_g; sb < nb; sb += SBG) {
        uint32_t lo4[4], hi4[4]; int sc0[4], sc1[4], ma_l, mb_l; float dw, dmw;
        q5k_unpack_sb(row + (size_t)sb * 176, l, lo4, hi4, sc0, sc1, ma_l, mb_l, dw, dmw);
#pragma unroll
        for (int j = 0; j < T; j++) {
            const float ydj = yd[(size_t)j * nb + sb];
            const int8_t *q8 = yq + ((size_t)j * nb + sb) * 256;
            const int16_t *bs = ybs + ((size_t)j * nb + sb) * 16;
            int sumi = 0;
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int xl = *(const int *)(q8 + q * 64 + 4 * l);
                const int xh = *(const int *)(q8 + q * 64 + 32 + 4 * l);
                sumi += sc0[q] * __builtin_amdgcn_sdot4((int)lo4[q], xl, 0, false)
                      + sc1[q] * __builtin_amdgcn_sdot4((int)hi4[q], xh, 0, false);
            }
            int pr = (l < 4) ? (ma_l * ((int)bs[4 * l] + (int)bs[4 * l + 1]) + mb_l * ((int)bs[4 * l + 2] + (int)bs[4 * l + 3])) : 0;
            pr += __shfl_xor(pr, 1); pr += __shfl_xor(pr, 2);
            acc[j] = fmaf(dw * ydj, (float)sumi, acc[j]);
            if (l == 0) acc[j] = fmaf(-dmw * ydj, (float)pr, acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < T; j++) {
        for (int m = LPR >> 1; m > 0; m >>= 1) acc[j] += __shfl_xor(acc[j], m);
        if (lr == 0) out[(size_t)j * N + n] = acc[j];
    }
}

// 2. Tiled batched Q5_K x Q8_K GEMM (for n > 4: blk.40 prefill catch-up & batched eh_proj):
//    Tile = 32 weight rows x 16 tokens, 256 threads (32 rows x 8 lanes).
//    Weights stay in registers across all 16 tokens (16x HBM reuse); activations in 4.6 KB LDS!
__global__ __launch_bounds__(256) void k_mm_q5_k_b(const uint8_t *W, size_t rb, int N, int K,
                                                   const float *yd, const int8_t *yq, const int16_t *ybs, int T, float *out) {
    const int n0 = blockIdx.x * 32, t0 = blockIdx.y * 16, tid = threadIdx.x;
    const int r = tid >> 3, l = tid & 7, n = n0 + r, nb = K >> 8;
    const int nt = min(16, T - t0);
    __shared__ int Xq[16][64];
    __shared__ float Xd[16];
    __shared__ int16_t Xbs[16][16];

    float acc[16];
#pragma unroll
    for (int j = 0; j < 16; j++) acc[j] = 0.0f;

    const uint8_t *row = (n < N) ? (W + (size_t)n * rb) : nullptr;
    const int lt = tid >> 4, qk = tid & 15; // 16 tokens x 16 groups = 256 threads

    for (int sb = 0; sb < nb; sb++) {
        if (lt < nt) {
            const int tok = t0 + lt;
            const int4 v4 = ((const int4 *)(yq + ((size_t)tok * nb + sb) * 256))[qk];
            Xq[lt][qk * 4 + 0] = v4.x; Xq[lt][qk * 4 + 1] = v4.y;
            Xq[lt][qk * 4 + 2] = v4.z; Xq[lt][qk * 4 + 3] = v4.w;
            Xbs[lt][qk] = ybs[((size_t)tok * nb + sb) * 16 + qk];
            if (qk == 0) Xd[lt] = yd[(size_t)tok * nb + sb];
        }
        __syncthreads();
        if (row) {
            uint32_t lo4[4], hi4[4]; int sc0[4], sc1[4], ma_l, mb_l; float dw, dmw;
            q5k_unpack_sb(row + (size_t)sb * 176, l, lo4, hi4, sc0, sc1, ma_l, mb_l, dw, dmw);
            for (int j = 0; j < nt; j++) {
                const float ydj = Xd[j];
                const int *xq = Xq[j];
                int sumi = 0;
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const int xl = xq[q * 16 + l];
                    const int xh = xq[q * 16 + 8 + l];
                    sumi += sc0[q] * __builtin_amdgcn_sdot4((int)lo4[q], xl, 0, false)
                          + sc1[q] * __builtin_amdgcn_sdot4((int)hi4[q], xh, 0, false);
                }
                int pr = (l < 4) ? (ma_l * ((int)Xbs[j][4 * l] + (int)Xbs[j][4 * l + 1]) + mb_l * ((int)Xbs[j][4 * l + 2] + (int)Xbs[j][4 * l + 3])) : 0;
                pr += __shfl_xor(pr, 1); pr += __shfl_xor(pr, 2);
                acc[j] = fmaf(dw * ydj, (float)sumi, acc[j]);
                if (l == 0) acc[j] = fmaf(-dmw * ydj, (float)pr, acc[j]);
            }
        }
        __syncthreads();
    }
    if (row) {
        for (int j = 0; j < nt; j++) {
            float v = acc[j];
            v += __shfl_xor(v, 1); v += __shfl_xor(v, 2); v += __shfl_xor(v, 4);
            if (l == 0) out[(size_t)(t0 + j) * N + n] = v;
        }
    }
}

static void q5k_fast_run(const uint8_t *W, size_t rb, int N, int K, const float *X, int n, float *Y) {
    const int nsb = n * (K >> 8);
    q5k_ensure(nsb);
    hipLaunchKernelGGL(k_q5k_quant8k, dim3(nsb), dim3(256), 0, 0, X, Q5B_DK, Q5B_Q, Q5B_BS);
    if (n > 4) {
        hipLaunchKernelGGL(k_mm_q5_k_b, dim3((N + 31) / 32, (n + 15) / 16), dim3(256), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, n, Y);
    } else if (N <= 512) {
        const int nb = K >> 8;
        if (nb <= 8) {
            if (n == 1) hipLaunchKernelGGL((k_mv_q5_k_mw<1, 64>), dim3(N), dim3(64), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
            else if (n == 2) hipLaunchKernelGGL((k_mv_q5_k_mw<2, 64>), dim3(N), dim3(64), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
            else if (n == 3) hipLaunchKernelGGL((k_mv_q5_k_mw<3, 64>), dim3(N), dim3(64), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
            else hipLaunchKernelGGL((k_mv_q5_k_mw<4, 64>), dim3(N), dim3(64), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
        } else {
            if (n == 1) hipLaunchKernelGGL((k_mv_q5_k_mw<1, 256>), dim3(N), dim3(256), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
            else if (n == 2) hipLaunchKernelGGL((k_mv_q5_k_mw<2, 256>), dim3(N), dim3(256), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
            else if (n == 3) hipLaunchKernelGGL((k_mv_q5_k_mw<3, 256>), dim3(N), dim3(256), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
            else hipLaunchKernelGGL((k_mv_q5_k_mw<4, 256>), dim3(N), dim3(256), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
        }
    } else if (K <= 256) {
        if (n == 1) hipLaunchKernelGGL((k_mv_q5_k_n<1, 1>), dim3((N + 31) / 32), dim3(256), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
        else if (n == 2) hipLaunchKernelGGL((k_mv_q5_k_n<2, 1>), dim3((N + 31) / 32), dim3(256), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
        else if (n == 3) hipLaunchKernelGGL((k_mv_q5_k_n<3, 1>), dim3((N + 31) / 32), dim3(256), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
        else hipLaunchKernelGGL((k_mv_q5_k_n<4, 1>), dim3((N + 31) / 32), dim3(256), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
    } else if (K <= 512) {
        if (n == 1) hipLaunchKernelGGL((k_mv_q5_k_n<1, 2>), dim3((N + 15) / 16), dim3(256), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
        else if (n == 2) hipLaunchKernelGGL((k_mv_q5_k_n<2, 2>), dim3((N + 15) / 16), dim3(256), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
        else if (n == 3) hipLaunchKernelGGL((k_mv_q5_k_n<3, 2>), dim3((N + 15) / 16), dim3(256), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
        else hipLaunchKernelGGL((k_mv_q5_k_n<4, 2>), dim3((N + 15) / 16), dim3(256), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
    } else {
        if (n == 1) hipLaunchKernelGGL((k_mv_q5_k_n<1, 8>), dim3((N + 3) / 4), dim3(256), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
        else if (n == 2) hipLaunchKernelGGL((k_mv_q5_k_n<2, 8>), dim3((N + 3) / 4), dim3(256), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
        else if (n == 3) hipLaunchKernelGGL((k_mv_q5_k_n<3, 8>), dim3((N + 3) / 4), dim3(256), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
        else hipLaunchKernelGGL((k_mv_q5_k_n<4, 8>), dim3((N + 3) / 4), dim3(256), 0, 0, W, rb, N, K, Q5B_DK, Q5B_Q, Q5B_BS, Y);
    }
    CK(hipGetLastError());
}


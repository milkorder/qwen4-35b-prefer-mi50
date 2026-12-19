// sn3.inc - Session 144 + Session 146 (2026-12-17):
// Coalesced shared-weight small-n (n=2..4) Q8_0, F32, and fused shgu (gate+up+SwiGLU) fast paths for MTP n=3 trunk verify.
// Active ONLY when G_SN3 != 0 (auto-enabled when G_MTP != 0 unless SN3=0) and n in [2..4].
// Keeps n == 1 (MTP=0) and n > 4 (prefill) 100% untouched and bit-identical to q35e_fa2_2048.

static int G_SN3 = -1;
static inline bool sn3_on(int n) {
    if (G_SN3 < 0) G_SN3 = getenv("SN3") ? atoi(getenv("SN3")) : (G_MTP != 0 ? 1 : 0);
    return G_SN3 != 0 && n >= 2 && n <= 4;
}

// 1A. Coalesced small-n Q8_0 matvec for small N (N <= 512, K >= 2048): 1 row per 256-thread block.
//     32 Q8_0 blocks x 8 lanes: lanes 0..7 read block b contiguously (100% coalesced!), 48 B LDS, ~16 VGPRs!
template <int T>
__global__ __launch_bounds__(256) void k_mv_q8_0_mw_sn(const uint8_t *W, size_t rb, int K, const uint16_t *yd, const int8_t *yq, float *out, int N) {
    const int n = blockIdx.x, tid = threadIdx.x, nb = K >> 5;
    const int bg = tid >> 3, l = tid & 7, lane = tid & 63, wv = tid >> 6;
    const uint8_t *row = W + (size_t)n * rb;
    float acc[T];
#pragma unroll
    for (int j = 0; j < T; j++) acc[j] = 0.0f;
    for (int b = bg; b < nb; b += 32) {
        const uint8_t *p = row + (size_t)b * 34;
        const int wq = (int)ld4a2(p + 2 + 4 * l);
        const float dw = h2f(rd16(p));
#pragma unroll
        for (int j = 0; j < T; j++) {
            const int xq = *(const int *)(yq + ((size_t)j * nb + b) * 32 + 4 * l);
            const float xd = h2f(yd[(size_t)j * nb + b]);
            const int s = __builtin_amdgcn_sdot4(wq, xq, 0, false);
            acc[j] = fmaf(dw * xd, (float)s, acc[j]);
        }
    }
    __shared__ float SW[T][4];
#pragma unroll
    for (int j = 0; j < T; j++) {
        for (int m = 32; m > 0; m >>= 1) acc[j] += __shfl_xor(acc[j], m);
        if (lane == 0) SW[j][wv] = acc[j];
    }
    __syncthreads();
    if (tid < T) out[(size_t)tid * N + n] = SW[tid][0] + SW[tid][1] + SW[tid][2] + SW[tid][3];
}

// 1B. Coalesced small-n Q8_0 matvec for N > 512 (or K < 2048): 4 rows per 256-thread block (1 wave64 = 8 blocks x 8 lanes per row).
//     100% coalesced contiguous reads, 100% active lanes for K = 256, 512, 2048, 4096, 8192; zero LDS!
template <int T>
__global__ __launch_bounds__(256) void k_mv_q8_0_sn(const uint8_t *W, size_t rb, int N, int K, const uint16_t *yd, const int8_t *yq, float *out) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, n = blockIdx.x * 4 + wv, nb = K >> 5;
    if (n >= N) return;
    const int bg = lane >> 3, l = lane & 7;
    const uint8_t *row = W + (size_t)n * rb;
    float acc[T];
#pragma unroll
    for (int j = 0; j < T; j++) acc[j] = 0.0f;
    // Unroll by 2 super-iterations (16 blocks) when nb >= 16 to overlap global loads
    int b = bg;
    for (; b + 8 < nb; b += 16) {
        const uint8_t *p0 = row + (size_t)b * 34;
        const uint8_t *p1 = row + (size_t)(b + 8) * 34;
        const int wq0 = (int)ld4a2(p0 + 2 + 4 * l), wq1 = (int)ld4a2(p1 + 2 + 4 * l);
        const float dw0 = h2f(rd16(p0)), dw1 = h2f(rd16(p1));
#pragma unroll
        for (int j = 0; j < T; j++) {
            const size_t jb0 = (size_t)j * nb + b;
            const int xq0 = *(const int *)(yq + jb0 * 32 + 4 * l);
            const int xq1 = *(const int *)(yq + (jb0 + 8) * 32 + 4 * l);
            const float xd0 = h2f(yd[jb0]), xd1 = h2f(yd[jb0 + 8]);
            acc[j] = fmaf(dw0 * xd0, (float)__builtin_amdgcn_sdot4(wq0, xq0, 0, false), acc[j]);
            acc[j] = fmaf(dw1 * xd1, (float)__builtin_amdgcn_sdot4(wq1, xq1, 0, false), acc[j]);
        }
    }
    for (; b < nb; b += 8) {
        const uint8_t *p = row + (size_t)b * 34;
        const int wq = (int)ld4a2(p + 2 + 4 * l);
        const float dw = h2f(rd16(p));
#pragma unroll
        for (int j = 0; j < T; j++) {
            const size_t jb = (size_t)j * nb + b;
            const int xq = *(const int *)(yq + jb * 32 + 4 * l);
            const float xd = h2f(yd[jb]);
            acc[j] = fmaf(dw * xd, (float)__builtin_amdgcn_sdot4(wq, xq, 0, false), acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < T; j++) {
        for (int m = 32; m > 0; m >>= 1) acc[j] += __shfl_xor(acc[j], m);
        if (lane == 0) out[(size_t)j * N + n] = acc[j];
    }
}


// 1B-256. Specialized LPR=8 small-n Q8_0 matvec for K == 256 (hc_up_mv: N=8192, nb=8):
//         32 rows per 256-thread block, X (T*256 B) + Yd (T*16 B) staged in LDS once per block, 3-step shuffle reduce!
template <int T>
__global__ __launch_bounds__(256) void k_mv_q8_0_sn_k256(const uint8_t *W, size_t rb, int N, const uint16_t *yd, const int8_t *yq, float *out) {
    const int tid = threadIdx.x, r_in_blk = tid >> 3, b = tid & 7, n = blockIdx.x * 32 + r_in_blk;
    __shared__ int SX[T][64];
    __shared__ float SD[T][8];
    if (tid < T * 64) {
        const int j = tid >> 6, w = tid & 63;
        SX[j][w] = ((const int *)yq)[j * 64 + w];
    }
    if (tid < T * 8) {
        const int j = tid >> 3, bb = tid & 7;
        SD[j][bb] = h2f(yd[j * 8 + bb]);
    }
    __syncthreads();
    if (n >= N) return;
    const uint8_t *p = W + (size_t)n * rb + (size_t)b * 34;
    const float dw = h2f(rd16(p));
    int wq[8];
#pragma unroll
    for (int l = 0; l < 8; l++) wq[l] = (int)ld4a2(p + 2 + 4 * l);
    float acc[T];
#pragma unroll
    for (int j = 0; j < T; j++) {
        int isum = 0;
#pragma unroll
        for (int l = 0; l < 8; l++) isum = __builtin_amdgcn_sdot4(wq[l], SX[j][b * 8 + l], isum, false);
        acc[j] = (dw * SD[j][b]) * (float)isum;
    }
#pragma unroll
    for (int j = 0; j < T; j++) {
        acc[j] += __shfl_xor(acc[j], 4);
        acc[j] += __shfl_xor(acc[j], 2);
        acc[j] += __shfl_xor(acc[j], 1);
        if (b == 0) out[(size_t)j * N + n] = acc[j];
    }
}

// 1A-U. Session 163: load-overlapped copies of k_mv_q8_0_mw_sn<T>. Same per-thread ascending-b order and fmaf chain -> bit-identical.
//       U=2: pairs of super-iterations (b, b+32); U=4: quads (b, b+32, b+64, b+96), then pair tail, then single tail.
//       Weight loads (wq, dw) for all blocks of the group are issued before the j loop. Env SN3MW_U: 0 = baseline, 1 = default (2x, winner), 4 = 4x.
static int G_SN3MW_U = -1;
template <int T, int U>
__global__ __launch_bounds__(256) void k_mv_q8_0_mw_sn_u(const uint8_t *W, size_t rb, int K, const uint16_t *yd, const int8_t *yq, float *out, int N) {
    const int n = blockIdx.x, tid = threadIdx.x, nb = K >> 5;
    const int bg = tid >> 3, l = tid & 7, lane = tid & 63, wv = tid >> 6;
    const uint8_t *row = W + (size_t)n * rb;
    float acc[T];
#pragma unroll
    for (int j = 0; j < T; j++) acc[j] = 0.0f;
    int b = bg;
    if (U == 4) {
        for (; b + 96 < nb; b += 128) {
            int wq[4]; float dw[4];
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const uint8_t *p = row + (size_t)(b + 32 * u) * 34;
                wq[u] = (int)ld4a2(p + 2 + 4 * l);
                dw[u] = h2f(rd16(p));
            }
#pragma unroll
            for (int u = 0; u < 4; u++) {
#pragma unroll
                for (int j = 0; j < T; j++) {
                    const size_t jb = (size_t)j * nb + b + 32 * u;
                    const int xq = *(const int *)(yq + jb * 32 + 4 * l);
                    const float xd = h2f(yd[jb]);
                    acc[j] = fmaf(dw[u] * xd, (float)__builtin_amdgcn_sdot4(wq[u], xq, 0, false), acc[j]);
                }
            }
        }
    }
    for (; b + 32 < nb; b += 64) {
        int wq[2]; float dw[2];
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const uint8_t *p = row + (size_t)(b + 32 * u) * 34;
            wq[u] = (int)ld4a2(p + 2 + 4 * l);
            dw[u] = h2f(rd16(p));
        }
#pragma unroll
        for (int u = 0; u < 2; u++) {
#pragma unroll
            for (int j = 0; j < T; j++) {
                const size_t jb = (size_t)j * nb + b + 32 * u;
                const int xq = *(const int *)(yq + jb * 32 + 4 * l);
                const float xd = h2f(yd[jb]);
                acc[j] = fmaf(dw[u] * xd, (float)__builtin_amdgcn_sdot4(wq[u], xq, 0, false), acc[j]);
            }
        }
    }
    for (; b < nb; b += 32) {
        const uint8_t *p = row + (size_t)b * 34;
        const int wq = (int)ld4a2(p + 2 + 4 * l);
        const float dw = h2f(rd16(p));
#pragma unroll
        for (int j = 0; j < T; j++) {
            const int xq = *(const int *)(yq + ((size_t)j * nb + b) * 32 + 4 * l);
            const float xd = h2f(yd[(size_t)j * nb + b]);
            const int s = __builtin_amdgcn_sdot4(wq, xq, 0, false);
            acc[j] = fmaf(dw * xd, (float)s, acc[j]);
        }
    }
    __shared__ float SW[T][4];
#pragma unroll
    for (int j = 0; j < T; j++) {
        for (int m = 32; m > 0; m >>= 1) acc[j] += __shfl_xor(acc[j], m);
        if (lane == 0) SW[j][wv] = acc[j];
    }
    __syncthreads();
    if (tid < T) out[(size_t)tid * N + n] = SW[tid][0] + SW[tid][1] + SW[tid][2] + SW[tid][3];
}

static inline void sn3_q8_mv(const uint8_t *W, size_t rb, int N, int K, const uint16_t *yd, const int8_t *yq, int n, float *out) {
    if (K == 256) {
        if (n == 2) hipLaunchKernelGGL((k_mv_q8_0_sn_k256<2>), dim3((N + 31) / 32), dim3(256), 0, 0, W, rb, N, yd, yq, out);
        else if (n == 3) hipLaunchKernelGGL((k_mv_q8_0_sn_k256<3>), dim3((N + 31) / 32), dim3(256), 0, 0, W, rb, N, yd, yq, out);
        else hipLaunchKernelGGL((k_mv_q8_0_sn_k256<4>), dim3((N + 31) / 32), dim3(256), 0, 0, W, rb, N, yd, yq, out);
    } else if (N <= 512 && K >= 2048) {
        if (G_SN3MW_U < 0) G_SN3MW_U = getenv("SN3MW_U") ? atoi(getenv("SN3MW_U")) : 1;
        if (G_SN3MW_U == 4) {
            if (n == 2) hipLaunchKernelGGL((k_mv_q8_0_mw_sn_u<2, 4>), dim3(N), dim3(256), 0, 0, W, rb, K, yd, yq, out, N);
            else if (n == 3) hipLaunchKernelGGL((k_mv_q8_0_mw_sn_u<3, 4>), dim3(N), dim3(256), 0, 0, W, rb, K, yd, yq, out, N);
            else hipLaunchKernelGGL((k_mv_q8_0_mw_sn_u<4, 4>), dim3(N), dim3(256), 0, 0, W, rb, K, yd, yq, out, N);
        } else if (G_SN3MW_U != 0) {
            if (n == 2) hipLaunchKernelGGL((k_mv_q8_0_mw_sn_u<2, 2>), dim3(N), dim3(256), 0, 0, W, rb, K, yd, yq, out, N);
            else if (n == 3) hipLaunchKernelGGL((k_mv_q8_0_mw_sn_u<3, 2>), dim3(N), dim3(256), 0, 0, W, rb, K, yd, yq, out, N);
            else hipLaunchKernelGGL((k_mv_q8_0_mw_sn_u<4, 2>), dim3(N), dim3(256), 0, 0, W, rb, K, yd, yq, out, N);
        } else {
        if (n == 2) hipLaunchKernelGGL((k_mv_q8_0_mw_sn<2>), dim3(N), dim3(256), 0, 0, W, rb, K, yd, yq, out, N);
        else if (n == 3) hipLaunchKernelGGL((k_mv_q8_0_mw_sn<3>), dim3(N), dim3(256), 0, 0, W, rb, K, yd, yq, out, N);
        else hipLaunchKernelGGL((k_mv_q8_0_mw_sn<4>), dim3(N), dim3(256), 0, 0, W, rb, K, yd, yq, out, N);
        }
    } else {
        if (n == 2) hipLaunchKernelGGL((k_mv_q8_0_sn<2>), dim3((N + 3) / 4), dim3(256), 0, 0, W, rb, N, K, yd, yq, out);
        else if (n == 3) hipLaunchKernelGGL((k_mv_q8_0_sn<3>), dim3((N + 3) / 4), dim3(256), 0, 0, W, rb, N, K, yd, yq, out);
        else hipLaunchKernelGGL((k_mv_q8_0_sn<4>), dim3((N + 3) / 4), dim3(256), 0, 0, W, rb, N, K, yd, yq, out);
    }
}

// 1C. Fused small-n shared-expert gate + up + SwiGLU (N=512, K=2048, Q8_0): 1 launch instead of 3!
//     Waves 0..1 compute gate row n (16 blocks x 8 lanes = 128 threads), waves 2..3 compute up row n, thread 0..T-1 writes silu_s(g)*u!
template <int T>
__global__ __launch_bounds__(256) void k_shgu_sn(const uint8_t *Wg, const uint8_t *Wu, size_t rb,
                                                 const uint16_t *yd, const int8_t *yq, float *osw) {
    const int n = blockIdx.x, tid = threadIdx.x, is_u = tid >> 7, t128 = tid & 127;
    const int bg = t128 >> 3, l = t128 & 7, lane = tid & 63, wv = tid >> 6;
    const uint8_t *row = (is_u ? Wu : Wg) + (size_t)n * rb;
    float acc[T];
#pragma unroll
    for (int j = 0; j < T; j++) acc[j] = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; it++) {
        const int b = bg + it * 16; // nb = 64
        const uint8_t *p = row + (size_t)b * 34;
        const int wq = (int)ld4a2(p + 2 + 4 * l);
        const float dw = h2f(rd16(p));
#pragma unroll
        for (int j = 0; j < T; j++) {
            const size_t jb = (size_t)j * 64 + b;
            const int xq = *(const int *)(yq + jb * 32 + 4 * l);
            const float xd = h2f(yd[jb]);
            acc[j] = fmaf(dw * xd, (float)__builtin_amdgcn_sdot4(wq, xq, 0, false), acc[j]);
        }
    }
    __shared__ float SW[T][4];
#pragma unroll
    for (int j = 0; j < T; j++) {
        for (int m = 32; m > 0; m >>= 1) acc[j] += __shfl_xor(acc[j], m);
        if (lane == 0) SW[j][wv] = acc[j];
    }
    __syncthreads();
    if (tid < T) {
        const float g = SW[tid][0] + SW[tid][1];
        const float u = SW[tid][2] + SW[tid][3];
        osw[(size_t)tid * 512 + n] = silu_s(g) * u;
    }
}

static bool shgu_sn_try(const std::string &p, const float *X, float *osw, int n) {
    if (!sn3_on(n) || G_MUT != 0 || G_NOMM) return false;
    DW &wg = getW(p + "ffn_gate_shexp.weight"), &wu = getW(p + "ffn_up_shexp.weight");
    if (wg.t->type != 8 || wu.t->type != 8 || wg.rp || wu.rp || wg.K != 2048 || wu.K != 2048 || wg.N != 512 || wu.N != 512 || wg.rb != wu.rb) return false;
    const int nbk = n * 64;
    hipLaunchKernelGGL(k_quant_q8_0_p, dim3((nbk * 32 + 255) / 256), dim3(256), 0, 0, X, nbk, BA_D0, BA_Q);
    if (n == 2) hipLaunchKernelGGL((k_shgu_sn<2>), dim3(512), dim3(256), 0, 0, wg.d, wu.d, wg.rb, BA_D0, BA_Q, osw);
    else if (n == 3) hipLaunchKernelGGL((k_shgu_sn<3>), dim3(512), dim3(256), 0, 0, wg.d, wu.d, wg.rb, BA_D0, BA_Q, osw);
    else hipLaunchKernelGGL((k_shgu_sn<4>), dim3(512), dim3(256), 0, 0, wg.d, wu.d, wg.rb, BA_D0, BA_Q, osw);
    CK(hipGetLastError());
    return true;
}

// 2. Small-n shared-weight F32 matvec (e.g., router ffn_gate_inp N=256 K=2048): 1 row per 256-thread block.
template <int T>
__global__ __launch_bounds__(256) void k_mv_f32_sn(const float *W, int N, int K, const float *X, float *out) {
    const int n = blockIdx.x, tid = threadIdx.x, lane = tid & 63, wv = tid >> 6;
    const float4 *wf4 = (const float4 *)(W + (size_t)n * K);
    const int k4 = K >> 2;
    float acc[T];
#pragma unroll
    for (int j = 0; j < T; j++) acc[j] = 0.0f;
    for (int i = tid; i < k4; i += 256) {
        const float4 w = wf4[i];
#pragma unroll
        for (int j = 0; j < T; j++) {
            const float4 x = ((const float4 *)(X + (size_t)j * K))[i];
            acc[j] = fmaf(w.x, x.x, acc[j]);
            acc[j] = fmaf(w.y, x.y, acc[j]);
            acc[j] = fmaf(w.z, x.z, acc[j]);
            acc[j] = fmaf(w.w, x.w, acc[j]);
        }
    }
    __shared__ float SW[T][4];
#pragma unroll
    for (int j = 0; j < T; j++) {
        for (int m = 32; m > 0; m >>= 1) acc[j] += __shfl_xor(acc[j], m);
        if (lane == 0) SW[j][wv] = acc[j];
    }
    __syncthreads();
    if (tid < T) out[(size_t)tid * N + n] = SW[tid][0] + SW[tid][1] + SW[tid][2] + SW[tid][3];
}

static inline void sn3_f32_mv(const float *W, int N, int K, const float *X, int n, float *out) {
    if (n == 2) hipLaunchKernelGGL((k_mv_f32_sn<2>), dim3(N), dim3(256), 0, 0, W, N, K, X, out);
    else if (n == 3) hipLaunchKernelGGL((k_mv_f32_sn<3>), dim3(N), dim3(256), 0, 0, W, N, K, X, out);
    else hipLaunchKernelGGL((k_mv_f32_sn<4>), dim3(N), dim3(256), 0, 0, W, N, K, X, out);
}


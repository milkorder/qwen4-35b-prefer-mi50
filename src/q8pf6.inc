// q8pf6.inc - speed session 131 (2026-12-17): env Q8PF=6 (non-bit-exact prefill under llama.cpp PPL/KL floor).
// k_mm_q8_0_pf6: 128 output rows x 32 tokens per 256-thread block using gfx906 FP16 v_dot2_f32_f16 (__builtin_amdgcn_fdot2):
//  - Raw Q8_0 int8 weights (-128..127) and int8 activations (-127..127) convert 100% exactly to half2 (zero rounding, zero overflow),
//    accumulated in FP32 by v_dot2_f32_f16 (16 fdot2 + 1 FP32 fmaf = 17 VALU/token-block vs 24 VALU in pf3's 8 dot4 + 8 cvt + 8 fma).
//  - Per-block scale multiply acc[ri][j] = fmaf(dw * xd, s, acc[ri][j]) is strictly in FP32 so intermediate values never overflow FP16.
//  - 1 FP32 accumulator per (row, token) instead of 8 -> 2D register tile (2 rows x 8 tokens = 16 acc VGPRs), halving HBM weight traffic
//    and amortizing int8->half2 staging across 16 outputs/thread at high occupancy (0 spills, LDS 13,440 B).
// Host guard: K % 128 == 0 && ((N + 127) / 128) * ((n + 31) / 32) >= 180 (covers N >= 2048 at BATCH=512); smaller shapes fall back to pf3.
typedef _Float16 q8pf6_f16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint32_t q8pf6_i8x2_to_pkf16(int v, int shift) {
    const float a = (float)((v << (24 - shift)) >> 24);
    const float b = (float)((v << (16 - shift)) >> 24);
    auto h = __builtin_amdgcn_cvt_pkrtz(a, b);
    uint32_t u;
    __builtin_memcpy(&u, &h, 4);
    return u;
}

__device__ __forceinline__ float q8pf6_fdot2_u(uint32_t a, uint32_t b, float c) {
    q8pf6_f16x2 ha, hb;
    __builtin_memcpy(&ha, &a, 4);
    __builtin_memcpy(&hb, &b, 4);
    return __builtin_amdgcn_fdot2(ha, hb, c, false);
}

__global__ __launch_bounds__(256, 3) void k_mm_q8_0_pf6(
        const uint8_t *__restrict__ W, size_t rb, int N, int K,
        const uint16_t *__restrict__ yd, const int8_t *__restrict__ yq, int T,
        float *__restrict__ out) {
    const int n0 = blockIdx.x * 128, t0 = blockIdx.y * 32, tid = threadIdx.x;
    const int r = tid & 63, tg = __builtin_amdgcn_readfirstlane(tid >> 6), nb = K / 32;

    __shared__ uint32_t Wh[128][20];
    __shared__ uint32_t Xh[32][20];
    __shared__ float Wd[128];
    __shared__ float Xd[32];

    float acc0[8], acc1[8];
#pragma unroll
    for (int j = 0; j < 8; j++) { acc0[j] = 0.0f; acc1[j] = 0.0f; }

    // Weight staging: 256 threads cover 128 rows x 2 halves (16 int8 = 4 ints per thread)
    const int wr = tid >> 1, wh = tid & 1;
    const int wn = n0 + wr;
    const bool wok = wn < N;
    const uint8_t *wptr = W + (size_t)min(wn, N - 1) * rb;

    // X staging: tid < 64 covers 32 tokens x 2 halves (16 int8 = 4 ints per thread)
    const int xr = tid >> 1, xh = tid & 1;
    const int xt = t0 + xr;
    const bool xok = (tid < 64) && (xt < T);
    const int8_t *xptr = yq + (size_t)min(xt, T - 1) * nb * 32;
    const uint16_t *xdptr = yd + (size_t)min(xt, T - 1) * nb;

    // 1-block register prefetch
    int pw[4] = {0, 0, 0, 0};
    uint16_t pwd = 0;
    int px[4] = {0, 0, 0, 0};
    uint16_t pxd = 0;

#define Q8PF6_LOAD(B) { \
        const uint8_t *p = wptr + (size_t)(B) * 34; \
        if (wh == 0) pwd = rd16(p); \
        const uint16_t *q16 = (const uint16_t *)(p + 2 + wh * 16); \
        _Pragma("unroll") for (int l = 0; l < 4; l++) pw[l] = (int)((uint32_t)q16[2 * l] | ((uint32_t)q16[2 * l + 1] << 16)); \
        if (tid < 64) { \
            const int4 xv = *(const int4 *)(xptr + (size_t)(B) * 32 + xh * 16); \
            px[0] = xv.x; px[1] = xv.y; px[2] = xv.z; px[3] = xv.w; \
            if (xh == 0) pxd = xdptr[B]; \
        } \
    }

#define Q8PF6_STORE() { \
        uint4 *wd4 = (uint4 *)&Wh[wr][wh * 8]; \
        if (wok) { \
            wd4[0] = make_uint4(q8pf6_i8x2_to_pkf16(pw[0], 0), q8pf6_i8x2_to_pkf16(pw[0], 16), \
                                q8pf6_i8x2_to_pkf16(pw[1], 0), q8pf6_i8x2_to_pkf16(pw[1], 16)); \
            wd4[1] = make_uint4(q8pf6_i8x2_to_pkf16(pw[2], 0), q8pf6_i8x2_to_pkf16(pw[2], 16), \
                                q8pf6_i8x2_to_pkf16(pw[3], 0), q8pf6_i8x2_to_pkf16(pw[3], 16)); \
            if (wh == 0) Wd[wr] = h2f(pwd); \
        } else { \
            wd4[0] = make_uint4(0u, 0u, 0u, 0u); wd4[1] = make_uint4(0u, 0u, 0u, 0u); \
            if (wh == 0) Wd[wr] = 0.0f; \
        } \
        if (tid < 64) { \
            uint4 *xd4 = (uint4 *)&Xh[xr][xh * 8]; \
            if (xok) { \
                xd4[0] = make_uint4(q8pf6_i8x2_to_pkf16(px[0], 0), q8pf6_i8x2_to_pkf16(px[0], 16), \
                                    q8pf6_i8x2_to_pkf16(px[1], 0), q8pf6_i8x2_to_pkf16(px[1], 16)); \
                xd4[1] = make_uint4(q8pf6_i8x2_to_pkf16(px[2], 0), q8pf6_i8x2_to_pkf16(px[2], 16), \
                                    q8pf6_i8x2_to_pkf16(px[3], 0), q8pf6_i8x2_to_pkf16(px[3], 16)); \
                if (xh == 0) Xd[xr] = h2f(pxd); \
            } else { \
                xd4[0] = make_uint4(0u, 0u, 0u, 0u); xd4[1] = make_uint4(0u, 0u, 0u, 0u); \
                if (xh == 0) Xd[xr] = 0.0f; \
            } \
        } \
    }

    Q8PF6_LOAD(0);
    Q8PF6_STORE();
    __syncthreads();

    for (int b = 0; b < nb; b++) {
        const bool more = (b + 1 < nb);
        if (more) Q8PF6_LOAD(b + 1);

        const float dw0 = Wd[r], dw1 = Wd[r + 64];
        float s0[8], s1[8];
#pragma unroll
        for (int j = 0; j < 8; j++) { s0[j] = 0.0f; s1[j] = 0.0f; }

        // Process 16 half2s in 4 chunks of 4 (uint4 ds_read_b128) to keep VGPRs low (<= 64 VGPR -> 4 waves/SIMD!)
#pragma unroll 1
        for (int ck = 0; ck < 4; ck++) {
            const uint4 wa = *(const uint4 *)&Wh[r][ck * 4];
            const uint4 wb = *(const uint4 *)&Wh[r + 64][ck * 4];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const uint4 xv = *(const uint4 *)&Xh[tg * 8 + j][ck * 4];
                s0[j] = q8pf6_fdot2_u(wa.x, xv.x, s0[j]);
                s0[j] = q8pf6_fdot2_u(wa.y, xv.y, s0[j]);
                s0[j] = q8pf6_fdot2_u(wa.z, xv.z, s0[j]);
                s0[j] = q8pf6_fdot2_u(wa.w, xv.w, s0[j]);
                s1[j] = q8pf6_fdot2_u(wb.x, xv.x, s1[j]);
                s1[j] = q8pf6_fdot2_u(wb.y, xv.y, s1[j]);
                s1[j] = q8pf6_fdot2_u(wb.z, xv.z, s1[j]);
                s1[j] = q8pf6_fdot2_u(wb.w, xv.w, s1[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float xd = Xd[tg * 8 + j];
            acc0[j] = fmaf(dw0 * xd, s0[j], acc0[j]);
            acc1[j] = fmaf(dw1 * xd, s1[j], acc1[j]);
        }

        __syncthreads();
        if (more) { Q8PF6_STORE(); __syncthreads(); }
    }
#undef Q8PF6_LOAD
#undef Q8PF6_STORE

    if (n0 + r < N) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int tt = t0 + tg * 8 + j;
            if (tt < T) out[(size_t)tt * N + n0 + r] = acc0[j];
        }
    }
    if (n0 + r + 64 < N) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int tt = t0 + tg * 8 + j;
            if (tt < T) out[(size_t)tt * N + n0 + r + 64] = acc1[j];
        }
    }
}

// kernels.hip - Inference MI50 step 8: first HIP kernels for gfx906 (decode, one token), checked against the CPU reference.
// First version: correct and simple. Float accumulation order mirrors the CPU reference (full.cpp, = llama.cpp CPU AVX2 order),
// integer parts are exact, so outputs are expected to be bit-identical. Build: hipcc --offload-arch=gfx906 -O2 -ffp-contract=off
#include <hip/hip_runtime.h>
#include "gguf.h"
#include <cmath>
#include <algorithm>
#include <string>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(4); } } while (0)
extern "C" { int R_map_type(int); void R_rms(int, float *, const float *, const float *, float); void R_linear(int, const uint8_t *, long, long, const float *, float *);
             void R_q80(const float *, int, uint16_t *, int8_t *); void R_q8K(const float *, int, float *, int8_t *, int16_t *); }

// ------------------------------------------------------------------ device helpers
__device__ __forceinline__ float h2f(uint16_t h) { _Float16 v; __builtin_memcpy(&v, &h, 2); return (float)v; }
__device__ __forceinline__ uint16_t f2h(float f) { _Float16 v = (_Float16)f; uint16_t h; __builtin_memcpy(&h, &v, 2); return h; }
__device__ __forceinline__ uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
__device__ __forceinline__ float hsum8(const float *a) { float r[4]; for (int j = 0; j < 4; j++) r[j] = a[4 + j] + a[j]; r[0] += r[2]; r[1] += r[3]; return r[0] + r[1]; }
__device__ __forceinline__ int nearest_int(float f) { float v = f + 12582912.f; int i = __float_as_int(v); return (i & 0x007fffff) - 0x00400000; }
__device__ __forceinline__ void scale_min_k4(const uint8_t *s, int j, int &sc, int &mn) {
    if (j < 4) { sc = s[j] & 63; mn = s[j + 4] & 63; } else { sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); } }

// ------------------------------------------------------------------ RMSNorm: one block (256 threads) per row; sum of float squares in double (as the reference)
__global__ void k_rms(const float *x, const float *w, float *y, int n, float eps, int mut) {
    const float *xr = x + (size_t)blockIdx.x * n; float *yr = y + (size_t)blockIdx.x * n; const float *wr = w ? w + (size_t)blockIdx.x * n : nullptr;
    __shared__ double S[256]; double s = 0;
    for (int i = threadIdx.x; i < n; i += 256) s += (double)(xr[i] * xr[i]);
    S[threadIdx.x] = s; __syncthreads();
    for (int k = 128; k > 0; k >>= 1) { if (threadIdx.x < k) S[threadIdx.x] += S[threadIdx.x + k]; __syncthreads(); }
    float mean = (float)(S[0] / (double)n);
    float scale = __fdiv_rn(1.0f, sqrtf(mean + (mut == 3 ? eps * 10.f : eps)));
    for (int i = threadIdx.x; i < n; i += 256) yr[i] = wr ? (xr[i] * scale) * wr[i] : xr[i] * scale;
}
// ------------------------------------------------------------------ activation quantisation (bit-exact copies of quantize_row_q8_0 AVX2 / quantize_row_q8_K_ref)
__global__ void k_quant_q8_0(const float *x, int nblk, uint16_t *d, int8_t *q) {
    int b = blockIdx.x * blockDim.x + threadIdx.x; if (b >= nblk) return;
    const float *xb = x + (size_t)b * 32; float mx = 0; for (int i = 0; i < 32; i++) mx = fmaxf(mx, fabsf(xb[i]));
    d[b] = f2h(__fdiv_rn(mx, 127.f)); float id = mx != 0.0f ? __fdiv_rn(127.f, mx) : 0.0f;
    for (int i = 0; i < 32; i++) q[(size_t)b * 32 + i] = (int8_t)rintf(xb[i] * id);
}
__global__ void k_quant_q8_K(const float *x, int nblk, float *d, int8_t *q, int16_t *bs, int mut) {
    int b = blockIdx.x * blockDim.x + threadIdx.x; if (b >= nblk) return;
    const float *xb = x + (size_t)b * 256; int8_t *qb = q + (size_t)b * 256; float mx = 0, amax = 0;
    for (int j = 0; j < 256; j++) { float ax = fabsf(xb[j]); if (ax > amax) { amax = ax; mx = xb[j]; } }
    if (amax == 0.0f) { d[b] = 0; for (int j = 0; j < 256; j++) qb[j] = 0; for (int j = 0; j < 16; j++) bs[b * 16 + j] = 0; return; }
    float iscale = __fdiv_rn(-127.f, mx);
    for (int j = 0; j < 256; j++) { int v = mut == 2 ? (int)(iscale * xb[j]) : nearest_int(iscale * xb[j]); qb[j] = (int8_t)min(127, v); }
    for (int j = 0; j < 16; j++) { int s = 0; for (int i = 0; i < 16; i++) s += qb[j * 16 + i]; bs[b * 16 + j] = (int16_t)s; }
    d[b] = __fdiv_rn(1.0f, iscale);
}
// ------------------------------------------------------------------ matrix-vector kernels. grid = (rows N, slots). slot s uses expert ids[s] (or 0) and activation s*xs.
// One 64-wide wavefront per output row: exact integer partial sums in parallel, then the reference's float accumulation order.
__global__ void k_mv_q8_0(const uint8_t *W, size_t rb, size_t estride, int N, int K, const uint16_t *yd, const int8_t *yq, int xs, const int *ids, float *out) {
    int n = blockIdx.x, s = blockIdx.y; int e = ids ? ids[s] : 0; const uint8_t *row = W + (size_t)e * estride + (size_t)n * rb;
    yd += (size_t)s * (xs / 32); yq += (size_t)s * xs; int nb = K / 32;
    __shared__ int S[256 * 8]; __shared__ float A[8];
    for (int t = threadIdx.x; t < nb * 8; t += 64) { int b = t >> 3, l = t & 7; const int8_t *wq = (const int8_t *)(row + b * 34 + 2); const int8_t *q = yq + b * 32; int v = 0;
        for (int i = 4 * l; i < 4 * l + 4; i++) v += (int)wq[i] * (int)q[i]; S[t] = v; }
    __syncthreads();
    if (threadIdx.x < 8) { int l = threadIdx.x; float acc = 0; for (int b = 0; b < nb; b++) { float d = h2f(rd16(row + b * 34)) * h2f(yd[b]); acc = fmaf(d, (float)S[b * 8 + l], acc); } A[l] = acc; }
    __syncthreads();
    if (threadIdx.x == 0) out[(size_t)s * N + n] = hsum8(A);
}
__global__ void k_mv_q45k(int q5, const uint8_t *W, size_t rb, size_t estride, int N, int K, const float *yd, const int8_t *yq, const int16_t *ybs, int xs, const int *ids, float *out, int mut) {
    int n = blockIdx.x, s = blockIdx.y; int e = ids ? ids[s] : 0; const uint8_t *row = W + (size_t)e * estride + (size_t)n * rb;
    yd += (size_t)s * (xs / 256); yq += (size_t)s * xs; ybs += (size_t)s * (xs / 16);
    int nb = K / 256, bpb = q5 ? 176 : 144;
    __shared__ int SI[32 * 8]; __shared__ int PR[32 * 4]; __shared__ float A[8], AM[4], SM;
    for (int t = threadIdx.x; t < nb * 8; t += 64) {
        int i = t >> 3, l = t & 7; const uint8_t *xb = row + i * bpb; const uint8_t *qs = xb + (q5 ? 48 : 16), *qh = xb + 16; const int8_t *q8 = yq + i * 256;
        int sumi = 0;
        for (int j = 0; j < 4; j++) {
            int lo = 0, hi = 0;
            for (int ee = 4 * l; ee < 4 * l + 4; ee++) {
                int ql = qs[j * 32 + ee] & 0xF, qhh = qs[j * 32 + ee] >> 4;
                if (q5) { ql |= ((qh[ee] >> (2 * j)) & 1) << 4; qhh |= ((qh[ee] >> (2 * j + 1)) & 1) << 4; }
                lo += ql * q8[j * 64 + ee]; hi += qhh * q8[j * 64 + 32 + ee];
            }
            int sc0, mn0, sc1, mn1; scale_min_k4(xb + 4, 2 * j, sc0, mn0); scale_min_k4(xb + 4, 2 * j + 1, sc1, mn1);
            sumi += mut == 1 ? sc1 * lo + sc0 * hi : sc0 * lo + sc1 * hi;
        }
        SI[t] = sumi;
        if (l < 4) { int m = l, sa, ma, sb, mb; scale_min_k4(xb + 4, 2 * m, sa, ma); scale_min_k4(xb + 4, 2 * m + 1, sb, mb);
            int s0 = ybs[i * 16 + 4 * m] + ybs[i * 16 + 4 * m + 1], s1 = ybs[i * 16 + 4 * m + 2] + ybs[i * 16 + 4 * m + 3]; PR[i * 4 + m] = ma * s0 + mb * s1; }
    }
    __syncthreads();
    int tid = threadIdx.x;
    if (tid < 8) { float acc = 0; for (int i = 0; i < nb; i++) { float d = yd[i] * h2f(rd16(row + i * bpb)); acc = fmaf(d, (float)SI[i * 8 + tid], acc); } A[tid] = acc; }
    else if (!q5 && tid < 12) { int m = tid - 8; float a = 0; for (int i = 0; i < nb; i++) { float dmin = -yd[i] * h2f(rd16(row + i * bpb + 2)); a = fmaf(dmin, (float)PR[i * 4 + m], a); } AM[m] = a; }
    else if (q5 && tid == 8) { float a = 0; for (int i = 0; i < nb; i++) { float dmin = -yd[i] * h2f(rd16(row + i * bpb + 2)); int hs = (PR[i * 4] + PR[i * 4 + 1]) + (PR[i * 4 + 2] + PR[i * 4 + 3]); a = fmaf(dmin, (float)hs, a); } SM = a; }
    __syncthreads();
    if (tid == 0) { float r; if (!q5) { float a0 = AM[0] + AM[2], a1 = AM[1] + AM[3]; r = hsum8(A) + (a0 + a1); } else r = hsum8(A) + SM; out[(size_t)s * N + n] = r; }
}
__global__ void k_mv_q6k(const uint8_t *W, size_t rb, size_t estride, int N, int K, const float *yd, const int8_t *yq, int xs, const int *ids, float *out) {
    int n = blockIdx.x, s = blockIdx.y; int e = ids ? ids[s] : 0; const uint8_t *row = W + (size_t)e * estride + (size_t)n * rb;
    yd += (size_t)s * (xs / 256); yq += (size_t)s * xs; int nb = K / 256;
    __shared__ int IS[32];
    if (threadIdx.x < nb) IS[threadIdx.x] = 0; __syncthreads();
    for (int t = threadIdx.x; t < nb * 8; t += 64) {
        int i = t >> 3, c = t & 7; const uint8_t *xb = row + i * 210; const int8_t *q8 = yq + i * 256; int v = 0;
        for (int jj = 0; jj < 32; jj++) {
            int j = c * 32 + jj, h = j >> 7, r = j & 127, qu = r >> 5, l = r & 31, is = l >> 4;
            const uint8_t *QL = xb + 64 * h, *QH = xb + 128 + 32 * h; const int8_t *SC = (const int8_t *)(xb + 192) + 8 * h;
            int q;
            if (qu == 0) q = (QL[l] & 0xF) | (((QH[l] >> 0) & 3) << 4);
            else if (qu == 1) q = (QL[l + 32] & 0xF) | (((QH[l] >> 2) & 3) << 4);
            else if (qu == 2) q = (QL[l] >> 4) | (((QH[l] >> 4) & 3) << 4);
            else q = (QL[l + 32] >> 4) | (((QH[l] >> 6) & 3) << 4);
            v += (int)SC[is + 2 * qu] * (q - 32) * (int)q8[j];
        }
        atomicAdd(&IS[i], v);
    }
    __syncthreads();
    if (threadIdx.x == 0) { float acc = 0; for (int i = 0; i < nb; i++) acc = fmaf(yd[i] * h2f(rd16(row + i * 210 + 208)), (float)IS[i], acc); out[(size_t)s * N + n] = acc; }
}
// F32 / BF16 rows. N==1 F32 uses ggml_vec_dot_f32's 4x8 accumulators; otherwise the 8-lane dot8; BF16 rounds the activation to bf16 first.
__device__ __forceinline__ float bf16r(float f) { unsigned u = __float_as_uint(f); u += 0x7fff + ((u >> 16) & 1); return __uint_as_float((u >> 16) << 16); }
__global__ void k_mv_f(int bf, const uint8_t *W, int N, int K, const float *x, float *out) {
    int n = blockIdx.x; __shared__ float S[32]; int tid = threadIdx.x;
    const float *wf = (const float *)W + (size_t)n * K; const uint16_t *wb = (const uint16_t *)W + (size_t)n * K;
    if (!bf && N == 1) {
        if (tid < 32) { int j = tid >> 3, l = tid & 7; float a = 0; for (int i = 0; i < K; i += 32) a = fmaf(wf[i + j * 8 + l], x[i + j * 8 + l], a); S[tid] = a; }
        __syncthreads();
        if (tid == 0) { float s0[8]; for (int l = 0; l < 8; l++) { float a0 = S[l] + S[16 + l], a1 = S[8 + l] + S[24 + l]; s0[l] = a0 + a1; }
            float t0[4]; for (int j = 0; j < 4; j++) t0[j] = s0[j] + s0[4 + j]; out[n] = (t0[0] + t0[1]) + (t0[2] + t0[3]); }
        return;
    }
    if (tid < 8) { float a = 0; for (int i = 0; i < K; i += 8) { float w = bf ? __uint_as_float((unsigned)wb[i + tid] << 16) : wf[i + tid]; float xv = bf ? bf16r(x[i + tid]) : x[i + tid]; a = fmaf(w, xv, a); } S[tid] = a; }
    __syncthreads();
    if (tid == 0) out[n] = hsum8(S);
}


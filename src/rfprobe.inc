// rfprobe.inc - speed session 107 (2026-12-17): TIMING-ONLY probe of k_mv_f_l_route2 (RFUSE=2), env RFPROBE=1 (default 0), binary q35e_rfprobe, never served.
// k_mv_f_l_route2p = k_mv_f_l_route2 with the same loads, the same 8-lane fmaf chain, the same hsum8, counter, fences and rf2_body, so outputs
// are unchanged; added: wall_clock64() (s_memrealtime, device-wide constant clock) stamps by thread 0, a few atomics on a 16-slot device array
// RFP_R, one __threadfence after them, and one __syncthreads after rf2_body. Purpose: split the ~38 us/call between the logits half and the tail.
// Slots: 0 = max(~t0) (min block start), 1 = max t0, 2 = sum(t1 - t0) x + chunk 0 staged, 3 = sum(t2 - t1) chain loop, 4 = sum(t3 - t2) hsum/store/
// fence, 5 = max t3, 6 = sum(t4 - minstart) logits half wall, 7 = sum(t5 - t4) tail, 8 = sum(start spread), 9 = sum(t5 - minstart), 10 = calls,
// 11 = sum(t4 - max t3) counter hand-off. Slots 0, 1, 5 are reset by the last block each call.
static int G_RFPROBE = 0; static unsigned long long *RFP_R = nullptr;
__global__ __launch_bounds__(256) void k_mv_f_l_route2p(const float *W, int N, int K, const float *x, float *out, int *cnt, float *PRg, int *topk, float *wn, int mut, unsigned long long *R) {
    const unsigned long long t0 = wall_clock64();
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, tid = threadIdx.x; int n = blockIdx.x * 4 + wv; const bool ok = n < N; if (!ok) n = N - 1;
    __shared__ float4 XS4[512]; __shared__ float4 WC4[4][128]; __shared__ float S[4][8]; __shared__ int LAST;
    const float4 *x4 = (const float4 *)x, *w4 = (const float4 *)(W + (size_t)n * K); const int K4 = K >> 2;
    for (int i = tid; i < K4; i += 256) XS4[i] = x4[i];
    const float *XS = (const float *)XS4, *WC = (const float *)WC4[wv];
    float a = 0; unsigned long long t1 = 0;
    for (int c0 = 0; c0 < K; c0 += 512) {
        const float4 *src = w4 + (c0 >> 2);
        WC4[wv][lane] = src[lane]; WC4[wv][lane + 64] = src[lane + 64];
        __syncthreads();
        if (c0 == 0) t1 = wall_clock64();
        if (lane < 8) for (int i = 0; i < 512; i += 8) a = fmaf(WC[i + lane], XS[c0 + i + lane], a);
        __syncthreads();
    }
    const unsigned long long t2 = wall_clock64();
    if (lane < 8) S[wv][lane] = a;
    __syncthreads();
    if (lane == 0 && ok) out[n] = hsum8(S[wv]);
    __threadfence();
    __syncthreads();
    if (tid == 0) { const unsigned long long t3 = wall_clock64();
        atomicMax(R + 0, ~t0); atomicMax(R + 1, t0); atomicAdd(R + 2, t1 - t0); atomicAdd(R + 3, t2 - t1); atomicAdd(R + 4, t3 - t2); atomicMax(R + 5, t3);
        __threadfence();
        const int old = atomicAdd(cnt, 1); LAST = (old == (int)gridDim.x - 1); }
    __syncthreads();
    if (!LAST) return;
    const unsigned long long t4 = wall_clock64();
    if (tid == 0) atomicExch(cnt, 0);
    __threadfence();
    const float lg = __hip_atomic_load(out + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __shared__ float L[256], P[256], WM[4], INV; __shared__ float WV[8][4]; __shared__ int WI[8][4];
    rf2_body(lg, PRg, topk, wn, mut, L, P, WM, &INV, WV, WI);
    __syncthreads();
    if (tid == 0) { const unsigned long long t5 = wall_clock64();
        const unsigned long long mn = ~atomicAdd(R + 0, 0ULL), mx = atomicAdd(R + 1, 0ULL), l3 = atomicAdd(R + 5, 0ULL);
        atomicAdd(R + 6, t4 - mn); atomicAdd(R + 7, t5 - t4); atomicAdd(R + 8, mx - mn); atomicAdd(R + 9, t5 - mn); atomicAdd(R + 10, 1ULL); atomicAdd(R + 11, t4 - l3);
        atomicExch(R + 0, 0ULL); atomicExch(R + 1, 0ULL); atomicExch(R + 5, 0ULL); }
}
static void rfprobe_report() { if (!G_RFPROBE || !RFP_R) return; unsigned long long h[16]; CK(hipDeviceSynchronize()); CK(hipMemcpy(h, RFP_R, sizeof h, hipMemcpyDeviceToHost));
    int khz = 0; CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0)); const double c = h[10] ? (double)h[10] : 1.0, u = 1e3 / (khz ? khz : 1);
    printf("RFPROBE calls %llu clock %d kHz | per call us: logits half wall (first block start -> last block past counter) %.2f; tail rf2_body %.2f; in-kernel span %.2f; block start spread %.2f; latest block at counter -> last block past counter %.2f | per block mean us: x + chunk0 staged %.2f; chain loop (4 chunks) %.2f; hsum/store/fence %.2f\n",
        h[10], khz, h[6] * u / c, h[7] * u / c, h[9] * u / c, h[8] * u / c, h[11] * u / c, h[2] * u / (c * 64), h[3] * u / (c * 64), h[4] * u / (c * 64)); }

// ---- session 108 (2026-12-17): RFPROBE=2 stamps inside the router tail. rf2_body2 = rf2_body copied line for line, plus wall_clock64() stamps by
// thread 0 only (other threads unchanged). k_mv_f_l_route2p2 = k_mv_f_l_route2p with the t4 stamp moved before the counter reset + logit load and
// rf2_body2 instead of rf2_body. Slots 12..23 of RFP_R (32 slots when RFPROBE=2):
// 12 sum(TS1 - t4) counter reset + fence + glc logit load + L store + max reduction (shuffle + 4 waves); 13 sum(TS2 - TS1) expf x8 + hsum8 + 32-double
// sum + INV + barrier + inv read + PRg store; 14..21 sum(round k); 22 sum(TS11 - TS10) thread-0 double sum of 8 + 8 divides + stores; 23 sum(t5 - TS11).
__device__ __forceinline__ void rf2_body2(const float x, float *PRg, int *topk, float *wn, int mut, float *L, float *P, float *WM, float *INVp, float (*WV)[4], int (*WI)[4], unsigned long long *TS) {
    const int t = threadIdx.x, w = t >> 6, l = t & 63;
    L[t] = x;
    float m = (x != x) ? -INFINITY : x;
    for (int o = 32; o > 0; o >>= 1) { const float b = __shfl_down(m, o); if (l + o < 64) m = (m < b) ? b : m; }
    if (l == 0) WM[w] = m;
    __syncthreads();
    float MX = WM[0]; for (int k = 1; k < 4; k++) MX = (MX < WM[k]) ? WM[k] : MX;
    if (t == 0) TS[1] = wall_clock64();
    if (w == 0) {
        double gs = 0.0;
        if (t < 32) { float v[8]; for (int q = 0; q < 8; q++) { v[q] = v_expf_s(L[t * 8 + q] - MX); P[t * 8 + q] = v[q]; } gs = (double)hsum8(v); }
        double sum = 0; for (int g = 0; g < 32; g++) sum += __shfl(gs, g);
        if (t == 0) *INVp = (float)(1.0 / sum);
    }
    __syncthreads();
    const float inv = *INVp;
    PRg[t] = P[t] * inv;
    const int e = (l << 2) | w; const float pe = P[e] * inv; bool used = false;
    int tk[8]; float tv[8];
    if (t == 0) TS[2] = wall_clock64();
    for (int k = 0; k < 8; k++) {
        float v = pe; int i = used ? -1 : e;
        for (int o = 32; o > 0; o >>= 1) { const float bv = __shfl_down(v, o); const int bi = __shfl_down(i, o); if (l < o) rf2_op(v, i, bv, bi); }
        if (l == 0) { WV[k][w] = v; WI[k][w] = i; }
        __syncthreads();
        float v0 = WV[k][0], v1 = WV[k][1]; int i0 = WI[k][0], i1 = WI[k][1];
        rf2_op(v0, i0, WV[k][2], WI[k][2]); rf2_op(v1, i1, WV[k][3], WI[k][3]); rf2_op(v0, i0, v1, i1);
        tk[k] = i0; tv[k] = v0; if (i0 == e) used = true;
        if (t == 0) TS[3 + k] = wall_clock64();
    }
    if (t == 0) { double sd = 0; for (int k = 0; k < 8; k++) sd += tv[k];
        float s = (float)sd; s = (s < 6.103515625e-5f) ? 6.103515625e-5f : s;
        for (int k = 0; k < 8; k++) { topk[k] = tk[k]; wn[k] = mut == 8 ? tv[k] : __fdiv_rn(tv[k], s); } }
    if (t == 0) TS[11] = wall_clock64();
}
__global__ __launch_bounds__(256) void k_mv_f_l_route2p2(const float *W, int N, int K, const float *x, float *out, int *cnt, float *PRg, int *topk, float *wn, int mut, unsigned long long *R) {
    const unsigned long long t0 = wall_clock64();
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, tid = threadIdx.x; int n = blockIdx.x * 4 + wv; const bool ok = n < N; if (!ok) n = N - 1;
    __shared__ float4 XS4[512]; __shared__ float4 WC4[4][128]; __shared__ float S[4][8]; __shared__ int LAST; __shared__ unsigned long long TS[12];
    const float4 *x4 = (const float4 *)x, *w4 = (const float4 *)(W + (size_t)n * K); const int K4 = K >> 2;
    for (int i = tid; i < K4; i += 256) XS4[i] = x4[i];
    const float *XS = (const float *)XS4, *WC = (const float *)WC4[wv];
    float a = 0; unsigned long long t1 = 0;
    for (int c0 = 0; c0 < K; c0 += 512) {
        const float4 *src = w4 + (c0 >> 2);
        WC4[wv][lane] = src[lane]; WC4[wv][lane + 64] = src[lane + 64];
        __syncthreads();
        if (c0 == 0) t1 = wall_clock64();
        if (lane < 8) for (int i = 0; i < 512; i += 8) a = fmaf(WC[i + lane], XS[c0 + i + lane], a);
        __syncthreads();
    }
    const unsigned long long t2 = wall_clock64();
    if (lane < 8) S[wv][lane] = a;
    __syncthreads();
    if (lane == 0 && ok) out[n] = hsum8(S[wv]);
    __threadfence();
    __syncthreads();
    if (tid == 0) { const unsigned long long t3 = wall_clock64();
        atomicMax(R + 0, ~t0); atomicMax(R + 1, t0); atomicAdd(R + 2, t1 - t0); atomicAdd(R + 3, t2 - t1); atomicAdd(R + 4, t3 - t2); atomicMax(R + 5, t3);
        __threadfence();
        const int old = atomicAdd(cnt, 1); LAST = (old == (int)gridDim.x - 1); }
    __syncthreads();
    if (!LAST) return;
    const unsigned long long t4 = wall_clock64();
    if (tid == 0) atomicExch(cnt, 0);
    __threadfence();
    const float lg = __hip_atomic_load(out + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __shared__ float L[256], P[256], WM[4], INV; __shared__ float WV[8][4]; __shared__ int WI[8][4];
    rf2_body2(lg, PRg, topk, wn, mut, L, P, WM, &INV, WV, WI, TS);
    __syncthreads();
    if (tid == 0) { const unsigned long long t5 = wall_clock64();
        const unsigned long long mn = ~atomicAdd(R + 0, 0ULL), mx = atomicAdd(R + 1, 0ULL), l3 = atomicAdd(R + 5, 0ULL);
        atomicAdd(R + 6, t4 - mn); atomicAdd(R + 7, t5 - t4); atomicAdd(R + 8, mx - mn); atomicAdd(R + 9, t5 - mn); atomicAdd(R + 10, 1ULL); atomicAdd(R + 11, t4 - l3);
        atomicAdd(R + 12, TS[1] - t4); atomicAdd(R + 13, TS[2] - TS[1]);
        for (int k = 0; k < 8; k++) atomicAdd(R + 14 + k, TS[3 + k] - TS[2 + k]);
        atomicAdd(R + 22, TS[11] - TS[10]); atomicAdd(R + 23, t5 - TS[11]);
        atomicExch(R + 0, 0ULL); atomicExch(R + 1, 0ULL); atomicExch(R + 5, 0ULL); }
}
static void rfprobe2_report() { if (G_RFPROBE != 2 || !RFP_R) return; unsigned long long h[32]; CK(hipDeviceSynchronize()); CK(hipMemcpy(h, RFP_R, sizeof h, hipMemcpyDeviceToHost));
    int khz = 0; CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0)); const double c = h[10] ? (double)h[10] : 1.0, u = 1e3 / (khz ? khz : 1);
    double tk = 0; for (int k = 0; k < 8; k++) tk += h[14 + k] * u / c;
    printf("RFPROBE2 calls %llu | tail total %.2f us | 1 load+max %.2f | 2 expf+softmax sum %.2f | 3 top-8 rounds %.2f (per round:", h[10], h[7] * u / c, h[12] * u / c, h[13] * u / c, tk);
    for (int k = 0; k < 8; k++) printf(" %.2f", h[14 + k] * u / c);
    printf(") | 4 final sum+divides+stores %.2f | after body %.2f\n", h[22] * u / c, h[23] * u / c); }

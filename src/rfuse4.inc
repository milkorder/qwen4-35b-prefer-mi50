// rfuse4.inc - speed session 67 (2026-12-17): fused decode router logits + router, env RFUSE=4 (= k_mv_f_l_route2 with all row loads issued first).
// k_mv_f_l_route2 (RFUSE=2) loads each 512-float chunk of the row (2 float4 per lane), waits, stages it, runs 64 chain steps, then loads the
// next chunk: 4 serialized global-memory round trips per wave. k_mv_f_l_route4 issues all 8 float4 loads of the row up front (32 VGPRs),
// then per chunk only stores to LDS + barrier + the SAME chain (same operands, same order, accumulator carried across chunks), same hsum8,
// same router tail (rf2_body) -> bit-identical.
__global__ __launch_bounds__(256) void k_mv_f_l_route4(const float *W, int N, int K, const float *x, float *out, int *cnt, float *PRg, int *topk, float *wn, int mut) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, tid = threadIdx.x; int n = blockIdx.x * 4 + wv; const bool ok = n < N; if (!ok) n = N - 1;
    __shared__ float4 XS4[512]; __shared__ float4 WC4[4][128]; __shared__ float S[4][8]; __shared__ int LAST;
    const float4 *x4 = (const float4 *)x, *w4 = (const float4 *)(W + (size_t)n * K); const int K4 = K >> 2;   // K == 2048 (host-checked)
    float4 rw[8];
#pragma unroll
    for (int c = 0; c < 4; c++) { rw[2 * c] = w4[c * 128 + lane]; rw[2 * c + 1] = w4[c * 128 + lane + 64]; }
    for (int i = tid; i < K4; i += 256) XS4[i] = x4[i];
#pragma unroll
    for (int k = 0; k < 8; k++) asm volatile("" : "+v"(rw[k].x), "+v"(rw[k].y), "+v"(rw[k].z), "+v"(rw[k].w));   // keep the 8 row loads issued up front and live in VGPRs (no re-load / scratch)
    const float *XS = (const float *)XS4, *WC = (const float *)WC4[wv];
    float a = 0;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        WC4[wv][lane] = rw[2 * c]; WC4[wv][lane + 64] = rw[2 * c + 1];
        __syncthreads();
        const int c0 = c * 512;
        if (lane < 8) for (int i = 0; i < 512; i += 8) a = fmaf(WC[i + lane], XS[c0 + i + lane], a);
        __syncthreads();
    }
    if (lane < 8) S[wv][lane] = a;
    __syncthreads();
    if (lane == 0 && ok) out[n] = hsum8(S[wv]);
    // ---- router tail (same as k_mv_f_l_route2)
    __threadfence();
    __syncthreads();
    if (tid == 0) { const int old = atomicAdd(cnt, 1); LAST = (old == (int)gridDim.x - 1); }
    __syncthreads();
    if (!LAST) return;
    if (tid == 0) atomicExch(cnt, 0);
    __threadfence();
    const float lg = __hip_atomic_load(out + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __shared__ float L[256], P[256], WM[4], INV; __shared__ float WV[8][4]; __shared__ int WI[8][4];
    rf2_body(lg, PRg, topk, wn, mut, L, P, WM, &INV, WV, WI);
}

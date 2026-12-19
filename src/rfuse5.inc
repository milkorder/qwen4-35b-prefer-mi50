// rfuse5.inc - speed session 99 (2026-12-17): fused decode router logits + router, env RFUSE=5 (= k_mv_f_l_route2 with transposed LDS staging).
// k_mv_f_l_route2: lanes 0..7 of each wave run the 8 serial chains a_l = fmaf(W[i + l], x[i + l], a_l), i = 0, 8, ..., 2040 (256 dependent steps
// each), reading both operands from LDS with stride-8 ds_read2_b32 (ISA: 16 ds_read2 + 8 waits per 16 steps -> ~128 LDS waits on the chain).
// k_mv_f_l_route5: x and each 512-float row chunk are staged TRANSPOSED (XT[l][j] = x[8j + l], WT[l][j] = W[c0 + 8j + l], row stride 260 / 68
// floats: 16-byte aligned, and 8 lanes x 4 dwords hit 32 different banks), so lane l reads its next 4 chain operands with one ds_read_b128 each
// and 16 steps need 4 + 4 reads and one wait. Same operands in the same order per chain, same hsum8, same router tail (rf2_body), same counter
// with gridDim.x = 64 -> bit-identical.
__global__ __launch_bounds__(256) void k_mv_f_l_route5(const float *W, int N, int K, const float *x, float *out, int *cnt, float *PRg, int *topk, float *wn, int mut) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, tid = threadIdx.x; int n = blockIdx.x * 4 + wv; const bool ok = n < N; if (!ok) n = N - 1;
    __shared__ float4 XT4[8][65]; __shared__ float4 WT4[4][8][17]; __shared__ float S[4][8]; __shared__ int LAST;
    float *XT = (float *)XT4, *WT = (float *)WT4[wv];   // XT row stride 260 floats, WT row stride 68 floats
    const float4 *x4 = (const float4 *)x, *w4 = (const float4 *)(W + (size_t)n * K);   // K == 2048 (host-checked)
    for (int i = tid; i < 512; i += 256) { const float4 v = x4[i]; const int e0 = 4 * i;
        XT[((e0    ) & 7) * 260 + ((e0    ) >> 3)] = v.x; XT[((e0 + 1) & 7) * 260 + ((e0 + 1) >> 3)] = v.y;
        XT[((e0 + 2) & 7) * 260 + ((e0 + 2) >> 3)] = v.z; XT[((e0 + 3) & 7) * 260 + ((e0 + 3) >> 3)] = v.w; }
    float a = 0;
    for (int c0 = 0; c0 < K; c0 += 512) {
        const float4 *src = w4 + (c0 >> 2);
#pragma unroll
        for (int h = 0; h < 2; h++) { const float4 v = src[lane + 64 * h]; const int e0 = 4 * (lane + 64 * h);
            WT[((e0    ) & 7) * 68 + ((e0    ) >> 3)] = v.x; WT[((e0 + 1) & 7) * 68 + ((e0 + 1) >> 3)] = v.y;
            WT[((e0 + 2) & 7) * 68 + ((e0 + 2) >> 3)] = v.z; WT[((e0 + 3) & 7) * 68 + ((e0 + 3) >> 3)] = v.w; }
        __syncthreads();
        if (lane < 8) { const float4 *wr = (const float4 *)(WT + lane * 68), *xr = (const float4 *)(XT + lane * 260 + (c0 >> 3));
#pragma unroll 4
            for (int j4 = 0; j4 < 16; j4++) { const float4 wq = wr[j4], xq = xr[j4];
                a = fmaf(wq.x, xq.x, a); a = fmaf(wq.y, xq.y, a); a = fmaf(wq.z, xq.z, a); a = fmaf(wq.w, xq.w, a); } }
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

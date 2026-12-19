// rfuse3.inc - speed session 51b (2026-12-17): fused decode router logits + router, ONE row per block, env RFUSE=3.
// RFUSE=2 (rfuse2.inc) still has 4 rows per block = 64 blocks on 60 CUs. Here: 256 blocks x 256 threads, block b = logit row b.
// All 256 threads stage x (8 KB) and the row (8 KB) in LDS with float4 loads; lanes 0..7 of wave 0 run the SAME chain
// a = fmaf(W[i + l], x[i + l], a), i = 0, 8, ..., K - 8; the 8 chain results are gathered with __shfl (exact copies) and summed by the
// same hsum8 on lane 0 (k_mv_f_l does S[] in LDS then hsum8: same values, same adds). Last-block check uses gridDim.x (256); router tail,
// counter, fences and glc loads unchanged (rf2_body); its L / P arrays reuse the row buffer (after a barrier). LDS ~16.4 KB.
__global__ __launch_bounds__(256) void k_mv_f_l_route3(const float *W, int K, const float *x, float *out, int *cnt, float *PRg, int *topk, float *wn, int mut) {
    const int tid = threadIdx.x, wv = tid >> 6, lane = tid & 63, n = blockIdx.x;
    __shared__ float4 XS4[512]; __shared__ float4 WS4[512]; __shared__ int LAST;
    const float4 *x4 = (const float4 *)x, *w4 = (const float4 *)(W + (size_t)n * K);   // K == 2048 (host-checked)
    XS4[tid] = x4[tid]; XS4[tid + 256] = x4[tid + 256]; WS4[tid] = w4[tid]; WS4[tid + 256] = w4[tid + 256];
    __syncthreads();
    if (wv == 0) {
        const float *XS = (const float *)XS4, *WS = (const float *)WS4;
        float a = 0; if (lane < 8) for (int i = 0; i < 2048; i += 8) a = fmaf(WS[i + lane], XS[i + lane], a);
        float A[8]; for (int k = 0; k < 8; k++) A[k] = __shfl(a, k);
        if (lane == 0) out[n] = hsum8(A);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) { const int old = atomicAdd(cnt, 1); LAST = (old == (int)gridDim.x - 1); }
    __syncthreads();
    if (!LAST) return;
    if (tid == 0) atomicExch(cnt, 0);
    __threadfence();
    const float lg = __hip_atomic_load(out + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    float *L = (float *)WS4, *P = L + 256;   // row buffer is free (every reader passed the barriers above)
    __shared__ float WM[4], INV; __shared__ float WV[8][4]; __shared__ int WI[8][4];
    rf2_body(lg, PRg, topk, wn, mut, L, P, WM, &INV, WV, WI);
}
static bool rfuse3_try(const std::string &name, const float *x) {
    RFUSE_DID = false;
    if (G_RFUSE != 3 || G_RTF1 != 1 || G_ROUTEF2 != 1) return false;
    DW &w = getW(name);
    if (w.t->type != 0 || w.N != 256 || w.K != 2048 || (((uintptr_t)w.d | (uintptr_t)x) & 15)) return false;
    if (!RFUSE_CNT) RFUSE_CNT = dal<int>(1);
    hipLaunchKernelGGL(k_mv_f_l_route3, dim3(256), dim3(256), 0, 0, (const float *)w.d, 2048, x, B_flg, RFUSE_CNT, B_fprobs, B_ftk, B_fwn, G_MUT);
    CK(hipGetLastError()); RFUSE_DID = true; return true;
}

// q8pf4.inc - speed session 86 (2026-12-17): env Q8PF=4. k_mm_q8_0_pf4 = k_mm_q8_0_pf3 (q8pf3.inc) with the wave-uniform activation scalar
// loads software-pipelined one (chunk, bb, j) step ahead (xc[8] in SGPRs), across bb and chunk boundaries (activations come from global
// memory, not LDS, so they are not tied to the chunk barriers). In pf3 the first s_load pair of every bb was waited on right after issue.
// Same int values, same sdot4, same d, same fmaf order into the same accumulators, same hsum8 -> bit-identical. The prefetch after the
// last step reads block nb-1 again (valid address, value unused).
__global__ __launch_bounds__(256, 3) void k_mm_q8_0_pf4(const uint8_t *__restrict__ W, size_t rb, int N, int K, const uint16_t *__restrict__ yd, const int8_t *__restrict__ yq, int T, float *__restrict__ out) {
    const int n0 = blockIdx.x * 64, t0 = blockIdx.y * 16, tid = threadIdx.x, r = tid & 63, tg = __builtin_amdgcn_readfirstlane(tid >> 6), nb = K / 32;
    __shared__ int Wq[64][33]; __shared__ float Wd[64][4]; __shared__ float Xd[16][4];
    float acc[4][8]; for (int j = 0; j < 4; j++) for (int l = 0; l < 8; l++) acc[j][l] = 0.0f;
    const int lr = tid >> 2, bq = tid & 3, n = n0 + lr, t = t0 + lr;
    uint32_t pwd = 0, pxd = 0; bool wv = false, dv = false; int pwq[8];
    const int8_t *xrow[4];   // wave-uniform: token rows of this wave (clamped to T - 1)
#pragma unroll
    for (int j = 0; j < 4; j++) xrow[j] = yq + (size_t)min(t0 + tg * 4 + j, T - 1) * nb * 32;
#pragma unroll
    for (int l = 0; l < 8; l++) pwq[l] = 0;
#define Q8PF4_LOAD(B0) { const int b = (B0) + bq; \
        wv = n < N && b < nb; dv = t < T && b < nb; \
        { const uint8_t *p = W + (size_t)min(n, N - 1) * rb + (size_t)min(b, nb - 1) * 34; pwd = rd16(p); const uint16_t *q16 = (const uint16_t *)(p + 2); \
          _Pragma("unroll") for (int l = 0; l < 8; l++) pwq[l] = (int)((uint32_t)q16[2 * l] | ((uint32_t)q16[2 * l + 1] << 16)); } \
        pxd = yd[(size_t)min(t, T - 1) * nb + min(b, nb - 1)]; }
#define Q8PF4_STORE() { Wd[lr][bq] = wv ? h2f((uint16_t)pwd) : 0.0f; _Pragma("unroll") for (int l = 0; l < 8; l++) Wq[lr][bq * 8 + l] = wv ? pwq[l] : 0; \
        if (tid < 64) Xd[lr][bq] = dv ? h2f((uint16_t)pxd) : 0.0f; }
    Q8PF4_LOAD(0); Q8PF4_STORE(); __syncthreads();
    int xc[8];   // activation ints of the next (chunk, bb, j) step, loaded one step ahead (wave-uniform -> SGPRs)
#pragma unroll
    for (int l = 0; l < 8; l++) xc[l] = ((const int *)xrow[0])[l];
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const bool more = b0 + 4 < nb;
        if (more) Q8PF4_LOAD(b0 + 4);
#pragma unroll 1
        for (int bb = 0; bb < 4; bb++) { const float dw = Wd[r][bb];
            int wq[8]; float xd[4];   // this bb's LDS values, read once up front so the 4 steps below issue no LDS reads (only the s_load prefetch)
#pragma unroll
            for (int l = 0; l < 8; l++) wq[l] = Wq[r][bb * 8 + l];
#pragma unroll
            for (int j = 0; j < 4; j++) xd[j] = Xd[tg * 4 + j][bb];
#pragma unroll
            for (int j = 0; j < 4; j++) { const float d = dw * xd[j];
                int x[8];
#pragma unroll
                for (int l = 0; l < 8; l++) x[l] = xc[l];
                // SMEM returns out of order, so waiting for this step's ints needs lgkmcnt(0), which would also wait for any newer s_load:
                // force the wait HERE (empty asm that consumes x), before the next prefetch is issued.
                asm volatile("" :: "s"(x[0]), "s"(x[1]), "s"(x[2]), "s"(x[3]), "s"(x[4]), "s"(x[5]), "s"(x[6]), "s"(x[7]));
                __builtin_amdgcn_sched_barrier(0);
                {   // prefetch the NEXT step's ints now (x holds this step's): (bb, j+1), else (bb+1, 0), else next chunk (b0+4, 0), clamped to the
                    // last block (unused then). No LDS reads happen inside the steps (wq / xd read at bb start), so the only lgkmcnt wait per step
                    // is for this load, one step (8 dot4 + 8 cvt + 8 fma) later.
                    const int jn = j < 3 ? j + 1 : 0, bn = j < 3 ? b0 + bb : min(b0 + bb + 1, nb - 1);
                    const int *xq = (const int *)(xrow[jn] + (size_t)bn * 32);
#pragma unroll
                    for (int l = 0; l < 8; l++) xc[l] = xq[l]; }
                __builtin_amdgcn_sched_barrier(0);   // keep the prefetch issued before this step's math
#pragma unroll
                for (int l = 0; l < 8; l++) { const int s = __builtin_amdgcn_sdot4(wq[l], x[l], 0, false); acc[j][l] = fmaf(d, (float)s, acc[j][l]); } } }
        __syncthreads();
        if (more) { Q8PF4_STORE(); __syncthreads(); }
    }
#undef Q8PF4_LOAD
#undef Q8PF4_STORE
    if (n0 + r < N) for (int j = 0; j < 4; j++) { const int tt = t0 + tg * 4 + j; if (tt < T) out[(size_t)tt * N + n0 + r] = hsum8(acc[j]); }
}

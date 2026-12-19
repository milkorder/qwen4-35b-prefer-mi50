// rfuse8.inc - speed session 111 (2026-12-17): decode fused router, env RFUSE=8. k_mv_f_l_route8 = k_mv_f_l_route2 (same logits half, counter,
// fences, glc logit load) with tail rf8_body. rf8_body = rf2_body up to and including the PRg store (same max, same 32 x 8 v_expf_s + hsum8,
// same serial double sum, same INV). The 8 serial top-8 shuffle rounds are replaced by parallel rank counting:
//  - ranked values are the softmax probabilities pe = P[e] * inv (rf2_body), computed with the same multiply; thread t ranks element t.
//  - rank(i) = number of elements j that beat i, where j beats i iff RV[j] > RV[i] or (RV[j] == RV[i] and j < i). rf2_op picks the larger value,
//    ties -> lower index, so for values that are never NaN this is a strict total order and the element of rank k is exactly the winner of round k.
//    NaN caveat: rf2_op never lets a NaN b win, so a NaN can survive only through the lower-index side; rank counting would rank NaN differently.
//    Softmax outputs of finite logits are not NaN; the bit-exact checks decide.
//  - the 8 winners are written to LDS by rank, one barrier, then thread 0 does the same serial double sum of the 8 in rank order, same clamp,
//    same mut == 8 test, same __fdiv_rn and stores.
__device__ __forceinline__ void rf8_body(const float x, float *PRg, int *topk, float *wn, int mut, float *L, float *P, float *WM, float *INVp, float *RV, int *TI, float *TV) {
    const int t = threadIdx.x, w = t >> 6, l = t & 63;
    L[t] = x;
    float m = (x != x) ? -INFINITY : x;
    for (int o = 32; o > 0; o >>= 1) { const float b = __shfl_down(m, o); if (l + o < 64) m = (m < b) ? b : m; }
    if (l == 0) WM[w] = m;
    __syncthreads();
    float MX = WM[0]; for (int k = 1; k < 4; k++) MX = (MX < WM[k]) ? WM[k] : MX;
    if (w == 0) {
        double gs = 0.0;
        if (t < 32) { float v[8]; for (int q = 0; q < 8; q++) { v[q] = v_expf_s(L[t * 8 + q] - MX); P[t * 8 + q] = v[q]; } gs = (double)hsum8(v); }
        double sum = 0; for (int g = 0; g < 32; g++) sum += __shfl(gs, g);
        if (t == 0) *INVp = (float)(1.0 / sum);
    }
    __syncthreads();
    const float inv = *INVp;
    PRg[t] = P[t] * inv;
    RV[t] = P[t] * inv;
    __syncthreads();
    const float vi = RV[t];
    const float4 *R4 = (const float4 *)RV;
    int rank = 0;
    #pragma unroll 4
    for (int j4 = 0; j4 < 64; j4++) {
        const float4 o = R4[j4];
        const int j = j4 << 2;
        rank += (o.x > vi) || (o.x == vi && j     < t);
        rank += (o.y > vi) || (o.y == vi && j + 1 < t);
        rank += (o.z > vi) || (o.z == vi && j + 2 < t);
        rank += (o.w > vi) || (o.w == vi && j + 3 < t);
    }
    if (rank < 8) { TI[rank] = t; TV[rank] = vi; }
    __syncthreads();
    if (t == 0) { double sd = 0; for (int k = 0; k < 8; k++) sd += TV[k];
        float s = (float)sd; s = (s < 6.103515625e-5f) ? 6.103515625e-5f : s;
        for (int k = 0; k < 8; k++) { topk[k] = TI[k]; wn[k] = mut == 8 ? TV[k] : __fdiv_rn(TV[k], s); } }
}
__global__ __launch_bounds__(256) void k_mv_f_l_route8(const float *W, int N, int K, const float *x, float *out, int *cnt, float *PRg, int *topk, float *wn, int mut) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, tid = threadIdx.x; int n = blockIdx.x * 4 + wv; const bool ok = n < N; if (!ok) n = N - 1;
    __shared__ float4 XS4[512]; __shared__ float4 WC4[4][128]; __shared__ float S[4][8]; __shared__ int LAST;
    const float4 *x4 = (const float4 *)x, *w4 = (const float4 *)(W + (size_t)n * K); const int K4 = K >> 2;
    for (int i = tid; i < K4; i += 256) XS4[i] = x4[i];
    const float *XS = (const float *)XS4, *WC = (const float *)WC4[wv];
    float a = 0;
    for (int c0 = 0; c0 < K; c0 += 512) {
        const float4 *src = w4 + (c0 >> 2);
        WC4[wv][lane] = src[lane]; WC4[wv][lane + 64] = src[lane + 64];
        __syncthreads();
        if (lane < 8) for (int i = 0; i < 512; i += 8) a = fmaf(WC[i + lane], XS[c0 + i + lane], a);
        __syncthreads();
    }
    if (lane < 8) S[wv][lane] = a;
    __syncthreads();
    if (lane == 0 && ok) out[n] = hsum8(S[wv]);
    __threadfence();
    __syncthreads();
    if (tid == 0) { const int old = atomicAdd(cnt, 1); LAST = (old == (int)gridDim.x - 1); }
    __syncthreads();
    if (!LAST) return;
    if (tid == 0) atomicExch(cnt, 0);
    __threadfence();
    const float lg = __hip_atomic_load(out + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __shared__ float L[256], P[256], WM[4], INV; __shared__ float RV[256]; __shared__ int TI[8]; __shared__ float TV[8];
    rf8_body(lg, PRg, topk, wn, mut, L, P, WM, &INV, RV, TI, TV);
}

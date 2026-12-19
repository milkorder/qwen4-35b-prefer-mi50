// rfuse6.inc - speed session 109 (2026-12-17): decode fused router, env RFUSE=6. k_mv_f_l_route6 = k_mv_f_l_route2 (same logits half, counter,
// fences, glc logit load) with a new tail rf6_body:
//  - max reduction and softmax: same code as rf2_body (same NaN -> -INF, same shuffle max, same 32 x 8 v_expf_s + hsum8, same serial double sum
//    g = 0..31 in wave 0, same INV, same PRg stores, same 2 barriers).
//  - top-8: ONE wave (wave 0, 64 lanes). Lane l holds the 4 elements e = 4l + q, q = 0..3, which are exactly the elements that thread (wave q, lane l)
//    owned in rf2_body (e = (l << 2) | w). The in-wave __shfl_down offsets 32..1 therefore pair the same elements (e with e + 4o) and only lanes
//    l < o keep the combined result, as before. After the shuffles lane 0 of wave q held that wave's winner; here lane 0 holds all 4 winners in its
//    4 slots, and combines them in the original order (0,2), (1,3), then (0,1). The winner index is broadcast from lane 0 with __shfl, and each lane
//    marks its own element used if it equals the winner (rf2_body: if (i0 == e)). Same tree, same op -> same winners. No LDS, no barrier in the rounds.
//  - rf6_op = rf2_op written branchless (same condition, same tie rule: b wins if bv > av, or bv == av and bi < ai; b invalid if bi < 0; a invalid if
//    ai < 0), with selects instead of branches.
//  - final: lane 0 of wave 0 (= thread 0) does the same serial double sum of the 8 winner values, same clamp, same mut == 8 test and __fdiv_rn.
__device__ __forceinline__ void rf6_op(float &av, int &ai, float bv, int bi) {
    const bool take = (bi >= 0) && (ai < 0 || bv > av || (bv == av && bi < ai));
    ai = take ? bi : ai; av = take ? bv : av; }
__device__ __forceinline__ void rf6_body(const float x, float *PRg, int *topk, float *wn, int mut, float *L, float *P, float *WM, float *INVp) {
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
    if (w != 0) return;
    float pe[4]; bool used[4];
    #pragma unroll
    for (int q = 0; q < 4; q++) { pe[q] = P[(l << 2) | q] * inv; used[q] = false; }
    int tk[8]; float tv[8];
    for (int k = 0; k < 8; k++) {
        float v[4]; int i[4];
        #pragma unroll
        for (int q = 0; q < 4; q++) { v[q] = pe[q]; i[q] = used[q] ? -1 : ((l << 2) | q); }
        for (int o = 32; o > 0; o >>= 1) {
            #pragma unroll
            for (int q = 0; q < 4; q++) { const float bv = __shfl_down(v[q], o); const int bi = __shfl_down(i[q], o); if (l < o) rf6_op(v[q], i[q], bv, bi); }
        }
        float v0 = v[0], v1 = v[1]; int i0 = i[0], i1 = i[1];
        rf6_op(v0, i0, v[2], i[2]); rf6_op(v1, i1, v[3], i[3]); rf6_op(v0, i0, v1, i1);
        i0 = __shfl(i0, 0); v0 = __shfl(v0, 0);
        tk[k] = i0; tv[k] = v0;
        #pragma unroll
        for (int q = 0; q < 4; q++) if (i0 == ((l << 2) | q)) used[q] = true;
    }
    if (l == 0) { double sd = 0; for (int k = 0; k < 8; k++) sd += tv[k];
        float s = (float)sd; s = (s < 6.103515625e-5f) ? 6.103515625e-5f : s;
        for (int k = 0; k < 8; k++) { topk[k] = tk[k]; wn[k] = mut == 8 ? tv[k] : __fdiv_rn(tv[k], s); } }
}
__global__ __launch_bounds__(256) void k_mv_f_l_route6(const float *W, int N, int K, const float *x, float *out, int *cnt, float *PRg, int *topk, float *wn, int mut) {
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
    __shared__ float L[256], P[256], WM[4], INV;
    rf6_body(lg, PRg, topk, wn, mut, L, P, WM, &INV);
}

// rfuse.inc - speed session 50 (2026-12-17): decode (n == 1) router logits + router selection in ONE launch, env RFUSE=1 (needs RTF1=1 path conditions).
// Before: k_mv_f_l (rtf1.inc; F32 2048 -> 256, 64 blocks x 256 threads, 4 rows per block) writes B_flg, then a second launch k_route_p2 (routef2.inc).
// k_mv_f_l_route: every block runs the k_mv_f_l body unchanged (same LDS staging, same 8 fmaf chains, same hsum8) and writes its 4 logits.
// Then: each writer does __threadfence() (release, agent scope); barrier; thread 0 atomicAdd on a device counter; the block that sees
// old == gridDim.x - 1 is the last one: it resets the counter (atomicExch 0) for the next layer, does __threadfence() (acquire: on gfx906
// this also invalidates the CU's L1), reads the 256 logits with agent-scope atomic loads (glc, bypass L1) and runs the k_route_p2 body
// (same code, same order: leftmost max, 32 group sums + serial double sum, wave-shuffle top-8 with lower-index ties, same normalisation).
// So outputs (B_flg, B_fprobs, B_ftk, B_fwn) are bit-identical to RFUSE=0 by construction; the long check only covers prefill (n > 1), so the
// decode proof is the gen check (41 tokens) and the A-B-A token + top-5 comparisons.
static int G_RFUSE = 0; static int *RFUSE_CNT = nullptr; static bool RFUSE_DID = false;
__device__ __forceinline__ void rf2_body(const float x, float *PRg, int *topk, float *wn, int mut, float *L, float *P, float *WM, float *INVp, float (*WV)[4], int (*WI)[4]) {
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
    const int e = (l << 2) | w; const float pe = P[e] * inv; bool used = false;
    int tk[8]; float tv[8];
    for (int k = 0; k < 8; k++) {
        float v = pe; int i = used ? -1 : e;
        for (int o = 32; o > 0; o >>= 1) { const float bv = __shfl_down(v, o); const int bi = __shfl_down(i, o); if (l < o) rf2_op(v, i, bv, bi); }
        if (l == 0) { WV[k][w] = v; WI[k][w] = i; }
        __syncthreads();
        float v0 = WV[k][0], v1 = WV[k][1]; int i0 = WI[k][0], i1 = WI[k][1];
        rf2_op(v0, i0, WV[k][2], WI[k][2]); rf2_op(v1, i1, WV[k][3], WI[k][3]); rf2_op(v0, i0, v1, i1);
        tk[k] = i0; tv[k] = v0; if (i0 == e) used = true;
    }
    if (t == 0) { double sd = 0; for (int k = 0; k < 8; k++) sd += tv[k];
        float s = (float)sd; s = (s < 6.103515625e-5f) ? 6.103515625e-5f : s;
        for (int k = 0; k < 8; k++) { topk[k] = tk[k]; wn[k] = mut == 8 ? tv[k] : __fdiv_rn(tv[k], s); } }
}
__global__ __launch_bounds__(256) void k_mv_f_l_route(const float *W, int N, int K, const float *x, float *out, int *cnt, float *PRg, int *topk, float *wn, int mut) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, tid = threadIdx.x; int n = blockIdx.x * 4 + wv; const bool ok = n < N; if (!ok) n = N - 1;
    __shared__ float4 XS4[512]; __shared__ float4 WS4[4][512]; __shared__ float S[4][8]; __shared__ int LAST;
    const float4 *x4 = (const float4 *)x, *w4 = (const float4 *)(W + (size_t)n * K); const int K4 = K >> 2;
    for (int i = tid; i < K4; i += 256) XS4[i] = x4[i];
    for (int i = lane; i < K4; i += 64) WS4[wv][i] = w4[i];
    __syncthreads();
    const float *XS = (const float *)XS4, *WS = (const float *)WS4[wv];
    if (lane < 8) { float a = 0; for (int i = 0; i < K; i += 8) a = fmaf(WS[i + lane], XS[i + lane], a); S[wv][lane] = a; }
    __syncthreads();
    if (lane == 0 && ok) out[n] = hsum8(S[wv]);
    // ---- session 50: last-block router
    __threadfence();
    __syncthreads();
    if (tid == 0) { const int old = atomicAdd(cnt, 1); LAST = (old == (int)gridDim.x - 1); }
    __syncthreads();
    if (!LAST) return;
    if (tid == 0) atomicExch(cnt, 0);
    __threadfence();
    const float lg = __hip_atomic_load(out + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);   // N == 256 == blockDim (host-checked)
    __shared__ float L[256], P[256], WM[4], INV; __shared__ float WV[8][4]; __shared__ int WI[8][4];
    rf2_body(lg, PRg, topk, wn, mut, L, P, WM, &INV, WV, WI);
}
// launches the fused kernel when the decode router path would have been k_mv_f_l + k_route_p2; sets RFUSE_DID
static bool rfuse_try(const std::string &name, const float *x) {
    RFUSE_DID = false;
    if (G_RFUSE != 1 || G_RTF1 != 1 || G_ROUTEF2 != 1) return false;
    DW &w = getW(name);
    if (w.t->type != 0 || w.N != 256 || w.K != 2048 || (((uintptr_t)w.d | (uintptr_t)x) & 15)) return false;
    if (!RFUSE_CNT) RFUSE_CNT = dal<int>(1);
    hipLaunchKernelGGL(k_mv_f_l_route, dim3(64), dim3(256), 0, 0, (const float *)w.d, 256, 2048, x, B_flg, RFUSE_CNT, B_fprobs, B_ftk, B_fwn, G_MUT);
    CK(hipGetLastError()); RFUSE_DID = true; return true;
}

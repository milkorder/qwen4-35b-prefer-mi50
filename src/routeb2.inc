// routeb2.inc - speed session 91 (2026-12-17): env RTB=1. Prefill router selection (n > 1) with k_route_bp = k_route_p2 (routef2.inc, session 48,
// decode, proven bit-identical to the serial router) launched once per token: grid n x 256 threads.
// k_route_b (span.inc) runs one 64-thread block per token but only thread 0 works: serial max, 256 v_expf_s, serial double group sums, 8 serial
// scans of 256 for the top-8, with the 256-bool used[] in scratch (272 B private). s87 trace: k_route_b 0.284 s, 320 calls at 4k (~0.89 ms each).
// k_route_bp does the same operations in the same order (see routef2.inc header) -> bit-identical; only the per-token pointers differ.
static int G_RTB = 0;
__global__ __launch_bounds__(256) void k_route_bp(const float *LG0, float *PRg0, int *TK0, float *WN0, int mut) {
    const float *LG = LG0 + (size_t)blockIdx.x * 256; float *PRg = PRg0 + (size_t)blockIdx.x * 256; int *topk = TK0 + (size_t)blockIdx.x * 8; float *wn = WN0 + (size_t)blockIdx.x * 8;   // session 91: one block per token
    __shared__ float L[256], P[256]; __shared__ float WM[4], INV; __shared__ float WV[8][4]; __shared__ int WI[8][4];
    const int t = threadIdx.x, w = t >> 6, l = t & 63;
    const float x = LG[t]; L[t] = x;
    float m = (x != x) ? -INFINITY : x;
    for (int o = 32; o > 0; o >>= 1) { const float b = __shfl_down(m, o); if (l + o < 64) m = (m < b) ? b : m; }
    if (l == 0) WM[w] = m;
    __syncthreads();                                                        // barrier 1
    float MX = WM[0]; for (int k = 1; k < 4; k++) MX = (MX < WM[k]) ? WM[k] : MX;
    if (w == 0) {
        double gs = 0.0;
        if (t < 32) { float v[8]; for (int q = 0; q < 8; q++) { v[q] = v_expf_s(L[t * 8 + q] - MX); P[t * 8 + q] = v[q]; } gs = (double)hsum8(v); }
        double sum = 0; for (int g = 0; g < 32; g++) sum += __shfl(gs, g);
        if (t == 0) INV = (float)(1.0 / sum);
    }
    __syncthreads();                                                        // barrier 2
    const float inv = INV;
    PRg[t] = P[t] * inv;
    const int e = (l << 2) | w; const float pe = P[e] * inv; bool used = false;
    int tk[8]; float tv[8];
    for (int k = 0; k < 8; k++) {
        float v = pe; int i = used ? -1 : e;
        for (int o = 32; o > 0; o >>= 1) { const float bv = __shfl_down(v, o); const int bi = __shfl_down(i, o); if (l < o) rf2_op(v, i, bv, bi); }
        if (l == 0) { WV[k][w] = v; WI[k][w] = i; }
        __syncthreads();                                                    // barriers 3..10
        float v0 = WV[k][0], v1 = WV[k][1]; int i0 = WI[k][0], i1 = WI[k][1];
        rf2_op(v0, i0, WV[k][2], WI[k][2]); rf2_op(v1, i1, WV[k][3], WI[k][3]); rf2_op(v0, i0, v1, i1);
        tk[k] = i0; tv[k] = v0; if (i0 == e) used = true;
    }
    if (t == 0) { double sd = 0; for (int k = 0; k < 8; k++) sd += tv[k];
        float s = (float)sd; s = (s < 6.103515625e-5f) ? 6.103515625e-5f : s;
        for (int k = 0; k < 8; k++) { topk[k] = tk[k]; wn[k] = mut == 8 ? tv[k] : __fdiv_rn(tv[k], s); } }
}

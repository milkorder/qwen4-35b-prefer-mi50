// routef2.inc - speed session 48 (2026-12-17): decode router selection (n == 1), env ROUTEF2=1. Replaces k_route_p (routep.inc) when set.
// k_route_p: serial max on thread 0 (mx = (mx < L[k]) ? L[k] : mx from -INF, k = 0..255 -> leftmost maximum, NaN never chosen), 32 threads do
// 8 expf + hsum8 per group, thread 0 adds the 32 group doubles serially, P *= INV, then 8 top-k rounds, each an LDS tree with stride
// 128, 64, ..., 1 (i < st combines i with i + st; take b if b >= 0 && (a < 0 || RV[b] > RV[a] || (RV[b] == RV[a] && b < a))) with a
// __syncthreads per step (~9-10 barriers per round, ~80 per call), then a serial double sum of the 8 winners and the divisions on thread 0.
// k_route_p2 (same results bit for bit):
//  - max: each thread maps NaN to -INF (the serial loop never picks NaN), then __shfl_down tree (offsets 32..1) with op(a = lower index,
//    b = higher index) = (a < b) ? b : a, then waves 0..3 in order with the same op. That op is the leftmost maximum, which is associative,
//    so the result is the serial loop's value including the sign of a zero. 1 barrier.
//  - group sums: unchanged code (threads 0..31: 8 v_expf_s + hsum8, P in LDS); the serial double sum g = 0..31 is done by every lane of
//    wave 0 reading the group doubles with __shfl (same order, same adds); lane 0 stores INV. 1 barrier.
//  - top-8: thread (wave w, lane l) owns element e = (l << 2) | w, so in-wave __shfl_down offsets 32, 16, 8, 4, 2, 1 pair e with
//    e + 128, + 64, + 32, + 16, + 8, + 4 - exactly the strides 128..4 of the original tree with a = the lower index - and the last two
//    strides (2, 1) are the 4 wave results combined in LDS as (0,2), (1,3), then (0,1), the same op. Same tree, same op -> same winner
//    and value even with ties / NaN. Used flags stay in a register. 1 barrier per round (per-round LDS slots, no reuse).
//  - winner values are the reduced RV values (= P[i] * INV, the same float); thread 0 does the same serial double sum and divisions.
// 10 barriers in total instead of ~80.
static int G_ROUTEF2 = 0;
__device__ __forceinline__ void rf2_op(float &av, int &ai, float bv, int bi) {   // a = lower index, b = higher index (k_route_p's rule)
    if (bi >= 0 && (ai < 0 || bv > av || (bv == av && bi < ai))) { ai = bi; av = bv; } }
__global__ __launch_bounds__(256) void k_route_p2(const float *LG, float *PRg, int *topk, float *wn, int mut) {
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

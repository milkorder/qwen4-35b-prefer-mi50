// routep.inc - 2026-12-16 session 12: parallel single-token router selection for decode. Env ROUTEP=1; used only when n == 1 (prefill keeps k_route_b).
// k_route / k_route_b run the whole softmax + top-8 on ONE thread. This block-of-256 version keeps every float/double operation identical:
// max and the 32-group double sum stay serial on thread 0 (from LDS); each group's 8 expf + hsum8 is done by one thread exactly as before;
// probs * inv is elementwise; each top-8 round is an argmax over unused experts with ties going to the lowest index (= the serial scan's
// strict '>' keeping the first maximum); the final double sum and divisions are serial on thread 0. So outputs are bit-identical.
static int G_ROUTEP = 0;
__global__ __launch_bounds__(256) void k_route_p(const float *LG, float *PRg, int *topk, float *wn, int mut) {
    __shared__ float L[256], P[256]; __shared__ double GS[32]; __shared__ float MX, INV; __shared__ int UI[256]; __shared__ float RV[256]; __shared__ int RI[256]; __shared__ int TK[8];
    const int i = threadIdx.x;
    L[i] = LG[i]; UI[i] = 0; __syncthreads();
    if (i == 0) { float mx = -INFINITY; for (int k = 0; k < 256; k++) mx = (mx < L[k]) ? L[k] : mx; MX = mx; }
    __syncthreads();
    if (i < 32) { float v[8]; for (int l = 0; l < 8; l++) { v[l] = v_expf_s(L[i * 8 + l] - MX); P[i * 8 + l] = v[l]; } GS[i] = (double)hsum8(v); }
    __syncthreads();
    if (i == 0) { double sum = 0; for (int g = 0; g < 32; g++) sum += GS[g]; INV = (float)(1.0 / sum); }
    __syncthreads();
    P[i] *= INV; PRg[i] = P[i]; __syncthreads();
    for (int k = 0; k < 8; k++) {
        RV[i] = P[i]; RI[i] = UI[i] ? -1 : i; __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (i < st) { int a = RI[i], b = RI[i + st];
                if (b >= 0 && (a < 0 || RV[i + st] > RV[i] || (RV[i + st] == RV[i] && b < a))) { RI[i] = b; RV[i] = RV[i + st]; } }
            __syncthreads();
        }
        if (i == 0) { TK[k] = RI[0]; UI[RI[0]] = 1; }
        __syncthreads();
    }
    if (i == 0) { double sd = 0; for (int k = 0; k < 8; k++) sd += P[TK[k]];
        float s = (float)sd; s = (s < 6.103515625e-5f) ? 6.103515625e-5f : s;
        for (int k = 0; k < 8; k++) { topk[k] = TK[k]; wn[k] = mut == 8 ? P[TK[k]] : __fdiv_rn(P[TK[k]], s); } }
}

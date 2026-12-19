// shgu.inc - speed session 68 (2026-12-17): decode shared-expert gate + up + SwiGLU in ONE kernel, env SHGU=1.
// Before (n == 1, HCDW=2): glin(gate) = quant q8_0 + k_mv_q8_0_mw (512 blocks), glin(up) = (Q8QD reuse) + k_mv_q8_0_mw (512 blocks),
// k_swiglu (2 blocks) -> 3 launches per layer. k_shgu_mw: block n does row n of gate (threads 0-63) AND row n of up (threads 64-127)
// with the SAME per-q8-block sdot4 products, the SAME D = d_w * d_x, the SAME 8-lane 64-step fmaf chains (lanes 0-7 gate, 8-15 up),
// the SAME hsum8, then thread 0 writes gate, up and silu_s(g) * u (the k_swiglu mut 0 expression) -> bit-identical, 2 launches fewer per layer.
static int G_SHGU = 0;
__global__ __launch_bounds__(256) void k_shgu_mw(const uint8_t *Wg, const uint8_t *Wu, size_t rb, const uint16_t *yd, const int8_t *yq, float *og, float *ou, float *osw) {
    const int n = blockIdx.x, t = threadIdx.x;   // K == 2048 -> 64 q8_0 blocks per row
    __shared__ int S[128 * 9]; __shared__ float D[128]; __shared__ float A[16];
    if (t < 128) { const int b = t & 63; const uint8_t *p = (t < 64 ? Wg : Wu) + (size_t)n * rb + (size_t)b * 34; const int *x = (const int *)(yq + (size_t)b * 32);
#pragma unroll
        for (int l = 0; l < 8; l++) S[t * 9 + l] = __builtin_amdgcn_sdot4((int)ld4a2(p + 2 + 4 * l), x[l], 0, false);
        D[t] = h2f(rd16(p)) * h2f(yd[b]); }
    __syncthreads();
    if (t < 16) { const int o = (t >> 3) * 64, l = t & 7; float acc = 0; for (int b = 0; b < 64; b++) acc = fmaf(D[o + b], (float)S[(o + b) * 9 + l], acc); A[t] = acc; }
    __syncthreads();
    if (t == 0) { const float g = hsum8(A), u = hsum8(A + 8); og[n] = g; ou[n] = u; osw[n] = silu_s(g) * u; }
}
// session 69 (SHGU=2): k_mv_q8_0_mw2 = k_mv_q8_0_mw body unchanged, ONE launch with grid (512, 2): blockIdx.y 0 -> (gate W, gate out),
// 1 -> (up W, up out). Every block is exactly a k_mv_q8_0_mw block -> bit-identical; k_swiglu stays separate. Saves 1 launch per layer.
__global__ __launch_bounds__(256) void k_mv_q8_0_mw2(const uint8_t *Wg, const uint8_t *Wu, size_t rb, int K, const uint16_t *yd, const int8_t *yq, float *og, float *ou) {
    const uint8_t *W = blockIdx.y ? Wu : Wg; float *out = blockIdx.y ? ou : og;
    const int n = blockIdx.x, t = threadIdx.x, nb = K >> 5;
    __shared__ int S[256 * 9]; __shared__ float D[256]; __shared__ float A[8];
    const uint8_t *row = W + (size_t)n * rb;
    if (t < nb) { const uint8_t *p = row + (size_t)t * 34; const int *x = (const int *)(yq + (size_t)t * 32);
#pragma unroll
        for (int l = 0; l < 8; l++) S[t * 9 + l] = __builtin_amdgcn_sdot4((int)ld4a2(p + 2 + 4 * l), x[l], 0, false);
        D[t] = h2f(rd16(p)) * h2f(yd[t]); }
    __syncthreads();
    if (t < 8) { float acc = 0; for (int b = 0; b < nb; b++) acc = fmaf(D[b], (float)S[b * 9 + t], acc); A[t] = acc; }
    __syncthreads();
    if (t == 0) out[n] = hsum8(A);
}
static bool shgu_try(const std::string &p, const float *x, float *og, float *ou, float *osw) {
    if (G_MUT != 0 || G_HCDW != 2 || G_CUR_N != 1) return false;
    DW &wg = getW(p + "ffn_gate_shexp.weight"); DW &wu = getW(p + "ffn_up_shexp.weight");
    if (wg.t->type != 8 || wu.t->type != 8 || wg.rp || wu.rp || wg.K != 2048 || wu.K != 2048 || wg.N != 512 || wu.N != 512 || wg.rb != wu.rb) return false;
    const int nx = 2048; const bool reuse = G_Q8QD == 1 && Q8QD_X == x && Q8QD_NX == nx;   // same Q8QD bookkeeping as glin (session 39)
    Q8QD_X = x; Q8QD_NX = nx;
    if (G_PROFQ) pp_q8lap(0);
    if (reuse) {} else
    if (G_Q8QF == 1) hipLaunchKernelGGL(k_quant_q8_0_p, dim3((nx + 255) / 256), dim3(256), 0, 0, x, nx / 32, ACT_D0, ACT_Q); else
    hipLaunchKernelGGL(k_quant_q8_0, dim3((nx / 32 + 63) / 64), dim3(64), 0, 0, x, nx / 32, ACT_D0, ACT_Q);
    if (G_PROFQ) pp_q8lap(1);
    if (G_SHGU == 2) { hipLaunchKernelGGL(k_mv_q8_0_mw2, dim3(512, 2), dim3(256), 0, 0, wg.d, wu.d, wg.rb, 2048, ACT_D0, ACT_Q, og, ou);   // session 69
        hipLaunchKernelGGL(k_swiglu, dim3(2), dim3(256), 0, 0, og, ou, osw, 512, 0); } else   // same k_swiglu launch as span.inc (G_MUT == 0 here)
    hipLaunchKernelGGL(k_shgu_mw, dim3(512), dim3(256), 0, 0, wg.d, wu.d, wg.rb, ACT_D0, ACT_Q, og, ou, osw);
    if (G_PROFQ) pp_q8mv(p + "ffn_gate_up_swiglu_shexp(shgu)");
    CK(hipGetLastError()); return true;
}

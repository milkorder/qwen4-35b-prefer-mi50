// sgf.inc - speed session 66 (2026-12-17): decode shared-expert gate input (ffn_gate_inp_shexp, F32 2048 -> 1), env SGF=1.
// glin -> k_mv_f N == 1 branch: ONE 64-thread block, 32 lanes each run a 64-step dependent fmaf chain, loading the weight and activation
// floats from global memory inside the chain (~34 us per call in PROF=2, x 40 layers). k_mv_f1_l: 256 threads stage x and the weight row
// (8 KB each) in LDS with coalesced float4 loads, then the same 32 lanes run the SAME chain (same operands, same order) from LDS and thread 0
// does the same 4x8 -> 1 reduction -> bit-identical.
static int G_SGF = 0;
__global__ __launch_bounds__(256) void k_mv_f1_l(const float *W, int K, const float *x, float *out) {
    __shared__ float4 XS4[512]; __shared__ float4 WS4[512]; __shared__ float S[32]; const int tid = threadIdx.x, K4 = K >> 2;
    const float4 *x4 = (const float4 *)x, *w4 = (const float4 *)W;
    for (int i = tid; i < K4; i += 256) { XS4[i] = x4[i]; WS4[i] = w4[i]; }
    __syncthreads();
    const float *XS = (const float *)XS4, *WS = (const float *)WS4;
    if (tid < 32) { const int j = tid >> 3, l = tid & 7; float a = 0; for (int i = 0; i < K; i += 32) a = fmaf(WS[i + j * 8 + l], XS[i + j * 8 + l], a); S[tid] = a; }
    __syncthreads();
    if (tid == 0) { float s0[8]; for (int l = 0; l < 8; l++) { float a0 = S[l] + S[16 + l], a1 = S[8 + l] + S[24 + l]; s0[l] = a0 + a1; }
        float t0[4]; for (int j = 0; j < 4; j++) t0[j] = s0[j] + s0[4 + j]; out[0] = (t0[0] + t0[1]) + (t0[2] + t0[3]); }
}

// gdnf2.inc - speed session 53 (2026-12-17): decode (n == 1) GDN prep in ONE launch, env GDNF2=1.
// Session-53 sub-laps (PROF=1, 512, GDNW=0) per GDN layer-token x 30: conv 0.281, q/k norm 0.344, beta/gate 0.344, delta 1.219, gated norm 0.375 ms/token.
// The three small kernels each cost about the same (~10 us per layer under PROF) regardless of their work -> launch-bound (unproven, measured as a floor).
// k_gdn_pre1 replaces k_gdn_conv_b + k_gdn_qknorm_b + k_gdn_bg_b for n == 1: 65 blocks x 128 threads.
//  blocks 0..31  = q/k row r (csil channels r*128 .. r*128+127): each thread runs the k_gdn_conv_b body for its channel (same sq[] / s = s + sq*cw
//                  loop, silu_s, conv-state shift), writes csil and an LDS copy; then thread 0 runs k_gdn_qknorm_b's serial double sum over the 128
//                  values in order, the same scale and post multiply -> qkn row r. (qknorm only reads q/k channels 0..4095, all inside its own block.)
//  blocks 32..63 = v channels 4096 + (b-32)*128 .. : conv body only.
//  block 64      = k_gdn_bg_b body for heads G_H0 .. G_H0+G_NH-1 (threads 0..31).
// Same expressions in the same order per element -> bit-identical. Conv / q-k norm still cover all channels (as before), bg honours G_H0/G_NH.
static int G_GDNF2 = 0;
__global__ __launch_bounds__(128) void k_gdn_pre1(const float *qkvz, float *conv, const float *cw, float *csil, float *qkn, float eps, float post,
                                                  const float *ba, const float *dtb, const float *ssm_a, float *beta, float *gate, int h0, int nh, int mut) {
    const int b = blockIdx.x, tid = threadIdx.x;
    if (b == 64) {
        const int i = h0 + tid; if (tid >= nh || i >= 32) return;
        beta[i] = sigm(ba[i]); float sp = softplus_s(ba[32 + i] + dtb[i]); gate[i] = sp * ssm_a[i];
        return;
    }
    __shared__ float X[128]; __shared__ float sc;
    const int c = b * 128 + tid;   // b < 64 -> c < 8192
    float c0 = conv[c], c1 = conv[8192 + c], c2 = conv[16384 + c];
    float sq[4] = {c0, c1, c2, qkvz[c]}; float s = 0.0f;
    for (int k = 0; k < 4; k++) { int kk = mut == 1 ? 3 - k : k; s = s + sq[k] * cw[(size_t)c * 4 + kk]; }
    const float y = silu_s(s); csil[c] = y; c0 = sq[1]; c1 = sq[2]; c2 = sq[3];
    conv[c] = c0; conv[8192 + c] = c1; conv[16384 + c] = c2;
    if (b >= 32) return;
    X[tid] = y;
    __syncthreads();
    if (tid == 0) { double sd = 0; for (int i = 0; i < 128; i++) sd += (double)(X[i] * X[i]); float mean = (float)(sd / (double)128); sc = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads();
    float v = X[tid] * sc; v *= post; qkn[(size_t)b * 128 + tid] = v;
}

// gdncb.inc - speed session 93 (2026-12-17): env GDNCB=1. Prefill GDN depthwise conv (k_gdn_conv_b, gdn.inc) with k_gdn_conv_bw.
// k_gdn_conv_b: grid 32 x 256 = 8192 channels, one thread per channel, serial loop over the chunk's tokens; the compiled loop reloads the
// channel's 4 conv weights from global memory EVERY token (5 global loads per token: input + 4 weights; s87 trace 0.183 s, 240 calls at 4k).
// k_gdn_conv_bw: the 4 weights cw[c*4 + 0..3] are loaded once per thread before the loop (same floats), and the next token's input is loaded
// one iteration ahead. Same sq[], same s = s + sq[k] * cw[..] in the same k order (mut == 1 -> 3 - k), same silu_s, same state shift and
// final state write -> bit-identical.
static int G_GDNCB = 0;
__global__ void k_gdn_conv_bw(const float *qkvz, int n, float *conv, const float *cw, float *csil, int mut) {
    int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= 8192) return;
    float c0 = conv[c], c1 = conv[8192 + c], c2 = conv[16384 + c];
    float w0 = cw[(size_t)c * 4 + 0], w1 = cw[(size_t)c * 4 + 1], w2 = cw[(size_t)c * 4 + 2], w3 = cw[(size_t)c * 4 + 3];
    if (mut == 1) { const float a0 = w0, a1 = w1, a2 = w2; w0 = w3; w1 = a2; w2 = a1; w3 = a0; }   // tap order k -> cw[3 - k]
    float xn = n > 0 ? qkvz[c] : 0.0f;
    for (int t = 0; t < n; t++) {
        float sq[4] = {c0, c1, c2, xn};
        if (t + 1 < n) xn = qkvz[(size_t)(t + 1) * 12288 + c];
        float s = 0.0f;
        s = s + sq[0] * w0; s = s + sq[1] * w1; s = s + sq[2] * w2; s = s + sq[3] * w3;
        csil[(size_t)t * 8192 + c] = silu_s(s); c0 = sq[1]; c1 = sq[2]; c2 = sq[3];
    }
    conv[c] = c0; conv[8192 + c] = c1; conv[16384 + c] = c2;
}

// apf.inc - speed session 61 (2026-12-17): decode attention prep, 7 small launches -> 1, env APF=1.
// Decode attn prep per attention layer was 12-13 launches: k_rms2 (q heads, 16 x 64 threads), k_copy2d (gate), k_rms2 (k heads, 2 x 64),
// k_rope (q), k_rope (k), k_f2h (k -> cache), k_f2h (v -> cache), then indexer: glin k_proj (BF16 2048 -> 128), k_f2h (kraw), k_pool (every
// 4th token), glin q_proj (BF16 2048 -> 512), k_rms2 (iq), k_rope (iq). 0.131 ms per attention layer-token (~10 us per launch).
// k_aprep1 (18 blocks x 256 threads) replaces the first 7: blocks 0..15 = q head h: stage the 256 q values in LDS, copy the gate half,
// thread 0 runs k_rms2's serial double sum s += (double)(x*x) over i = 0..255 in order, sc = 1 / sqrtf(mean + eps) (same expressions),
// y = (x * sc) * w, then k_rope's rotation on dims 0..63 (fmaf(x0, cs, -(x1 * sn)), fmaf(x0, sn, x1 * cs)), write aq. Blocks 16..17 = k head:
// same rms + rope, write akn, f2h(akn) -> k cache, f2h(v) -> v cache. Same values in the same order -> bit-identical. Indexer part unchanged.
static int G_APF = 0;
__global__ __launch_bounds__(256) void k_aprep1(const float *qf, const float *qnw, float *aq, float *agate, const float *kp, const float *knw, float *akn_,
                                                const float *vp, uint16_t *kc, uint16_t *vc, const float *csq, const float *snq, const float *csk, const float *snk, float eps) {
    __shared__ float X[256]; __shared__ float sc;
    const int b = blockIdx.x, t = threadIdx.x; const bool isq = b < 16; const int h = isq ? b : b - 16;
    const float *xr = isq ? qf + (size_t)h * 512 : kp + (size_t)h * 256;
    const float *w = isq ? qnw : knw; const float *cs = isq ? csq : csk, *sn = isq ? snq : snk;
    X[t] = xr[t];
    if (isq) agate[(size_t)h * 256 + t] = qf[(size_t)h * 512 + 256 + t];
    __syncthreads();
    if (t == 0) { double s = 0; for (int i = 0; i < 256; i++) s += (double)(X[i] * X[i]); float mean = (float)(s / (double)256); sc = __fdiv_rn(1.0f, sqrtf(mean + eps)); }
    __syncthreads();
    const float v = (X[t] * sc) * w[t];
    __syncthreads();
    X[t] = v;
    __syncthreads();
    if (t < 32) { const float x0 = X[t], x1 = X[t + 32]; X[t] = fmaf(x0, cs[t], -(x1 * sn[t])); X[t + 32] = fmaf(x0, sn[t], x1 * cs[t]); }
    __syncthreads();
    const float o = X[t];
    if (isq) aq[(size_t)h * 256 + t] = o;
    else { akn_[(size_t)h * 256 + t] = o; kc[(size_t)h * 256 + t] = f2h(o); vc[(size_t)h * 256 + t] = f2h(vp[(size_t)h * 256 + t]); }
}

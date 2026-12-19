// q6gf.inc - speed session 28 (2026-12-16): grouped routed-expert Q6_K down (layers whose ffn_down_exps is Q6_K), env Q6GF=1.
// k_mmg_q6k (grp.inc) per 4-byte group g and pair: IS += sc * (sdot4(q, x) - 32 * sdot4(0x01010101, x)) = 2 dot4 + sub + mul + add.
// k_mmg_q6k_f: the 16-element byte sums of every staged activation are computed once per superblock in LDS (S16, shared by all 64 rows),
// and the 4 groups that share one scale are chained in the dot4 accumulator: IS += sc * (dot4 chain over 16 elements - 32 * S16).
// That is the same integer value (integer sums are exact in any order; int wrap-around is modular, final |IS| < 2^31 as before), and the
// float part (one fmaf per superblock in block order, same operands) is unchanged -> bit-identical. Expert ranges (G_E0/G_NE) are handled
// by the host tile list exactly as before.
static int G_Q6GF = 0;
__global__ __launch_bounds__(256) void k_mmg_q6k_f(const uint8_t *W, size_t rb, size_t estride, int N, int K, const float *yd, const int8_t *yq, int xs,
        const int *te, const int *tp, const int *tn, const int *pa, const int *po, float *out) {
    const int tile = blockIdx.x, n0 = blockIdx.y * 64, tid = threadIdx.x, r = tid & 63, tg = tid >> 6, e = te[tile], p0 = tp[tile], np = tn[tile], nb = K / 256;
    __shared__ uint32_t SW[64][53]; __shared__ int XQ[16][64]; __shared__ float XD[16]; __shared__ int S16[16][17];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; const uint8_t *wbase = W + (size_t)e * estride;
    for (int i = 0; i < nb; i++) {
        for (int k = tid; k < 64 * 105; k += 256) { const int lr = k / 105, h = k % 105, n = n0 + lr; uint16_t v = n < N ? *(const uint16_t *)(wbase + (size_t)n * rb + (size_t)i * 210 + 2 * h) : 0; ((uint16_t *)&SW[lr][0])[h] = v; }
        for (int k = tid; k < 16 * 64; k += 256) { const int lp = k >> 6, w = k & 63; XQ[lp][w] = lp < np ? *(const int *)(yq + (size_t)pa[p0 + lp] * xs + (size_t)i * 256 + 4 * w) : 0; }
        if (tid < 16) XD[tid] = tid < np ? yd[(size_t)pa[p0 + tid] * (xs / 256) + i] : 0.0f;
        __syncthreads();
        { const int lp = tid >> 4, sg = tid & 15; int s = 0; for (int u = 0; u < 4; u++) s = __builtin_amdgcn_sdot4(0x01010101, XQ[lp][4 * sg + u], s, false); S16[lp][sg] = s; }
        __syncthreads();
        const uint8_t *xb = (const uint8_t *)&SW[r][0]; int IS[4] = {0, 0, 0, 0};
#pragma unroll
        for (int h = 0; h < 2; h++) { const uint32_t *QL = (const uint32_t *)(xb + 64 * h), *QH = (const uint32_t *)(xb + 128 + 32 * h); const int8_t *SC = (const int8_t *)(xb + 192) + 8 * h;
#pragma unroll
            for (int qu = 0; qu < 4; qu++)
#pragma unroll
            for (int gh = 0; gh < 2; gh++) {
                const int sc = SC[gh + 2 * qu], sidx = 8 * h + 2 * qu + gh; uint32_t q[4];
#pragma unroll
                for (int u = 0; u < 4; u++) { const int g = 4 * gh + u; const uint32_t ql = (qu & 1) ? QL[g + 8] : QL[g]; const uint32_t nib = (qu < 2) ? (ql & 0x0F0F0F0Fu) : ((ql >> 4) & 0x0F0F0F0Fu);
                    q[u] = nib | (((QH[g] >> (2 * qu)) & 0x03030303u) << 4); }
#pragma unroll
                for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp; int d = 0;
#pragma unroll
                    for (int u = 0; u < 4; u++) d = __builtin_amdgcn_sdot4((int)q[u], XQ[lp][4 * sidx + u], d, false);
                    IS[pp] += __mul24(sc, d - 32 * S16[lp][sidx]); } } }
        const float wd = h2f(((const uint16_t *)xb)[104]);
        for (int pp = 0; pp < 4; pp++) acc[pp] = fmaf(XD[tg * 4 + pp] * wd, (float)IS[pp], acc[pp]);
        __syncthreads();
    }
    const int n = n0 + r; if (n >= N) return;
    for (int pp = 0; pp < 4; pp++) { const int lp = tg * 4 + pp; if (lp < np) out[(size_t)po[p0 + lp] * N + n] = acc[pp]; }
}

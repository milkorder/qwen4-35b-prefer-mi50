// sn3_moe.inc - Session 144 + Session 146 (2026-12-17):
// 100% GPU-resident LDS-deduplicated small-n MoE (n=2..4) with expf5-style preloaded loads & compact VGPRs + q6kb block-sum trick.
// Preserves G_E0/G_NE tensor split. Zero VRAM allocated when MTP=0.

static int *SN_NU = nullptr, *SN_UEID = nullptr, *SN_UCNT = nullptr, *SN_UTOK = nullptr, *SN_USLOT = nullptr;
static float *SN_DK = nullptr, *SN_FG = nullptr, *SN_FU = nullptr, *SN_FSW = nullptr, *SN_FDN = nullptr;
static int8_t *SN_Q = nullptr; static int16_t *SN_BS = nullptr;

static void sn3_alloc_moe() {
    if (SN_NU) return;
    SN_NU = dal<int>(1); SN_UEID = dal<int>(32); SN_UCNT = dal<int>(32);
    SN_UTOK = dal<int>(32 * 4); SN_USLOT = dal<int>(32 * 4);
    SN_DK = dal<float>(4 * 16); SN_Q = dal<int8_t>(4 * 4096); SN_BS = dal<int16_t>(4 * 256);
    SN_FG = dal<float>(32 * 512); SN_FU = dal<float>(32 * 512);
    SN_FSW = dal<float>(32 * 512); SN_FDN = dal<float>(32 * 2048);
}

__global__ void k_exp_dedup_sn(const int *ftk, int n, int *nu, int *ueid, int *ucnt, int *utok, int *uslot) {
    __shared__ int s_ftk[32], s_eid[32], s_cnt[32], s_tok[128], s_slot[128];
    const int tid = threadIdx.x, tot = n * 8;
    if (tid < tot) s_ftk[tid] = ftk[tid];
    __syncthreads();
    if (tid == 0) {
        int U = 0;
        for (int s = 0; s < tot; s++) {
            const int e = s_ftk[s], tok = s >> 3;
            int found = -1;
            for (int u = 0; u < U; u++) if (s_eid[u] == e) { found = u; break; }
            if (found < 0) { found = U++; s_eid[found] = e; s_cnt[found] = 0; }
            const int c = s_cnt[found];
            s_tok[found * 4 + c] = tok;
            s_slot[found * 4 + c] = s;
            s_cnt[found] = c + 1;
        }
        nu[0] = U;
    }
    __syncthreads();
    const int U = nu[0];
    if (tid < U) {
        ueid[tid] = s_eid[tid];
        ucnt[tid] = s_cnt[tid];
        for (int c = 0; c < s_cnt[tid]; c++) {
            utok[tid * 4 + c] = s_tok[tid * 4 + c];
            uslot[tid * 4 + c] = s_slot[tid * 4 + c];
        }
    }
}

// Compact-VGPR, preloaded deduplicated Q4_K / Q5_K expert matvec (expf5-style upfront loads, zero spills)
template <int NB, int Q5, int DUAL>
__global__ __launch_bounds__(256) void k_e_q45k3_sn(const uint8_t *W0, const uint8_t *W1, size_t rb, size_t estride, int N,
                                                    const float *yd_all, const int8_t *yq_all, const int16_t *ybs_all, int xs,
                                                    const int *nu, const int *ueid, const int *ucnt, const int *utok, const int *uslot,
                                                    float *out0, float *out1, int e0, int ne) {
    const int u = blockIdx.y;
    if (u >= nu[0]) return;
    constexpr int T = NB * 8, RPW = 64 / T, BPB = Q5 ? 176 : 144;
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, g = lane / T, ll = lane % T;
    const int n = (blockIdx.x * 4 + wv) * RPW + g;
    const uint8_t *W = (DUAL && blockIdx.z) ? W1 : W0;
    float *out = (DUAL && blockIdx.z) ? out1 : out0;
    const int e = ueid[u], cnt = ucnt[u];
    if (e < e0 || e >= e0 + ne) {
        if (ll == 0) for (int m = 0; m < cnt; m++) out[(size_t)uslot[u * 4 + m] * N + n] = 0.0f;
        return;
    }
    // Load weight superblock ONCE in compact form (wq[4], qhw, s0w/s1w/s2w, dh[NB]) -> zero VGPR spills!
    const uint8_t *row = W + (size_t)e * estride + (size_t)n * rb;
    const int i = ll >> 3, l = ll & 7;
    const uint8_t *xb = row + i * BPB;
    const uint8_t *qs = xb + (Q5 ? 48 : 16), *qh = xb + 16;
    const uint32_t qhw = Q5 ? *(const uint32_t *)(qh + 4 * l) : 0u;
    uint32_t wq[4];
#pragma unroll
    for (int j = 0; j < 4; j++) wq[j] = *(const uint32_t *)(qs + j * 32 + 4 * l);
    const uint32_t dm = *(const uint32_t *)xb;
    const float d_i = h2f((uint16_t)(dm & 0xFFFFu)), dmin_i = h2f((uint16_t)(dm >> 16));
    const uint32_t s0w = *(const uint32_t *)(xb + 4), s1w = *(const uint32_t *)(xb + 8), s2w = *(const uint32_t *)(xb + 12);
    uint8_t sb[12];
#pragma unroll
    for (int k = 0; k < 4; k++) { sb[k] = (uint8_t)(s0w >> (8 * k)); sb[4 + k] = (uint8_t)(s1w >> (8 * k)); sb[8 + k] = (uint8_t)(s2w >> (8 * k)); }

    for (int m = 0; m < cnt; m++) {
        const int slot = uslot[u * 4 + m];
        const int xidx = DUAL ? utok[u * 4 + m] : slot;
        const float yd_i = yd_all[(size_t)xidx * (xs / 256) + i];
        const int8_t *q8 = yq_all + (size_t)xidx * xs + i * 256;
        const int16_t *ybs = ybs_all + (size_t)xidx * (xs / 16) + i * 16;
        // Upfront activation loads (exact expf5 pattern -> hides global latency!)
        int xl[4], xh[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            xl[j] = *(const int *)(q8 + j * 64 + 4 * l);
            xh[j] = *(const int *)(q8 + j * 64 + 32 + 4 * l);
        }
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint32_t w = wq[j];
            uint32_t lo4 = w & 0x0F0F0F0Fu, hi4 = (w >> 4) & 0x0F0F0F0Fu;
            if (Q5) { lo4 |= ((qhw >> (2 * j)) & 0x01010101u) << 4; hi4 |= ((qhw >> (2 * j + 1)) & 0x01010101u) << 4; }
            const int lo = __builtin_amdgcn_sdot4((int)lo4, xl[j], 0, false);
            const int hi = __builtin_amdgcn_sdot4((int)hi4, xh[j], 0, false);
            int sc0, mn0, sc1, mn1; scale_min_k4(sb, 2 * j, sc0, mn0); scale_min_k4(sb, 2 * j + 1, sc1, mn1);
            sumi += sc0 * lo + sc1 * hi;
        }
        float val = (yd_i * d_i) * (float)sumi;
        if (l < 4) {
            const int bsa = ybs[4 * l], bsb = ybs[4 * l + 1], bsc = ybs[4 * l + 2], bsd = ybs[4 * l + 3];
            int sa, ma, sbb, mb; scale_min_k4(sb, 2 * l, sa, ma); scale_min_k4(sb, 2 * l + 1, sbb, mb);
            const int pr = ma * (bsa + bsb) + mb * (bsc + bsd);
            val = fmaf(-yd_i * dmin_i, (float)pr, val);
        }
#pragma unroll
        for (int sh = T >> 1; sh > 0; sh >>= 1) val += __shfl_xor(val, sh);
        if (ll == 0) out[(size_t)slot * N + n] = val;
    }
}

// Session 177: Fused gate + up + SwiGLU deduplicated Q4_K / Q5_K expert matvec (SN3_GUF=1 default / 0 baseline)
static int G_SN3_GUF = -1;
static inline bool sn3_guf_on() { if (G_SN3_GUF < 0) G_SN3_GUF = getenv("SN3_GUF") ? atoi(getenv("SN3_GUF")) : 1; return G_SN3_GUF != 0; }

template <int Q5>
__device__ __forceinline__ float q45k_dot_lane(const uint8_t *xb, int l, float yd_i, const int xl[4], const int xh[4], const int16_t *ybs) {
    const uint8_t *qs = xb + (Q5 ? 48 : 16), *qh = xb + 16;
    const uint32_t qhw = Q5 ? *(const uint32_t *)(qh + 4 * l) : 0u;
    uint32_t wq[4];
#pragma unroll
    for (int j = 0; j < 4; j++) wq[j] = *(const uint32_t *)(qs + j * 32 + 4 * l);
    const uint32_t dm = *(const uint32_t *)xb;
    const float d_i = h2f((uint16_t)(dm & 0xFFFFu)), dmin_i = h2f((uint16_t)(dm >> 16));
    const uint32_t s0w = *(const uint32_t *)(xb + 4), s1w = *(const uint32_t *)(xb + 8), s2w = *(const uint32_t *)(xb + 12);
    uint8_t sb[12];
#pragma unroll
    for (int k = 0; k < 4; k++) { sb[k] = (uint8_t)(s0w >> (8 * k)); sb[4 + k] = (uint8_t)(s1w >> (8 * k)); sb[8 + k] = (uint8_t)(s2w >> (8 * k)); }
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const uint32_t w = wq[j];
        uint32_t lo4 = w & 0x0F0F0F0Fu, hi4 = (w >> 4) & 0x0F0F0F0Fu;
        if (Q5) { lo4 |= ((qhw >> (2 * j)) & 0x01010101u) << 4; hi4 |= ((qhw >> (2 * j + 1)) & 0x01010101u) << 4; }
        const int lo = __builtin_amdgcn_sdot4((int)lo4, xl[j], 0, false);
        const int hi = __builtin_amdgcn_sdot4((int)hi4, xh[j], 0, false);
        int sc0, mn0, sc1, mn1; scale_min_k4(sb, 2 * j, sc0, mn0); scale_min_k4(sb, 2 * j + 1, sc1, mn1);
        sumi += sc0 * lo + sc1 * hi;
    }
    float val = (yd_i * d_i) * (float)sumi;
    if (l < 4) {
        const int bsa = ybs[4 * l], bsb = ybs[4 * l + 1], bsc = ybs[4 * l + 2], bsd = ybs[4 * l + 3];
        int sa, ma, sbb, mb; scale_min_k4(sb, 2 * l, sa, ma); scale_min_k4(sb, 2 * l + 1, sbb, mb);
        const int pr = ma * (bsa + bsb) + mb * (bsc + bsd);
        val = fmaf(-yd_i * dmin_i, (float)pr, val);
    }
#pragma unroll
    for (int sh = 32; sh > 0; sh >>= 1) val += __shfl_xor(val, sh);
    return val;
}

template <int NB, int Q5>
__global__ __launch_bounds__(256) void k_e_q45k3_gu_sn(const uint8_t *W0, const uint8_t *W1, size_t rb, size_t estride, int N,
                                                       const float *yd_all, const int8_t *yq_all, const int16_t *ybs_all, int xs,
                                                       const int *nu, const int *ueid, const int *ucnt, const int *utok, const int *uslot,
                                                       float *out, int e0, int ne) {
    const int u = blockIdx.y;
    if (u >= nu[0]) return;
    constexpr int T = NB * 8, BPB = Q5 ? 176 : 144;
    const int wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int ll = threadIdx.x & 63;
    const int n = blockIdx.x * 4 + wv;
    const int e = ueid[u], cnt = ucnt[u];
    if (e < e0 || e >= e0 + ne) {
        if (ll == 0) for (int m = 0; m < cnt; m++) out[(size_t)uslot[u * 4 + m] * N + n] = 0.0f;
        return;
    }
    const int i = ll >> 3, l = ll & 7;
    const size_t row_off = (size_t)e * estride + (size_t)n * rb;

    if (cnt == 1) {
        const int xidx = utok[u * 4];
        const float yd_i = yd_all[(size_t)xidx * (xs / 256) + i];
        const int8_t *q8 = yq_all + (size_t)xidx * xs + i * 256;
        const int16_t *ybs = ybs_all + (size_t)xidx * (xs / 16) + i * 16;
        int xl[4], xh[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            xl[j] = *(const int *)(q8 + j * 64 + 4 * l);
            xh[j] = *(const int *)(q8 + j * 64 + 32 + 4 * l);
        }
        const float g_val = q45k_dot_lane<Q5>(W0 + row_off + i * BPB, l, yd_i, xl, xh, ybs);
        const float u_val = q45k_dot_lane<Q5>(W1 + row_off + i * BPB, l, yd_i, xl, xh, ybs);
        if (ll == 0) out[(size_t)uslot[u * 4] * N + n] = silu_s(g_val) * u_val;
        return;
    }

    __shared__ float SG[4][4], SU[4][4];
    {
        const uint8_t *xb = W0 + row_off + i * BPB;
        const uint8_t *qs = xb + (Q5 ? 48 : 16), *qh = xb + 16;
        const uint32_t qhw = Q5 ? *(const uint32_t *)(qh + 4 * l) : 0u;
        uint32_t wq[4];
#pragma unroll
        for (int j = 0; j < 4; j++) wq[j] = *(const uint32_t *)(qs + j * 32 + 4 * l);
        const uint32_t dm = *(const uint32_t *)xb;
        const float d_i = h2f((uint16_t)(dm & 0xFFFFu)), dmin_i = h2f((uint16_t)(dm >> 16));
        const uint32_t s0w = *(const uint32_t *)(xb + 4), s1w = *(const uint32_t *)(xb + 8), s2w = *(const uint32_t *)(xb + 12);
        uint8_t sb[12];
#pragma unroll
        for (int k = 0; k < 4; k++) { sb[k] = (uint8_t)(s0w >> (8 * k)); sb[4 + k] = (uint8_t)(s1w >> (8 * k)); sb[8 + k] = (uint8_t)(s2w >> (8 * k)); }
        for (int m = 0; m < cnt; m++) {
            const int xidx = utok[u * 4 + m];
            const float yd_i = yd_all[(size_t)xidx * (xs / 256) + i];
            const int8_t *q8 = yq_all + (size_t)xidx * xs + i * 256;
            const int16_t *ybs = ybs_all + (size_t)xidx * (xs / 16) + i * 16;
            int xl[4], xh[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                xl[j] = *(const int *)(q8 + j * 64 + 4 * l);
                xh[j] = *(const int *)(q8 + j * 64 + 32 + 4 * l);
            }
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint32_t w = wq[j];
                uint32_t lo4 = w & 0x0F0F0F0Fu, hi4 = (w >> 4) & 0x0F0F0F0Fu;
                if (Q5) { lo4 |= ((qhw >> (2 * j)) & 0x01010101u) << 4; hi4 |= ((qhw >> (2 * j + 1)) & 0x01010101u) << 4; }
                const int lo = __builtin_amdgcn_sdot4((int)lo4, xl[j], 0, false);
                const int hi = __builtin_amdgcn_sdot4((int)hi4, xh[j], 0, false);
                int sc0, mn0, sc1, mn1; scale_min_k4(sb, 2 * j, sc0, mn0); scale_min_k4(sb, 2 * j + 1, sc1, mn1);
                sumi += sc0 * lo + sc1 * hi;
            }
            float val = (yd_i * d_i) * (float)sumi;
            if (l < 4) {
                const int bsa = ybs[4 * l], bsb = ybs[4 * l + 1], bsc = ybs[4 * l + 2], bsd = ybs[4 * l + 3];
                int sa, ma, sbb, mb; scale_min_k4(sb, 2 * l, sa, ma); scale_min_k4(sb, 2 * l + 1, sbb, mb);
                const int pr = ma * (bsa + bsb) + mb * (bsc + bsd);
                val = fmaf(-yd_i * dmin_i, (float)pr, val);
            }
#pragma unroll
            for (int sh = T >> 1; sh > 0; sh >>= 1) val += __shfl_xor(val, sh);
            if (ll == 0) SG[wv][m] = val;
        }
    }
    {
        const uint8_t *xb = W1 + row_off + i * BPB;
        const uint8_t *qs = xb + (Q5 ? 48 : 16), *qh = xb + 16;
        const uint32_t qhw = Q5 ? *(const uint32_t *)(qh + 4 * l) : 0u;
        uint32_t wq[4];
#pragma unroll
        for (int j = 0; j < 4; j++) wq[j] = *(const uint32_t *)(qs + j * 32 + 4 * l);
        const uint32_t dm = *(const uint32_t *)xb;
        const float d_i = h2f((uint16_t)(dm & 0xFFFFu)), dmin_i = h2f((uint16_t)(dm >> 16));
        const uint32_t s0w = *(const uint32_t *)(xb + 4), s1w = *(const uint32_t *)(xb + 8), s2w = *(const uint32_t *)(xb + 12);
        uint8_t sb[12];
#pragma unroll
        for (int k = 0; k < 4; k++) { sb[k] = (uint8_t)(s0w >> (8 * k)); sb[4 + k] = (uint8_t)(s1w >> (8 * k)); sb[8 + k] = (uint8_t)(s2w >> (8 * k)); }
        for (int m = 0; m < cnt; m++) {
            const int xidx = utok[u * 4 + m];
            const float yd_i = yd_all[(size_t)xidx * (xs / 256) + i];
            const int8_t *q8 = yq_all + (size_t)xidx * xs + i * 256;
            const int16_t *ybs = ybs_all + (size_t)xidx * (xs / 16) + i * 16;
            int xl[4], xh[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                xl[j] = *(const int *)(q8 + j * 64 + 4 * l);
                xh[j] = *(const int *)(q8 + j * 64 + 32 + 4 * l);
            }
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint32_t w = wq[j];
                uint32_t lo4 = w & 0x0F0F0F0Fu, hi4 = (w >> 4) & 0x0F0F0F0Fu;
                if (Q5) { lo4 |= ((qhw >> (2 * j)) & 0x01010101u) << 4; hi4 |= ((qhw >> (2 * j + 1)) & 0x01010101u) << 4; }
                const int lo = __builtin_amdgcn_sdot4((int)lo4, xl[j], 0, false);
                const int hi = __builtin_amdgcn_sdot4((int)hi4, xh[j], 0, false);
                int sc0, mn0, sc1, mn1; scale_min_k4(sb, 2 * j, sc0, mn0); scale_min_k4(sb, 2 * j + 1, sc1, mn1);
                sumi += sc0 * lo + sc1 * hi;
            }
            float val = (yd_i * d_i) * (float)sumi;
            if (l < 4) {
                const int bsa = ybs[4 * l], bsb = ybs[4 * l + 1], bsc = ybs[4 * l + 2], bsd = ybs[4 * l + 3];
                int sa, ma, sbb, mb; scale_min_k4(sb, 2 * l, sa, ma); scale_min_k4(sb, 2 * l + 1, sbb, mb);
                const int pr = ma * (bsa + bsb) + mb * (bsc + bsd);
                val = fmaf(-yd_i * dmin_i, (float)pr, val);
            }
#pragma unroll
            for (int sh = T >> 1; sh > 0; sh >>= 1) val += __shfl_xor(val, sh);
            if (ll == 0) SU[wv][m] = val;
        }
    }
    if (ll == 0) {
        for (int m = 0; m < cnt; m++) {
            out[(size_t)uslot[u * 4 + m] * N + n] = silu_s(SG[wv][m]) * SU[wv][m];
        }
    }
}

// Deduplicated Q6_K down (K=512, 2 superblocks) using headw k_mv_q6kb block-sum trick (half the sdot4 ops!)
__global__ __launch_bounds__(256) void k_e_q6k2_sn(const uint8_t *W, size_t rb, size_t estride, int N,
                                                   const float *yd_all, const int8_t *yq_all, const int16_t *ybs_all, int xs,
                                                   const int *nu, const int *ueid, const int *ucnt, const int *uslot,
                                                   float *out, int e0, int ne) {
    const int u = blockIdx.y;
    if (u >= nu[0]) return;
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63, g = lane >> 5, t = lane & 31;
    const int n = (blockIdx.x * 4 + wv) * 2 + g;
    const int e = ueid[u], cnt = ucnt[u];
    if (e < e0 || e >= e0 + ne) {
        if (t == 0) for (int m = 0; m < cnt; m++) out[(size_t)uslot[u * 4 + m] * N + n] = 0.0f;
        return;
    }
    const uint8_t *row = W + (size_t)e * estride + (size_t)n * rb;
    const int i = t >> 4, sub = t & 15, h = sub >> 3, l0 = 4 * (sub & 7);
    const uint8_t *xb = row + i * 210;
    const uint8_t *QL = xb + 64 * h, *QH = xb + 128 + 32 * h;
    const int8_t *SC = (const int8_t *)(xb + 192) + 8 * h;
    const uint32_t qa = ld4a2(QL + l0), qb = ld4a2(QL + 32 + l0), qh = ld4a2(QH + l0);
    uint32_t q[4];
    q[0] = (qa & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
    q[1] = (qb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4);
    q[2] = ((qa >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4);
    q[3] = ((qb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);
    const int is = l0 >> 4;
    const int scv[4] = { (int)SC[is], (int)SC[is + 2], (int)SC[is + 4], (int)SC[is + 6] };
    const int sc_sub = (int)((const int8_t *)(xb + 192))[sub];
    const float d0w = h2f(rd16(row + 208)), d1w = h2f(rd16(row + 210 + 208));

    for (int m = 0; m < cnt; m++) {
        const int slot = uslot[u * 4 + m];
        const float *yd = yd_all + (size_t)slot * (xs / 256);
        const int8_t *q8 = yq_all + (size_t)slot * xs + i * 256 + 128 * h + l0;
        const int16_t *ybs = ybs_all + (size_t)slot * (xs / 16);
        int xv[4];
#pragma unroll
        for (int qu = 0; qu < 4; qu++) xv[qu] = *(const int *)(q8 + 32 * qu);
        const int bs_sub = (int)ybs[i * 16 + sub];
        int v = -32 * sc_sub * bs_sub;
#pragma unroll
        for (int qu = 0; qu < 4; qu++) v += scv[qu] * __builtin_amdgcn_sdot4((int)q[qu], xv[qu], 0, false);
        for (int sh = 1; sh < 16; sh <<= 1) v += __shfl_xor(v, sh);
        const int I0 = __shfl(v, g * 32), I1 = __shfl(v, g * 32 + 16);
        if (t == 0) {
            float acc = 0.0f;
            acc = fmaf(yd[0] * d0w, (float)I0, acc);
            acc = fmaf(yd[1] * d1w, (float)I1, acc);
            out[(size_t)slot * N + n] = acc;
        }
    }
}

__global__ __launch_bounds__(256) void k_moe_sum_sn(const float *fdn, const float *fwn, float *fmoe) {
    const int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    const float *w = fwn + (size_t)t * 8;
    const float *d = fdn + (size_t)t * 8 * 2048;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; k++) s = fmaf(d[(size_t)k * 2048 + i], w[k], s);
    fmoe[(size_t)t * 2048 + i] = s;
}


// Session 147: Fused input Q8_K quant + expert ID deduplication in ONE launch (grid = n*8, block = 256)
__global__ __launch_bounds__(256) void k_e_quant8k_dedup_sn(const float *x, float *d, int8_t *q, int16_t *bs,
                                                            const int *ftk, int n, int *nu, int *ueid, int *ucnt, int *utok, int *uslot) {
    const int b = blockIdx.x, t = threadIdx.x, idx = b * 256 + t, lane = t & 63, wv = t >> 6;
    const float v = x[idx];
    const float ax = fabsf(v);
    float ca = ax > 0.0f ? ax : 0.0f; int ci = ax > 0.0f ? t : (1 << 20);
    for (int m = 1; m < 64; m <<= 1) {
        const float oa = __shfl_xor(ca, m); const int oi = __shfl_xor(ci, m);
        if (oa > ca || (oa == ca && oi < ci)) { ca = oa; ci = oi; }
    }
    __shared__ float SA[4]; __shared__ int SI[4]; __shared__ float SV[256];
    SV[t] = v; if (lane == 0) { SA[wv] = ca; SI[wv] = ci; }
    __syncthreads();
    float ba = SA[0]; int bi = SI[0];
    for (int k = 1; k < 4; k++) if (SA[k] > ba || (SA[k] == ba && SI[k] < bi)) { ba = SA[k]; bi = SI[k]; }
    int8_t *qb = q + (size_t)b * 256;
    if (!(ba > 0.0f)) { qb[t] = 0; if (t < 16) bs[b * 16 + t] = 0; if (t == 0) d[b] = 0.0f; }
    else {
        const float mx = SV[bi]; const float iscale = __fdiv_rn(-127.0f, mx);
        const int8_t qq = (int8_t)min(127, nearest_int(iscale * v)); qb[t] = qq;
        int s = (int)qq; for (int m = 1; m < 16; m <<= 1) s += __shfl_xor(s, m);
        if ((t & 15) == 0) bs[b * 16 + (t >> 4)] = (int16_t)s;
        if (t == 0) d[b] = __fdiv_rn(1.0f, iscale);
    }
    if (b == 0) {
        __shared__ int s_ftk[32], s_eid[32], s_cnt[32], s_tok[128], s_slot[128], s_U;
        const int tot = n * 8;
        if (t < tot) s_ftk[t] = ftk[t];
        __syncthreads();
        if (t == 0) {
            int U = 0;
            for (int s = 0; s < tot; s++) {
                const int e = s_ftk[s], tok = s >> 3;
                int found = -1;
                for (int u = 0; u < U; u++) if (s_eid[u] == e) { found = u; break; }
                if (found < 0) { found = U++; s_eid[found] = e; s_cnt[found] = 0; }
                const int c = s_cnt[found];
                s_tok[found * 4 + c] = tok;
                s_slot[found * 4 + c] = s;
                s_cnt[found] = c + 1;
            }
            nu[0] = U;
            s_U = U;
        }
        __syncthreads();
        const int U = s_U;
        if (t < U) {
            ueid[t] = s_eid[t];
            ucnt[t] = s_cnt[t];
            for (int c = 0; c < s_cnt[t]; c++) {
                utok[t * 4 + c] = s_tok[t * 4 + c];
                uslot[t * 4 + c] = s_slot[t * 4 + c];
            }
        }
    }
}

static bool experts_fast_sn(const std::string &p, int n) {
    if (!sn3_on(n) || G_MUT) return false;
    DW &wg = getW(p + "ffn_gate_exps.weight"), &wu = getW(p + "ffn_up_exps.weight"), &wd = getW(p + "ffn_down_exps.weight");
    const int tg = wg.t->type, td = wd.t->type;
    if (wu.t->type != tg || (tg != 12 && tg != 13) || wg.K != 2048 || wg.N != 512 || wu.K != 2048 || wu.N != 512 || wg.rb != wu.rb || wd.K != 512 || wd.N != 2048 || (td != 13 && td != 14)) return false;
    sn3_alloc_moe();
    hipLaunchKernelGGL(k_e_quant8k_dedup_sn, dim3(n * 8), dim3(256), 0, 0, B_mixed2, SN_DK, SN_Q, SN_BS, B_ftk, n, SN_NU, SN_UEID, SN_UCNT, SN_UTOK, SN_USLOT);
    pp_lap(PP_E1Q);
    const size_t esg = (size_t)wg.N * wg.rb, esd = (size_t)wd.N * wd.rb;
    if (sn3_guf_on()) {
        if (tg == 12) hipLaunchKernelGGL((k_e_q45k3_gu_sn<8, 0>), dim3(512 / 4, n * 8), dim3(256), 0, 0, wg.d, wu.d, wg.rb, esg, 512, SN_DK, SN_Q, SN_BS, 2048, SN_NU, SN_UEID, SN_UCNT, SN_UTOK, SN_USLOT, SN_FSW, G_E0, G_NE);
        else          hipLaunchKernelGGL((k_e_q45k3_gu_sn<8, 1>), dim3(512 / 4, n * 8), dim3(256), 0, 0, wg.d, wu.d, wg.rb, esg, 512, SN_DK, SN_Q, SN_BS, 2048, SN_NU, SN_UEID, SN_UCNT, SN_UTOK, SN_USLOT, SN_FSW, G_E0, G_NE);
        pp_lap(PP_E1GU);
        hipLaunchKernelGGL(k_e_quant8k, dim3(n * 16), dim3(256), 0, 0, SN_FSW, (const float *)nullptr, (const float *)nullptr, (float *)nullptr, 0, SN_DK, SN_Q, SN_BS);
    } else {
        if (tg == 12) hipLaunchKernelGGL((k_e_q45k3_sn<8, 0, 1>), dim3(512 / 4, n * 8, 2), dim3(256), 0, 0, wg.d, wu.d, wg.rb, esg, 512, SN_DK, SN_Q, SN_BS, 2048, SN_NU, SN_UEID, SN_UCNT, SN_UTOK, SN_USLOT, SN_FG, SN_FU, G_E0, G_NE);
        else          hipLaunchKernelGGL((k_e_q45k3_sn<8, 1, 1>), dim3(512 / 4, n * 8, 2), dim3(256), 0, 0, wg.d, wu.d, wg.rb, esg, 512, SN_DK, SN_Q, SN_BS, 2048, SN_NU, SN_UEID, SN_UCNT, SN_UTOK, SN_USLOT, SN_FG, SN_FU, G_E0, G_NE);
        pp_lap(PP_E1GU);
        hipLaunchKernelGGL(k_e_quant8k, dim3(n * 16), dim3(256), 0, 0, (const float *)nullptr, SN_FG, SN_FU, SN_FSW, 1, SN_DK, SN_Q, SN_BS);
    }
    pp_lap(PP_E1SQ);
    if (td == 13) hipLaunchKernelGGL((k_e_q45k3_sn<2, 1, 0>), dim3(2048 / 16, n * 8), dim3(256), 0, 0, wd.d, (const uint8_t *)nullptr, wd.rb, esd, 2048, SN_DK, SN_Q, SN_BS, 512, SN_NU, SN_UEID, SN_UCNT, SN_UTOK, SN_USLOT, SN_FDN, (float *)nullptr, G_E0, G_NE);
    else          hipLaunchKernelGGL(k_e_q6k2_sn, dim3(2048 / 8, n * 8), dim3(256), 0, 0, wd.d, wd.rb, esd, 2048, SN_DK, SN_Q, SN_BS, 512, SN_NU, SN_UEID, SN_UCNT, SN_USLOT, SN_FDN, G_E0, G_NE);
    pp_lap(PP_E1DN);
    hipLaunchKernelGGL(k_moe_sum_sn, dim3(8, n), dim3(256), 0, 0, SN_FDN, B_fwn, B_fmoe);
    CK(hipGetLastError());
    return true;
}


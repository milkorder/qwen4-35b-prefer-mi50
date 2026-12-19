// fapf.inc - speed session 137 (2026-12-17): env FA=1 (needs ATTB=1, n > 1, G_MOUTF != 2, A_H0 % 8 == 0, A_NH % 8 == 0).
// Fused online-softmax FlashAttention for prefill: replaces k_att_scores_k4 + k_att_chunk_s + k_att_reduce_b + k_gate_mul
// in ONE launch per ATB sub-batch, eliminating AB_sv / AB_Mo / AB_So / AB_Acc / AB_ctx HBM traffic and 6-chunk split.
// - 1 block per (8-head GQA group, token): grid (A_NH / 8, tb), block (256), __launch_bounds__(256, 3).
// - Respects QSA sparse mask AB_keep via __ballot + __popcll compaction over 256-key windows, tiled in Bc = 32 kept keys.
// - Q @ K^T uses gfx906 FP16 v_dot2_f32_f16 (__builtin_amdgcn_fdot2) with XOR-swizzled Kh[32][128] (0 bank conflicts).
// - Tile-level online softmax (half-wave 32-lane max/sum reductions, FP32 P_f[8][32] overlaid on dead Kh union).
// - P @ V accumulates in FP32 O[8] registers with coalesced FP16 V loads (unroll 2), then fuses 1/L and sigm(gate) into B_agated.
// - Total LDS = 21,616 B (<= 21,845 B -> 3 blocks/CU). Decode (n == 1) untouched; A_H0 / A_NH preserved.
static int G_FA = 0;

typedef _Float16 fa_f16x2 __attribute__((ext_vector_type(2)));

__global__ __launch_bounds__(256, 3) void k_att_fa_pf(
        const float *__restrict__ QN, const uint16_t *__restrict__ kc, const uint16_t *__restrict__ vc,
        const uint8_t *__restrict__ KEEP, int keeps, int pos0, int h0, float kq_scale,
        const float *__restrict__ GATE, float *__restrict__ OUT, int mut) {
    const int t = blockIdx.y;
    const int hl0 = blockIdx.x * 8;
    const int hd0 = h0 + hl0;
    const int kvh = hd0 / 8;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int w = tid >> 6;
    const int N = pos0 + t + 1;
    const int lim = (mut == 7) ? (N - 1) : N;

    __shared__ fa_f16x2 Qh[8][128];
    __shared__ union {
        fa_f16x2 Kh[32][128];
        float P_f[8][32];
    } U;
    __shared__ int KC[256];
    __shared__ int WN[4];
    __shared__ float M_s[8], L_s[8], ALPHA[8];

    // Load Q[8][256] FP32 -> Qh[8][128] FP16x2 once per token (coalesced float2 reads)
    const float *qbase = QN + (size_t)t * 4096 + (size_t)hd0 * 256;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const int idx = tid + i * 256; // 0..1023 (8 * 128 half2s)
        const int hh = idx >> 7;
        const int j = idx & 127;
        const float2 q2 = *(const float2 *)(qbase + (size_t)hh * 256 + 2 * j);
        Qh[hh][j] = fa_f16x2{(_Float16)q2.x, (_Float16)q2.y};
    }
    if (tid < 8) { M_s[tid] = -INFINITY; L_s[tid] = 0.0f; }
    __syncthreads();

    float O[8];
    #pragma unroll
    for (int hh = 0; hh < 8; hh++) O[hh] = 0.0f;

    const uint8_t *keep = KEEP + (size_t)t * keeps;
    const uint16_t *vbase = vc + (size_t)kvh * 256 + tid;
    const int q_hh = tid >> 5;
    const int q_ki = tid & 31;
    const int k_row0 = tid >> 5;
    const int k_l32 = tid & 31;

    for (int cb = 0; cb < lim; cb += 256) {
        const int cm = cb + tid;
        const bool kp = (cm < lim) && (keep[cm] != 0);
        const unsigned long long bm = __ballot(kp);
        const int pre = __popcll(bm & ((1ull << lane) - 1ull));
        if (lane == 0) WN[w] = __popcll(bm);
        __syncthreads();
        int base = 0, nk = 0;
        #pragma unroll
        for (int ww = 0; ww < 4; ww++) {
            const int cn = WN[ww];
            if (ww < w) base += cn;
            nk += cn;
        }
        if (kp) KC[base + pre] = cm;
        __syncthreads();
        if (nk == 0) continue;

        for (int g = 0; g < nk; g += 32) {
            const int nt = (nk - g < 32) ? (nk - g) : 32;

            // 1) Coalesced load K[nt][256] FP16 -> XOR-swizzled U.Kh[32][128]
            #pragma unroll
            for (int p = 0; p < 4; p++) {
                const int ki = p * 8 + k_row0;
                if (ki < nt) {
                    const uint4 kv = *(const uint4 *)(kc + (size_t)KC[g + ki] * 512 + (size_t)kvh * 256 + k_l32 * 8);
                    fa_f16x2 h0, h1, h2, h3;
                    __builtin_memcpy(&h0, &kv.x, 4);
                    __builtin_memcpy(&h1, &kv.y, 4);
                    __builtin_memcpy(&h2, &kv.z, 4);
                    __builtin_memcpy(&h3, &kv.w, 4);
                    const int j0 = k_l32 * 4;
                    const int sw = ki & 31;
                    U.Kh[ki][j0 ^ sw]       = h0;
                    U.Kh[ki][(j0 + 1) ^ sw] = h1;
                    U.Kh[ki][(j0 + 2) ^ sw] = h2;
                    U.Kh[ki][(j0 + 3) ^ sw] = h3;
                }
            }
            __syncthreads();

            // 2) Q @ K^T using gfx906 v_dot2_f32_f16 (0 bank conflicts)
            float s = -INFINITY;
            if (q_ki < nt) {
                float acc = 0.0f;
                const int sw = q_ki & 31;
                #pragma unroll 8
                for (int j = 0; j < 128; j++) {
                    acc = __builtin_amdgcn_fdot2(Qh[q_hh][j], U.Kh[q_ki][j ^ sw], acc, false);
                }
                s = acc * kq_scale;
            }

            // 3) Tile-level online softmax (half-wave 32-lane reductions)
            float m_tile = s;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                m_tile = fmaxf(m_tile, __shfl_xor(m_tile, off, 32));
            }
            const float m_prev = M_s[q_hh];
            const float m_new = fmaxf(m_prev, m_tile);
            const float alpha = (m_prev == -INFINITY) ? 0.0f : g_expf(m_prev - m_new);
            const float p = (q_ki < nt) ? g_expf(s - m_new) : 0.0f;
            float l_tile = p;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                l_tile += __shfl_xor(l_tile, off, 32);
            }
            __syncthreads(); // finish all U.Kh reads before overlaying U.P_f
            U.P_f[q_hh][q_ki] = p;
            if (q_ki == 0) {
                M_s[q_hh] = m_new;
                L_s[q_hh] = fmaf(L_s[q_hh], alpha, l_tile);
                ALPHA[q_hh] = alpha;
            }
            __syncthreads();

            // 4) P @ V (d = tid = 0..255, O[8] in VGPRs, coalesced V loads, unroll 2)
            #pragma unroll
            for (int hh = 0; hh < 8; hh++) O[hh] *= ALPHA[hh];
            int k = 0;
            for (; k + 1 < nt; k += 2) {
                const float v0 = h2f(vbase[(size_t)KC[g + k] * 512]);
                const float v1 = h2f(vbase[(size_t)KC[g + k + 1] * 512]);
                #pragma unroll
                for (int hh = 0; hh < 8; hh++) {
                    O[hh] = fmaf(U.P_f[hh][k], v0, O[hh]);
                    O[hh] = fmaf(U.P_f[hh][k + 1], v1, O[hh]);
                }
            }
            if (k < nt) {
                const float v0 = h2f(vbase[(size_t)KC[g + k] * 512]);
                #pragma unroll
                for (int hh = 0; hh < 8; hh++) {
                    O[hh] = fmaf(U.P_f[hh][k], v0, O[hh]);
                }
            }
            __syncthreads(); // finish all U.P_f reads before next tile writes U.Kh
        }
    }

    // 5) Fused normalize (1/L) + gate multiply (sigm(B_agate)) -> B_agated
    #pragma unroll
    for (int hh = 0; hh < 8; hh++) {
        const float l = L_s[hh];
        const float inv = (l != 0.0f) ? __fdiv_rn(1.0f, l) : 0.0f;
        const size_t idx = (size_t)t * 4096 + (size_t)(hd0 + hh) * 256 + tid;
        OUT[idx] = (O[hh] * inv) * sigm(GATE[idx]);
    }
}

// Session 138 (FA=2): 6-way split-K FlashAttention for Nmax > 512, writing per-split (M, L, O) into AB_Mo/AB_So/AB_Acc
// for k_att_reduce_b + k_gate_mul. Grid (A_NH / 8, 6, tb), block (256), __launch_bounds__(256, 3). Preserves A_H0 / A_NH.
__global__ __launch_bounds__(256, 3) void k_att_fa_pf_sk(
        const float *__restrict__ QN, const uint16_t *__restrict__ kc, const uint16_t *__restrict__ vc,
        const uint8_t *__restrict__ KEEP, int keeps, int pos0, int h0, float kq_scale,
        float *__restrict__ MO, float *__restrict__ SO, float *__restrict__ ACC, int mut) {
    const int t = blockIdx.z;
    const int hl0 = blockIdx.x * 8;
    const int hd0 = h0 + hl0;
    const int ch = blockIdx.y;
    const int kvh = hd0 / 8;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int w = tid >> 6;

    const APar a = apar(pos0 + t, mut);
    if (ch >= a.nch) return;
    const int N = a.N, n_kv = a.n_kv, cs = a.csz, c0 = ch * cs, nch = a.nch;
    const int lim = (mut == 7) ? (N - 1) : N;
    const int cend = min(min(c0 + cs, n_kv), lim);

    float *Mo = MO + (size_t)t * 96;
    float *So = SO + (size_t)t * 96;
    float *Acc = ACC + (size_t)t * 96 * 256;

    if (c0 >= cend) {
        if (tid < 8) {
            const int o = (hl0 + tid) * nch + ch;
            Mo[o] = -INFINITY;
            So[o] = -1.0f;
        }
        return;
    }

    __shared__ fa_f16x2 Qh[8][128];
    __shared__ union {
        fa_f16x2 Kh[32][128];
        float P_f[8][32];
    } U;
    __shared__ int KC[256];
    __shared__ int WN[4];
    __shared__ float M_s[8], L_s[8], ALPHA[8];

    const float *qbase = QN + (size_t)t * 4096 + (size_t)hd0 * 256;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const int idx = tid + i * 256;
        const int hh = idx >> 7;
        const int j = idx & 127;
        const float2 q2 = *(const float2 *)(qbase + (size_t)hh * 256 + 2 * j);
        Qh[hh][j] = fa_f16x2{(_Float16)q2.x, (_Float16)q2.y};
    }
    if (tid < 8) { M_s[tid] = -INFINITY; L_s[tid] = 0.0f; }
    __syncthreads();

    float O[8];
    #pragma unroll
    for (int hh = 0; hh < 8; hh++) O[hh] = 0.0f;

    const uint8_t *keep = KEEP + (size_t)t * keeps;
    const uint16_t *vbase = vc + (size_t)kvh * 256 + tid;
    const int q_hh = tid >> 5;
    const int q_ki = tid & 31;
    const int k_row0 = tid >> 5;
    const int k_l32 = tid & 31;

    for (int cb = c0; cb < cend; cb += 256) {
        const int cm = cb + tid;
        const bool kp = (cm < cend) && (keep[cm] != 0);
        const unsigned long long bm = __ballot(kp);
        const int pre = __popcll(bm & ((1ull << lane) - 1ull));
        if (lane == 0) WN[w] = __popcll(bm);
        __syncthreads();
        int base = 0, nk = 0;
        #pragma unroll
        for (int ww = 0; ww < 4; ww++) {
            const int cn = WN[ww];
            if (ww < w) base += cn;
            nk += cn;
        }
        if (kp) KC[base + pre] = cm;
        __syncthreads();
        if (nk == 0) continue;

        for (int g = 0; g < nk; g += 32) {
            const int nt = (nk - g < 32) ? (nk - g) : 32;

            #pragma unroll
            for (int p = 0; p < 4; p++) {
                const int ki = p * 8 + k_row0;
                if (ki < nt) {
                    const uint4 kv = *(const uint4 *)(kc + (size_t)KC[g + ki] * 512 + (size_t)kvh * 256 + k_l32 * 8);
                    fa_f16x2 h0v, h1v, h2v, h3v;
                    __builtin_memcpy(&h0v, &kv.x, 4);
                    __builtin_memcpy(&h1v, &kv.y, 4);
                    __builtin_memcpy(&h2v, &kv.z, 4);
                    __builtin_memcpy(&h3v, &kv.w, 4);
                    const int j0 = k_l32 * 4;
                    const int sw = ki & 31;
                    U.Kh[ki][j0 ^ sw]       = h0v;
                    U.Kh[ki][(j0 + 1) ^ sw] = h1v;
                    U.Kh[ki][(j0 + 2) ^ sw] = h2v;
                    U.Kh[ki][(j0 + 3) ^ sw] = h3v;
                }
            }
            __syncthreads();

            float s = -INFINITY;
            if (q_ki < nt) {
                float acc = 0.0f;
                const int sw = q_ki & 31;
                #pragma unroll 8
                for (int j = 0; j < 128; j++) {
                    acc = __builtin_amdgcn_fdot2(Qh[q_hh][j], U.Kh[q_ki][j ^ sw], acc, false);
                }
                s = acc * kq_scale;
            }

            float m_tile = s;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                m_tile = fmaxf(m_tile, __shfl_xor(m_tile, off, 32));
            }
            const float m_prev = M_s[q_hh];
            const float m_new = fmaxf(m_prev, m_tile);
            const float alpha = (m_prev == -INFINITY) ? 0.0f : g_expf(m_prev - m_new);
            const float p = (q_ki < nt) ? g_expf(s - m_new) : 0.0f;
            float l_tile = p;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                l_tile += __shfl_xor(l_tile, off, 32);
            }
            __syncthreads();
            U.P_f[q_hh][q_ki] = p;
            if (q_ki == 0) {
                M_s[q_hh] = m_new;
                L_s[q_hh] = fmaf(L_s[q_hh], alpha, l_tile);
                ALPHA[q_hh] = alpha;
            }
            __syncthreads();

            #pragma unroll
            for (int hh = 0; hh < 8; hh++) O[hh] *= ALPHA[hh];
            int k = 0;
            for (; k + 1 < nt; k += 2) {
                const float v0 = h2f(vbase[(size_t)KC[g + k] * 512]);
                const float v1 = h2f(vbase[(size_t)KC[g + k + 1] * 512]);
                #pragma unroll
                for (int hh = 0; hh < 8; hh++) {
                    O[hh] = fmaf(U.P_f[hh][k], v0, O[hh]);
                    O[hh] = fmaf(U.P_f[hh][k + 1], v1, O[hh]);
                }
            }
            if (k < nt) {
                const float v0 = h2f(vbase[(size_t)KC[g + k] * 512]);
                #pragma unroll
                for (int hh = 0; hh < 8; hh++) {
                    O[hh] = fmaf(U.P_f[hh][k], v0, O[hh]);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int hh = 0; hh < 8; hh++) {
        const int o = (hl0 + hh) * nch + ch;
        Acc[(size_t)o * 256 + tid] = O[hh];
        if (tid == 0) {
            Mo[o] = M_s[hh];
            So[o] = L_s[hh];
        }
    }
}

// Session 140 (FA=3): Multi-token Q-tiled (Br = 4 adjacent query tokens x 8 GQA heads = 32 queries/block)
// 6-way split-K FlashAttention for Nmax > 512. Reuses each K/V tile across 4 tokens x 8 heads (4x less K/V traffic
// than FA=2). Grid (A_NH / 8, 6, (tb + 3) / 4) = 192 blocks at ATB=64 across 60 CUs. Block (256), __launch_bounds__(256, 2).
// - Dense fast-path when pos_max < 2048 && mut != 6 (skips AB_keep global reads); unioned AB_keep + 4-bit per-token mask in sparse regions.
// - Q @ K^T: 4 waves = 4 tokens, 2 heads/thread x 16 keys (halves Kh LDS reads), v_dot2_f32_f16 on XOR-swizzled Kh[16][128].
// - P @ V: 256 threads (d = 0..255), O[4][8] (32 VGPRs), 1 coalesced FP16 V load reused across 32 FMAs.
// - Total LDS = 16,384 (Qh) + 8,192 (Kh/P_f union) + 1,024 (KC) + 256 (KM) + 16 (WN) + 384 (M/L/A) = 26,256 B (2 blocks/CU = 8 waves/CU).
// - Decode (n == 1) untouched; A_H0 / A_NH preserved.
__global__ __launch_bounds__(256, 2) void k_att_fa_pf_m4_sk(
        const float *__restrict__ QN, const uint16_t *__restrict__ kc, const uint16_t *__restrict__ vc,
        const uint8_t *__restrict__ KEEP, int keeps, int pos0, int tb, int h0, float kq_scale,
        float *__restrict__ MO, float *__restrict__ SO, float *__restrict__ ACC, int mut) {
    const int t_base = blockIdx.z * 4;
    const int hl0 = blockIdx.x * 8;
    const int hd0 = h0 + hl0;
    const int ch = blockIdx.y;
    const int kvh = hd0 / 8;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int w = tid >> 6;

    int c0_r[4], cend_r[4], nch_r[4], pos_r[4];
    int c0_u = 0x7fffffff, cend_u = 0;
    int pos_max = -1;
    bool any_active = false;

    #pragma unroll
    for (int r = 0; r < 4; r++) {
        const int t = t_base + r;
        if (t < tb) {
            const int pr = pos0 + t;
            pos_r[r] = pr;
            if (pr > pos_max) pos_max = pr;
            const APar a = apar(pr, mut);
            nch_r[r] = a.nch;
            if (ch < a.nch) {
                const int lim = (mut == 7) ? (a.N - 1) : a.N;
                const int c0 = ch * a.csz;
                const int cend = min(min(c0 + a.csz, a.n_kv), lim);
                c0_r[r] = c0;
                cend_r[r] = cend;
                if (c0 < cend) {
                    any_active = true;
                    if (c0 < c0_u) c0_u = c0;
                    if (cend > cend_u) cend_u = cend;
                } else if (tid < 8) {
                    const int o = (hl0 + tid) * a.nch + ch;
                    MO[(size_t)t * 96 + o] = -INFINITY;
                    SO[(size_t)t * 96 + o] = -1.0f;
                }
            } else {
                c0_r[r] = 0; cend_r[r] = 0;
            }
        } else {
            pos_r[r] = -1; nch_r[r] = 0; c0_r[r] = 0; cend_r[r] = 0;
        }
    }
    if (!any_active) return;

    __shared__ fa_f16x2 Qh[4][8][128];
    __shared__ union {
        fa_f16x2 Kh[16][128];
        float P_f[32][16];
    } U;
    __shared__ int KC[256];
    __shared__ uint8_t KM[256];
    __shared__ int WN[4];
    __shared__ float M_s[4][8], L_s[4][8], ALPHA[4][8];

    // Load Q[4][8][256] FP32 -> Qh[4][8][128] FP16x2 (16 float2 loads per thread across 256 threads)
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        const int t = t_base + r;
        if (t < tb && c0_r[r] < cend_r[r]) {
            const float *qbase = QN + (size_t)t * 4096 + (size_t)hd0 * 256;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const int idx = tid + i * 256;
                const int hh = idx >> 7;
                const int j = idx & 127;
                const float2 q2 = *(const float2 *)(qbase + (size_t)hh * 256 + 2 * j);
                Qh[r][hh][j] = fa_f16x2{(_Float16)q2.x, (_Float16)q2.y};
            }
        }
    }
    if (tid < 32) {
        const int r = tid >> 3, hh = tid & 7;
        M_s[r][hh] = -INFINITY;
        L_s[r][hh] = 0.0f;
    }
    __syncthreads();

    float O[4][8];
    #pragma unroll
    for (int r = 0; r < 4; r++)
        #pragma unroll
        for (int hh = 0; hh < 8; hh++) O[r][hh] = 0.0f;

    const bool dense_fast = (pos_max < 2048) && (mut != 6);
    const uint16_t *vbase = vc + (size_t)kvh * 256 + tid;

    // Q @ K^T mapping: 4 waves = 4 tokens (r = w), 4 head-pairs per wave (hp = (lane >> 4) * 2), 16 keys (ki = lane & 15)
    const int q_r = w;
    const int q_h0 = ((lane >> 4) & 3) * 2;
    const int q_ki = lane & 15;

    // K load mapping: 256 threads = 8 rows x 32 threads/row (2 passes -> 16 rows)
    const int k_row0 = tid >> 5;
    const int k_l32 = tid & 31;

    for (int cb = c0_u; cb < cend_u; cb += 256) {
        const int cm = cb + tid;
        uint8_t mask = 0;
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            if (cm >= c0_r[r] && cm < cend_r[r]) {
                if (dense_fast || KEEP[(size_t)(t_base + r) * keeps + cm] != 0) {
                    mask |= (uint8_t)(1u << r);
                }
            }
        }
        const bool any_kp = (mask != 0);
        const unsigned long long bm = __ballot(any_kp);
        const int pre = __popcll(bm & ((1ull << lane) - 1ull));
        if (lane == 0) WN[w] = __popcll(bm);
        __syncthreads();
        int base = 0, nk = 0;
        #pragma unroll
        for (int ww = 0; ww < 4; ww++) {
            const int cn = WN[ww];
            if (ww < w) base += cn;
            nk += cn;
        }
        if (any_kp) {
            KC[base + pre] = cm;
            KM[base + pre] = mask;
        }
        __syncthreads();
        if (nk == 0) continue;

        for (int g = 0; g < nk; g += 16) {
            const int nt = (nk - g < 16) ? (nk - g) : 16;

            // 1) Coalesced load K[nt][256] FP16 -> XOR-swizzled U.Kh[16][128]
            #pragma unroll
            for (int p = 0; p < 2; p++) {
                const int ki = p * 8 + k_row0;
                if (ki < nt) {
                    const uint4 kv = *(const uint4 *)(kc + (size_t)KC[g + ki] * 512 + (size_t)kvh * 256 + k_l32 * 8);
                    fa_f16x2 h0v, h1v, h2v, h3v;
                    __builtin_memcpy(&h0v, &kv.x, 4);
                    __builtin_memcpy(&h1v, &kv.y, 4);
                    __builtin_memcpy(&h2v, &kv.z, 4);
                    __builtin_memcpy(&h3v, &kv.w, 4);
                    const int j0 = k_l32 * 4;
                    const int sw = ki & 15;
                    U.Kh[ki][j0 ^ sw]       = h0v;
                    U.Kh[ki][(j0 + 1) ^ sw] = h1v;
                    U.Kh[ki][(j0 + 2) ^ sw] = h2v;
                    U.Kh[ki][(j0 + 3) ^ sw] = h3v;
                }
            }
            __syncthreads();

            // 2) Q @ K^T: 2 heads per thread, reusing each Kh[q_ki][j ^ sw] load twice
            const bool k_valid = (q_ki < nt) && (((KM[g + q_ki] >> q_r) & 1u) != 0);
            float s0 = -INFINITY, s1 = -INFINITY;
            if (k_valid) {
                float a0 = 0.0f, a1 = 0.0f;
                const int sw = q_ki & 15;
                #pragma unroll 8
                for (int j = 0; j < 128; j++) {
                    const fa_f16x2 kv = U.Kh[q_ki][j ^ sw];
                    a0 = __builtin_amdgcn_fdot2(Qh[q_r][q_h0][j],     kv, a0, false);
                    a1 = __builtin_amdgcn_fdot2(Qh[q_r][q_h0 + 1][j], kv, a1, false);
                }
                s0 = a0 * kq_scale;
                s1 = a1 * kq_scale;
            }

            // 3) 16-lane sub-wave online softmax for both heads (q_h0, q_h0 + 1)
            float m0 = s0, m1 = s1;
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                m0 = fmaxf(m0, __shfl_xor(m0, off, 16));
                m1 = fmaxf(m1, __shfl_xor(m1, off, 16));
            }
            const float mp0 = M_s[q_r][q_h0],     mp1 = M_s[q_r][q_h0 + 1];
            const float mn0 = fmaxf(mp0, m0),     mn1 = fmaxf(mp1, m1);
            const float al0 = (m0 == -INFINITY) ? 1.0f : ((mp0 == -INFINITY) ? 0.0f : g_expf(mp0 - mn0));
            const float al1 = (m1 == -INFINITY) ? 1.0f : ((mp1 == -INFINITY) ? 0.0f : g_expf(mp1 - mn1));
            const float p0 = k_valid ? g_expf(s0 - mn0) : 0.0f;
            const float p1 = k_valid ? g_expf(s1 - mn1) : 0.0f;
            float l0 = p0, l1 = p1;
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                l0 += __shfl_xor(l0, off, 16);
                l1 += __shfl_xor(l1, off, 16);
            }
            __syncthreads();
            U.P_f[q_r * 8 + q_h0][q_ki]     = p0;
            U.P_f[q_r * 8 + q_h0 + 1][q_ki] = p1;
            if (q_ki == 0) {
                M_s[q_r][q_h0]     = mn0;
                M_s[q_r][q_h0 + 1] = mn1;
                L_s[q_r][q_h0]     = fmaf(L_s[q_r][q_h0],     al0, l0);
                L_s[q_r][q_h0 + 1] = fmaf(L_s[q_r][q_h0 + 1], al1, l1);
                ALPHA[q_r][q_h0]     = al0;
                ALPHA[q_r][q_h0 + 1] = al1;
            }
            __syncthreads();

            // 4) P @ V: 1 coalesced V load reused across all 4 tokens x 8 heads = 32 FMAs
            #pragma unroll
            for (int r = 0; r < 4; r++)
                #pragma unroll
                for (int hh = 0; hh < 8; hh++) O[r][hh] *= ALPHA[r][hh];

            int k = 0;
            for (; k + 1 < nt; k += 2) {
                const float v0 = h2f(vbase[(size_t)KC[g + k] * 512]);
                const float v1 = h2f(vbase[(size_t)KC[g + k + 1] * 512]);
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    #pragma unroll
                    for (int hh = 0; hh < 8; hh++) {
                        O[r][hh] = fmaf(U.P_f[r * 8 + hh][k],     v0, O[r][hh]);
                        O[r][hh] = fmaf(U.P_f[r * 8 + hh][k + 1], v1, O[r][hh]);
                    }
                }
            }
            if (k < nt) {
                const float v0 = h2f(vbase[(size_t)KC[g + k] * 512]);
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    #pragma unroll
                    for (int hh = 0; hh < 8; hh++)
                        O[r][hh] = fmaf(U.P_f[r * 8 + hh][k], v0, O[r][hh]);
            }
            __syncthreads();
        }
    }

    // 5) Write per-split (M, L, O) into AB_Mo / AB_So / AB_Acc for k_att_reduce_b
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        const int t = t_base + r;
        if (t < tb && c0_r[r] < cend_r[r]) {
            const int nch = nch_r[r];
            float *Mo = MO + (size_t)t * 96;
            float *So = SO + (size_t)t * 96;
            float *Acc = ACC + (size_t)t * 96 * 256;
            #pragma unroll
            for (int hh = 0; hh < 8; hh++) {
                const int o = (hl0 + hh) * nch + ch;
                Acc[(size_t)o * 256 + tid] = O[r][hh];
                if (tid == 0) {
                    Mo[o] = M_s[r][hh];
                    So[o] = (L_s[r][hh] == 0.0f) ? -1.0f : L_s[r][hh];
                }
            }
        }
    }
}

// Session 153: High-split-K small-n (n = 2..4) FlashAttention + fused reduce+gate for MTP verify.
// Grid dim3(tb, A_NH / 8, nch): blockIdx.x = t so verify tokens for the same (kvh, ch) run adjacent
// and share K/V in L2; fills all 60 CUs (102 blocks at 512, 192 blocks at 4k vs 36 before).
// Reuses existing AB_Mo/AB_So/AB_Acc (ATB * 96 slots -> zero extra VRAM). A_H0/A_NH preserved.
__global__ __launch_bounds__(256, 3) void k_att_fa_dec_sk(
        const float *__restrict__ QN, const uint16_t *__restrict__ kc, const uint16_t *__restrict__ vc,
        const uint8_t *__restrict__ KEEP, int keeps, int pos0, int h0, float kq_scale,
        int nch, int cs, int stride_t,
        float *__restrict__ MO, float *__restrict__ SO, float *__restrict__ ACC, int mut) {
    const int t = blockIdx.x;
    const int hl0 = blockIdx.y * 8;
    const int hd0 = h0 + hl0;
    const int ch = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int w = tid >> 6;
    const int kvh = hd0 / 8;

    const APar a = apar(pos0 + t, mut);
    const int N = a.N, n_kv = a.n_kv;
    const int lim = (mut == 7) ? (N - 1) : N;
    const int c0 = ch * cs;
    const int cend = min(min(c0 + cs, n_kv), lim);

    float *Mo = MO + (size_t)t * stride_t;
    float *So = SO + (size_t)t * stride_t;
    float *Acc = ACC + (size_t)t * stride_t * 256;

    if (c0 >= cend) {
        if (tid < 8) {
            const int o = (hl0 + tid) * nch + ch;
            Mo[o] = -INFINITY;
            So[o] = -1.0f;
        }
        return;
    }

    __shared__ fa_f16x2 Qh[8][128];
    __shared__ union {
        fa_f16x2 Kh[32][128];
        float P_f[8][32];
    } U;
    __shared__ int KC[256];
    __shared__ int WN[4];
    __shared__ float M_s[8], L_s[8], ALPHA[8];

    const float *qbase = QN + (size_t)t * 4096 + (size_t)hd0 * 256;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const int idx = tid + i * 256;
        const int hh = idx >> 7;
        const int j = idx & 127;
        const float2 q2 = *(const float2 *)(qbase + (size_t)hh * 256 + 2 * j);
        Qh[hh][j] = fa_f16x2{(_Float16)q2.x, (_Float16)q2.y};
    }
    if (tid < 8) { M_s[tid] = -INFINITY; L_s[tid] = 0.0f; }
    __syncthreads();

    float O[8];
    #pragma unroll
    for (int hh = 0; hh < 8; hh++) O[hh] = 0.0f;

    const uint8_t *keep = KEEP + (size_t)t * keeps;
    const uint16_t *vbase = vc + (size_t)kvh * 256 + tid;
    const int q_hh = tid >> 5;
    const int q_ki = tid & 31;
    const int k_row0 = tid >> 5;
    const int k_l32 = tid & 31;

    for (int cb = c0; cb < cend; cb += 256) {
        const int cm = cb + tid;
        const bool kp = (cm < cend) && (keep[cm] != 0);
        const unsigned long long bm = __ballot(kp);
        const int pre = __popcll(bm & ((1ull << lane) - 1ull));
        if (lane == 0) WN[w] = __popcll(bm);
        __syncthreads();
        int base = 0, nk = 0;
        #pragma unroll
        for (int ww = 0; ww < 4; ww++) {
            const int cn = WN[ww];
            if (ww < w) base += cn;
            nk += cn;
        }
        if (kp) KC[base + pre] = cm;
        __syncthreads();
        if (nk == 0) continue;

        for (int g = 0; g < nk; g += 32) {
            const int nt = (nk - g < 32) ? (nk - g) : 32;

            #pragma unroll
            for (int p = 0; p < 4; p++) {
                const int ki = p * 8 + k_row0;
                if (ki < nt) {
                    const uint4 kv = *(const uint4 *)(kc + (size_t)KC[g + ki] * 512 + (size_t)kvh * 256 + k_l32 * 8);
                    fa_f16x2 h0v, h1v, h2v, h3v;
                    __builtin_memcpy(&h0v, &kv.x, 4);
                    __builtin_memcpy(&h1v, &kv.y, 4);
                    __builtin_memcpy(&h2v, &kv.z, 4);
                    __builtin_memcpy(&h3v, &kv.w, 4);
                    const int j0 = k_l32 * 4;
                    const int sw = ki & 31;
                    U.Kh[ki][j0 ^ sw]       = h0v;
                    U.Kh[ki][(j0 + 1) ^ sw] = h1v;
                    U.Kh[ki][(j0 + 2) ^ sw] = h2v;
                    U.Kh[ki][(j0 + 3) ^ sw] = h3v;
                }
            }
            __syncthreads();

            float s = -INFINITY;
            if (q_ki < nt) {
                float acc = 0.0f;
                const int sw = q_ki & 31;
                #pragma unroll 8
                for (int j = 0; j < 128; j++) {
                    acc = __builtin_amdgcn_fdot2(Qh[q_hh][j], U.Kh[q_ki][j ^ sw], acc, false);
                }
                s = acc * kq_scale;
            }

            float m_tile = s;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                m_tile = fmaxf(m_tile, __shfl_xor(m_tile, off, 32));
            }
            const float m_prev = M_s[q_hh];
            const float m_new = fmaxf(m_prev, m_tile);
            const float alpha = (m_prev == -INFINITY) ? 0.0f : g_expf(m_prev - m_new);
            const float p = (q_ki < nt) ? g_expf(s - m_new) : 0.0f;
            float l_tile = p;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                l_tile += __shfl_xor(l_tile, off, 32);
            }
            __syncthreads();
            U.P_f[q_hh][q_ki] = p;
            if (q_ki == 0) {
                M_s[q_hh] = m_new;
                L_s[q_hh] = fmaf(L_s[q_hh], alpha, l_tile);
                ALPHA[q_hh] = alpha;
            }
            __syncthreads();

            #pragma unroll
            for (int hh = 0; hh < 8; hh++) O[hh] *= ALPHA[hh];
            int k = 0;
            for (; k + 1 < nt; k += 2) {
                const float v0 = h2f(vbase[(size_t)KC[g + k] * 512]);
                const float v1 = h2f(vbase[(size_t)KC[g + k + 1] * 512]);
                #pragma unroll
                for (int hh = 0; hh < 8; hh++) {
                    O[hh] = fmaf(U.P_f[hh][k], v0, O[hh]);
                    O[hh] = fmaf(U.P_f[hh][k + 1], v1, O[hh]);
                }
            }
            if (k < nt) {
                const float v0 = h2f(vbase[(size_t)KC[g + k] * 512]);
                #pragma unroll
                for (int hh = 0; hh < 8; hh++) {
                    O[hh] = fmaf(U.P_f[hh][k], v0, O[hh]);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int hh = 0; hh < 8; hh++) {
        const int o = (hl0 + hh) * nch + ch;
        Acc[(size_t)o * 256 + tid] = O[hh];
        if (tid == 0) {
            Mo[o] = M_s[hh];
            So[o] = L_s[hh];
        }
    }
}

__global__ __launch_bounds__(256) void k_att_reduce_gate_sk(
        const float *__restrict__ MO, const float *__restrict__ SO, const float *__restrict__ ACC,
        int nch, int stride_t, int h0, const float *__restrict__ GATE, float *__restrict__ GATED) {
    const int t = blockIdx.y, hl = blockIdx.x, hd = h0 + hl, d = threadIdx.x;
    const float *Mo = MO + (size_t)t * stride_t;
    const float *So = SO + (size_t)t * stride_t;
    const float *Acc = ACC + (size_t)t * stride_t * 256;
    float Mf = -INFINITY, Sf = 0.0f, Vf = 0.0f;
    for (int ch = 0; ch < nch; ch++) {
        const int o = hl * nch + ch;
        const float Sc = So[o];
        if (Sc <= 0.0f) continue;
        const float Mc = Mo[o];
        const float Mn = fmaxf(Mf, Mc);
        const float so = g_expf(Mf - Mn);
        const float sn = g_expf(Mc - Mn);
        Vf = fmaf(Vf, so, Acc[(size_t)o * 256 + d] * sn);
        Sf = fmaf(Sf, so, Sc * sn);
        Mf = Mn;
    }
    if (Sf != 0.0f) { float inv = __fdiv_rn(1.0f, Sf); Vf *= inv; }
    const size_t gi = (size_t)t * 4096 + (size_t)hd * 256 + d;
    GATED[gi] = Vf * sigm(GATE[gi]);
}

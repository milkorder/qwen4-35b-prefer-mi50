// mtp.inc - Session 143 Phase 2A + 2B + 2C: MTP block 40 + 3-snapshot GPU rollback + end-to-end MTP=1 (n_draft=2) loop
// Reference: llama.cpp build-906 src/models/qwen4exp.cpp graph_mtp() lines 590-683, common/speculative.cpp 2098-2431.
// Gated on G_MTP (env MTP): MTP=0 allocates zero VRAM, loads zero blk.40 weights, and is 100% bit-identical to q35e_fa2_2048.


static int mtp_ndraft() {
    static int nd = -1;
    if (nd < 0) {
        nd = getenv("MTP_NDRAFT") ? atoi(getenv("MTP_NDRAFT")) : 2;
        if (nd < 2) nd = 2;
        if (nd > 3) nd = 3;
    }
    return nd;
}

static float *MTP_ZERO_H = nullptr, *MTP_EMB = nullptr, *MTP_ENORM = nullptr, *MTP_HNORM = nullptr;
static float *MTP_EH_IN = nullptr, *MTP_RES = nullptr, *MTP_H1 = nullptr, *MTP_H2 = nullptr;
static float *MTP_H_PEND = nullptr, *MTP_R_VER = nullptr, *MTP_CHUNK_R = nullptr;
static constexpr int MTP_CATCH_CHUNK = 256;
static uint8_t *MTP_TE_B = nullptr; static float *MTP_EH_CHUNK = nullptr;

// 3-snapshot GPU rollback buffers (30 GDN layers x (conv 3*8192 + ssm 32*16384) + PLE_HIST 9*8192)
static constexpr int MTP_N_SNAP = 3;
static constexpr int MTP_N_SEGS = 61; // 30 conv + 30 ssm + 1 PLE_HIST
static constexpr size_t MTP_SNAP_FLOATS = (size_t)30 * (3 * 8192 + 32 * 16384) + 9 * 8192; // 16,539,648 floats = 63.09375 MiB
static float *MTP_SNAP = nullptr;            // contiguous [MTP_N_SNAP * MTP_SNAP_FLOATS] = 189.28125 MiB
static float **MTP_SEG_PTRS = nullptr;       // device array [61] of live state pointers
static size_t *MTP_SEG_OFFS = nullptr;       // device array [61] of float offsets within one snapshot slot
static size_t *MTP_SEG_N4   = nullptr;       // device array [61] of float4 counts
static size_t MTP_LAYER_CONV_OFF[40], MTP_LAYER_SSM_OFF[40], MTP_PLE_OFF = 0;

static float *mtp_snap_conv(int slot, int il) { return MTP_SNAP + (size_t)slot * MTP_SNAP_FLOATS + MTP_LAYER_CONV_OFF[il]; }
static float *mtp_snap_ssm (int slot, int il) { return MTP_SNAP + (size_t)slot * MTP_SNAP_FLOATS + MTP_LAYER_SSM_OFF[il]; }
static float *mtp_snap_ple (int slot)         { return MTP_SNAP + (size_t)slot * MTP_SNAP_FLOATS + MTP_PLE_OFF; }

static size_t mtp_bytes() {
    if (!G_MTP) return 0;
    const int nv = mtp_ndraft() + 1;
    size_t work = (size_t)(8192 + 8192 + 2048 + 8192 + 4 * 4096 + 8192 * 4 + (size_t)nv * 8192 + (size_t)MTP_CATCH_CHUNK * (8192 + 4 * 4096)) * 4 + (size_t)MTP_CATCH_CHUNK * 2048 + 13 * 16;
    size_t snap = (size_t)MTP_N_SNAP * MTP_SNAP_FLOATS * 4 + 16 + MTP_N_SEGS * (sizeof(float *) + 2 * sizeof(size_t)) + 48;
    return work + snap;
}

static void alloc_mtp() {
    if (!G_MTP) return;
    MTP_ZERO_H  = dal<float>(8192);
    MTP_EMB     = dal<float>(8192);
    MTP_ENORM   = dal<float>(2048);
    MTP_HNORM   = dal<float>(8192);
    MTP_EH_IN   = dal<float>(4 * 4096);
    MTP_RES     = dal<float>(8192);
    MTP_H1      = dal<float>(8192);
    MTP_H2      = dal<float>(8192);
    MTP_H_PEND  = dal<float>(8192);
    MTP_R_VER   = dal<float>((size_t)(mtp_ndraft() + 1) * 8192);
    MTP_CHUNK_R = dal<float>((size_t)MTP_CATCH_CHUNK * 8192);
    MTP_TE_B = dal<uint8_t>((size_t)MTP_CATCH_CHUNK * 2048);
    MTP_EH_CHUNK = dal<float>((size_t)MTP_CATCH_CHUNK * 4 * 4096);

    MTP_SNAP     = dal<float>((size_t)MTP_N_SNAP * MTP_SNAP_FLOATS);
    MTP_SEG_PTRS = dal<float *>(MTP_N_SEGS);
    MTP_SEG_OFFS = dal<size_t>(MTP_N_SEGS);
    MTP_SEG_N4   = dal<size_t>(MTP_N_SEGS);

    float *hp[MTP_N_SEGS];
    size_t ho[MTP_N_SEGS], hn4[MTP_N_SEGS];
    int k = 0;
    size_t off = 0;
    for (int il = 0; il < 40; il++) {
        MTP_LAYER_CONV_OFF[il] = 0; MTP_LAYER_SSM_OFF[il] = 0;
        if (!is_recr(il)) continue;
        MTP_LAYER_CONV_OFF[il] = off;
        hp[k] = ST[il].conv; ho[k] = off; hn4[k] = (3 * 8192) / 4; off += 3 * 8192; k++;
        MTP_LAYER_SSM_OFF[il] = off;
        hp[k] = ST[il].ssm;  ho[k] = off; hn4[k] = (32 * 16384) / 4; off += 32 * 16384; k++;
    }
    MTP_PLE_OFF = off;
    hp[k] = PLE_HIST; ho[k] = off; hn4[k] = (9 * 8192) / 4; off += 9 * 8192; k++;
    if (k != MTP_N_SEGS || off != MTP_SNAP_FLOATS) { fprintf(stderr, "alloc_mtp: seg mismatch %d %zu\n", k, off); exit(5); }
    CK(hipMemcpy(MTP_SEG_PTRS, hp, sizeof(hp), hipMemcpyHostToDevice));
    CK(hipMemcpy(MTP_SEG_OFFS, ho, sizeof(ho), hipMemcpyHostToDevice));
    CK(hipMemcpy(MTP_SEG_N4,   hn4, sizeof(hn4), hipMemcpyHostToDevice));
}

// Single-launch vectorized float4 GPU snapshot save (dir=0) / restore (dir=1) for all 30 GDN (S + conv) + PLE_HIST
__global__ void k_mtp_snap_xfer(float *snap_slot, float * const *ptrs, const size_t *offs, const size_t *n4s, int dir) {
    const int seg = blockIdx.y;
    float4 *st = (float4 *)ptrs[seg];
    float4 *sn = (float4 *)(snap_slot + offs[seg]);
    const size_t n4 = n4s[seg];
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (dir == 0) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) sn[i] = st[i];
    } else {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) st[i] = sn[i];
    }
}

static void mtp_snap_save(int slot) {
    hipLaunchKernelGGL(k_mtp_snap_xfer, dim3(8, MTP_N_SEGS), dim3(256), 0, 0,
                       MTP_SNAP + (size_t)slot * MTP_SNAP_FLOATS, MTP_SEG_PTRS, MTP_SEG_OFFS, MTP_SEG_N4, 0);
}

static void mtp_snap_restore(int slot) {
    hipLaunchKernelGGL(k_mtp_snap_xfer, dim3(8, MTP_N_SEGS), dim3(256), 0, 0,
                       MTP_SNAP + (size_t)slot * MTP_SNAP_FLOATS, MTP_SEG_PTRS, MTP_SEG_OFFS, MTP_SEG_N4, 1);
}

// Concat [e_norm (2048, repeated across 4 streams) ; h_norm[s] (2048)] -> eh_in[s * 4096 + 0..4095]
__global__ void k_mtp_eh_concat(const float *e_norm, const float *h_norm, float *eh_in) {
    const int s = blockIdx.x;
    float *dst = eh_in + (size_t)s * 4096;
    const float *hr = h_norm + (size_t)s * 2048;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        dst[i] = e_norm[i];
        dst[2048 + i] = hr[i];
    }
}

// Session 156: Pinned host ring buffer for race-free async token embedding H2D + fused parallel k_mtp_eh_prep_b
static uint8_t *MTP_TE_PIN = nullptr;
static int MTP_TE_RING = 0;
static double G_MTP_T_EHPREP = 0.0, G_MTP_T_EHPROJ = 0.0, G_MTP_T_L40 = 0.0;
static bool G_MTP_SUBT = false;
static void mtp_ensure_te_pin() {
    if (MTP_TE_PIN) return;
    CK(hipHostMalloc(&MTP_TE_PIN, (size_t)8 * TE_RB));
}
__global__ __launch_bounds__(256) void k_mtp_eh_prep_b(const uint8_t *te_b, size_t te_rb, const float *h_base, int is_first_zero,
                                                       const float *w_en, const float *w_hn, float *eh_out);

// Prepare eh_proj output [8192] for one token into dst_res (fused parallel enorm+hnorm+concat + pinned async H2D)
static void mtp_eh_one(int tok, const float *h_in, float *dst_res) {
    double t0 = G_MTP_SUBT ? now_s() : 0.0;
    mtp_ensure_te_pin();
    uint8_t *hslot = MTP_TE_PIN + (size_t)(MTP_TE_RING & 3) * TE_RB;
    MTP_TE_RING++;
    const GFile &gf = MD.f[TE_T->shard - 1];
    if (pread(gf.fd, hslot, TE_RB, TE_T->abs_off + (size_t)tok * TE_RB) != (ssize_t)TE_RB) {
        perror("pread token_embd"); exit(5);
    }
    CK(hipMemcpyAsync(MTP_TE_B, hslot, TE_RB, hipMemcpyHostToDevice, 0));
    hipLaunchKernelGGL(k_mtp_eh_prep_b, dim3(1), dim3(256), 0, 0, MTP_TE_B, TE_RB, h_in, 0,
                       FW("blk.40.nextn.enorm.weight"), FW("blk.40.nextn.hnorm.weight"), MTP_EH_IN);
    if (G_MTP_SUBT) { CK(hipDeviceSynchronize()); G_MTP_T_EHPREP += now_s() - t0; }
    double t1 = G_MTP_SUBT ? now_s() : 0.0;
    if (q5kf_on()) glin_b("blk.40.nextn.eh_proj.weight", MTP_EH_IN, dst_res, 4);
    else for (int s = 0; s < 4; s++) glin("blk.40.nextn.eh_proj.weight", MTP_EH_IN + (size_t)s * 4096, dst_res + (size_t)s * 2048);
    if (G_MTP_SUBT) { CK(hipDeviceSynchronize()); G_MTP_T_EHPROJ += now_s() - t1; }
}

// Single-step MTP block 40 forward
static void mtp_step(int tok, const float *h_in, int pos, float *h_out, float *logits_out) {
    mtp_eh_one(tok, h_in, MTP_RES);
    double t2 = G_MTP_SUBT ? now_s() : 0.0;
    if (BATCH > 1) layer_span(40, MTP_RES, pos, 1, nullptr);
    else layer_tok(40, MTP_RES, pos, nullptr);
    if (G_MTP_SUBT) { CK(hipDeviceSynchronize()); G_MTP_T_L40 += now_s() - t2; }
    if (h_out) CK(hipMemcpyAsync(h_out, MTP_RES, 8192 * sizeof(float), hipMemcpyDeviceToDevice));
    if (logits_out) {
        hc_mix(MTP_RES, "blk.40.nextn.hc_head_norm.weight", "blk.40.nextn.hc_head_down.weight", "blk.40.nextn.hc_head_up.weight", false, O_mixed, nullptr);
        glin("output.weight", O_mixed, logits_out);
    }
}

// Batched blk.40 prefill catch-up on prompt tokens [0..P-1], pairing tok[0] with zeros and tok[p] with R_trunk[p-1]
// Batched IQ4_NL embed + enorm(2048) + hnorm(8192) + 4-slice concat for m tokens in 1 kernel!
__global__ __launch_bounds__(256) void k_mtp_eh_prep_b(const uint8_t *te_b, size_t te_rb, const float *h_base, int is_first_zero,
                                                       const float *w_en, const float *w_hn, float *eh_out) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 63, wv = tid >> 6;
    __shared__ float emb[2048];
    __shared__ float sw[4];
    // 1. Dequant token embedding (IQ4_NL, 2048 floats) + sum of squares for enorm
    const uint8_t *tb = te_b + (size_t)t * te_rb;
    double esum = 0.0;
    for (int e = tid; e < 2048; e += 256) {
        const uint8_t *b = tb + (e >> 5) * 18;
        const int j = e & 31;
        const float d = h2f(rd16(b));
        const int q = j < 16 ? (b[2 + j] & 0x0F) : (b[2 + j - 16] >> 4);
        const float v = d * (float)KV_IQ4NL[q];
        emb[e] = v;
        esum += (double)v * (double)v;
    }
    float ef = (float)esum;
    for (int m = 32; m > 0; m >>= 1) ef += __shfl_xor(ef, m);
    if (lane == 0) sw[wv] = ef;
    __syncthreads();
    const float esc = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) * (1.0f / 2048.0f) + 1e-6f);
    for (int e = tid; e < 2048; e += 256) emb[e] = (emb[e] * esc) * w_en[e];
    __syncthreads();
    // 2. hnorm over 8192 floats (if is_first_zero && t == 0, h is all zeros -> hnorm is 0)
    const float *hin = (is_first_zero && t == 0) ? nullptr : (h_base + (size_t)(t - (is_first_zero ? 1 : 0)) * 8192);
    float hsc = 0.0f;
    if (hin) {
        double hsum = 0.0;
        for (int i = tid; i < 8192; i += 256) { const float v = hin[i]; hsum += (double)v * (double)v; }
        float hf = (float)hsum;
        for (int m = 32; m > 0; m >>= 1) hf += __shfl_xor(hf, m);
        if (lane == 0) sw[wv] = hf;
        __syncthreads();
        hsc = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) * (1.0f / 8192.0f) + 1e-6f);
    }
    // 3. Write 4 slices [e_norm(2048), h_norm_slice(2048)] into eh_out[(t*4 + s)*4096]
    for (int s = 0; s < 4; s++) {
        float *dst = eh_out + ((size_t)t * 4 + s) * 4096;
        for (int e = tid; e < 2048; e += 256) {
            dst[e] = emb[e];
            dst[2048 + e] = hin ? ((hin[s * 2048 + e] * hsc) * w_hn[s * 2048 + e]) : 0.0f;
        }
    }
}

static void mtp_eh_batch(const int *toks_ptr, const float *h_base, int is_first_zero, int m, float *dst_res) {
    static std::vector<uint8_t> hbuf;
    hbuf.resize((size_t)m * TE_RB);
    const GFile &gf = MD.f[TE_T->shard - 1];
    for (int t = 0; t < m; t++) {
        if (pread(gf.fd, hbuf.data() + (size_t)t * TE_RB, TE_RB, TE_T->abs_off + (size_t)toks_ptr[t] * TE_RB) != (ssize_t)TE_RB) {
            perror("pread token_embd batch"); exit(5);
        }
    }
    if (m <= 4) {
        mtp_ensure_te_pin();
        uint8_t *bslot = MTP_TE_PIN + (size_t)4 * TE_RB;
        memcpy(bslot, hbuf.data(), (size_t)m * TE_RB);
        CK(hipMemcpyAsync(MTP_TE_B, bslot, (size_t)m * TE_RB, hipMemcpyHostToDevice, 0));
    } else {
        CK(hipMemcpy(MTP_TE_B, hbuf.data(), (size_t)m * TE_RB, hipMemcpyHostToDevice));
    }
    hipLaunchKernelGGL(k_mtp_eh_prep_b, dim3(m), dim3(256), 0, 0, MTP_TE_B, TE_RB, h_base, is_first_zero,
                       FW("blk.40.nextn.enorm.weight"), FW("blk.40.nextn.hnorm.weight"), MTP_EH_CHUNK);
    glin_b("blk.40.nextn.eh_proj.weight", MTP_EH_CHUNK, dst_res, m * 4);
}

// Session 169: env B40KV=1 (default) KV-only blk.40 prompt catch-up / B40KV=0 old full layer_span(40).
static int G_B40KV = -1;
static inline bool b40kv_on() { if (G_B40KV < 0) G_B40KV = getenv("B40KV") ? atoi(getenv("B40KV")) : 1; return G_B40KV != 0; }
// Session 170: env B40SKV=1 (default) KV-only blk.40 decode b40_sync (graph + non-graph paths) / B40SKV=0 old full blk.40.
// b40_sync only needs ST[40]'s K, V, raw + pooled indexer K caches (its blk.40 output MTP_RES / MTP_CHUNK_R is overwritten by the next
// draft / sync eh_proj before any read; next draft input is MTP_H_PEND = trunk R). 2x_draft (needs full blk.40 output + head) untouched.
static int G_B40SKV = -1;
static inline bool b40skv_on() { if (G_B40SKV < 0) G_B40SKV = getenv("B40SKV") ? atoi(getenv("B40SKV")) : 1; return G_B40SKV != 0; }
static void mtp_catchup_batched(const std::vector<int> &toks, const float *R_trunk, int P) {
    const int ch = std::min(MTP_CATCH_CHUNK, BATCH > 1 ? BATCH : 1);
    if (ch <= 1) {
        mtp_step(toks[0], MTP_ZERO_H, 0, nullptr, nullptr);
        for (int p = 1; p < P; p++) mtp_step(toks[p], R_trunk + (size_t)(p - 1) * 8192, p, nullptr, nullptr);
        return;
    }
    for (int c = 0; c < P; c += ch) {
        const int m = std::min(ch, P - c);
        if (q5kf_on()) {
            const float *h_base = (c == 0) ? R_trunk : (R_trunk + (size_t)(c - 1) * 8192);
            mtp_eh_batch(toks.data() + c, h_base, c == 0 ? 1 : 0, m, MTP_CHUNK_R);
        } else {
            for (int t = 0; t < m; t++) {
                const int p = c + t;
                const float *h_in = (p == 0) ? MTP_ZERO_H : (R_trunk + (size_t)(p - 1) * 8192);
                mtp_eh_one(toks[p], h_in, MTP_CHUNK_R + (size_t)t * 8192);
            }
        }
        if (b40kv_on()) layer_span_kv_only(40, MTP_CHUNK_R, c, m); else   // session 169: KV-only catch-up (B40KV=1 default)
        layer_span(40, MTP_CHUNK_R, c, m, nullptr);
    }
}

static void mtp_top10(const float *x, int n, int id[10], float v[10]) {
    for (int k = 0; k < 10; k++) { id[k] = -1; v[k] = -1e30f; }
    for (int i = 0; i < n; i++) {
        float xi = x[i];
        if (xi <= v[9]) continue;
        int k = 9;
        while (k > 0 && xi > v[k - 1]) { v[k] = v[k - 1]; id[k] = id[k - 1]; k--; }
        v[k] = xi; id[k] = i;
    }
}

static void mtp_top5(const float *x, int n, int id[5], float v[5]) {
    int i10[10]; float v10[10]; mtp_top10(x, n, i10, v10);
    for (int k = 0; k < 5; k++) { id[k] = i10[k]; v[k] = v10[k]; }
}

static void mtp_write_bin(const std::string &path, const float *d_ptr, size_t n) {
    std::vector<float> h(n);
    CK(hipMemcpy(h.data(), d_ptr, n * sizeof(float), hipMemcpyDeviceToHost));
    FILE *f = fopen(path.c_str(), "wb");
    if (!f || fwrite(h.data(), sizeof(float), n, f) != n) { perror(path.c_str()); exit(2); }
    fclose(f);
}


template <int T>
__global__ __launch_bounds__(256) void k_mv_q6kb_sn(const uint8_t *W, size_t rb, int N,
                                                    const float *yd_all, const int8_t *yq_all, const int16_t *ybs_all, float *out) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63;
    int n = blockIdx.x * 4 + wv;
    const bool ok = n < N;
    if (!ok) n = N - 1;
    const uint8_t *row = W + (size_t)n * rb;
    // Unpack weight row ONCE for all T tokens (k=0 -> superblocks 0..3, k=1 -> superblocks 4..7)
    int v[T][2];
    for (int k = 0; k < 2; k++) {
        const int t = lane + 64 * k, i = t >> 4, sub = t & 15, h = sub >> 3, l0 = 4 * (sub & 7);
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
        const int sc0 = (int)SC[is], sc1 = (int)SC[is + 2], sc2 = (int)SC[is + 4], sc3 = (int)SC[is + 6];
        const int sc_sub = (int)((const int8_t *)(xb + 192))[sub];
#pragma unroll
        for (int j = 0; j < T; j++) {
            const int8_t *q8 = yq_all + (size_t)j * 2048 + i * 256 + 128 * h + l0;
            const int16_t *ybs = ybs_all + (size_t)j * 128;
            int acc = -32 * sc_sub * (int)ybs[i * 16 + sub];
            acc += sc0 * __builtin_amdgcn_sdot4((int)q[0], *(const int *)(q8), 0, false);
            acc += sc1 * __builtin_amdgcn_sdot4((int)q[1], *(const int *)(q8 + 32), 0, false);
            acc += sc2 * __builtin_amdgcn_sdot4((int)q[2], *(const int *)(q8 + 64), 0, false);
            acc += sc3 * __builtin_amdgcn_sdot4((int)q[3], *(const int *)(q8 + 96), 0, false);
            v[j][k] = acc;
        }
    }
    float dw[8];
    if (lane == 0 && ok) {
#pragma unroll
        for (int i = 0; i < 8; i++) dw[i] = h2f(rd16(row + i * 210 + 208));
    }
#pragma unroll
    for (int j = 0; j < T; j++) {
        for (int m = 1; m < 16; m <<= 1) { v[j][0] += __shfl_xor(v[j][0], m); v[j][1] += __shfl_xor(v[j][1], m); }
        int IS[8];
        for (int i = 0; i < 4; i++) { IS[i] = __shfl(v[j][0], 16 * i); IS[4 + i] = __shfl(v[j][1], 16 * i); }
        if (lane == 0 && ok) {
            const float *yd = yd_all + (size_t)j * 8;
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; i++) acc = fmaf(yd[i] * dw[i], (float)IS[i], acc);
            out[(size_t)j * N + n] = acc;
        }
    }
}



// Session 147: Low-VGPR coalesced uint4-LDS Q6_K n=3 LM head + 2-stage parallel GPU top-5 (also used for blk.40 draft d0/d1!)
static constexpr int MTP_TOP5_CHUNKS = 64;
static float *MTP_LOGITS3 = nullptr;
static int *MTP_P5_ID = nullptr, *MTP_TOP5_ID = nullptr;
static float *MTP_P5_V = nullptr, *MTP_TOP5_V = nullptr;

static void mtp_ensure_head_bufs() {
    if (MTP_LOGITS3) return;
    const int nv = mtp_ndraft() + 1;
    MTP_LOGITS3 = dal<float>((size_t)nv * 248320);
    MTP_P5_ID   = dal<int>(nv * MTP_TOP5_CHUNKS * 5);
    MTP_P5_V    = dal<float>(nv * MTP_TOP5_CHUNKS * 5);
    MTP_TOP5_ID = dal<int>(nv * 5);
    MTP_TOP5_V  = dal<float>(nv * 5);
}

// 2-stage parallel GPU top-5: Stage 1 (64 blocks x n_rows, 256 threads/block -> full MI50 occupancy!)
__global__ __launch_bounds__(256) void k_top5_p1(const float *logits, int N, int *p5_id, float *p5_v) {
    const int c = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    const int chunk = (N + MTP_TOP5_CHUNKS - 1) / MTP_TOP5_CHUNKS;
    const int i0 = c * chunk, i1 = min(N, i0 + chunk);
    const float *x = logits + (size_t)row * N;
    int lid[5] = {-1, -1, -1, -1, -1};
    float lv[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    for (int i = i0 + tid; i < i1; i += 256) {
        const float xi = x[i];
        if (xi <= lv[4]) continue;
        int k = 4;
        while (k > 0 && xi > lv[k - 1]) { lv[k] = lv[k - 1]; lid[k] = lid[k - 1]; k--; }
        lv[k] = xi; lid[k] = i;
    }
    __shared__ int SID[256][5];
    __shared__ float SV[256][5];
    for (int k = 0; k < 5; k++) { SID[tid][k] = lid[k]; SV[tid][k] = lv[k]; }
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            int aid[5], bid[5]; float av[5], bv[5];
            for (int k = 0; k < 5; k++) { aid[k] = SID[tid][k]; av[k] = SV[tid][k]; bid[k] = SID[tid + s][k]; bv[k] = SV[tid + s][k]; }
            int ia = 0, ib = 0;
            for (int k = 0; k < 5; k++) {
                if (av[ia] > bv[ib] || (av[ia] == bv[ib] && aid[ia] < bid[ib])) { SID[tid][k] = aid[ia]; SV[tid][k] = av[ia]; ia++; }
                else { SID[tid][k] = bid[ib]; SV[tid][k] = bv[ib]; ib++; }
            }
        }
        __syncthreads();
    }
    if (tid < 5) {
        const int off = (row * MTP_TOP5_CHUNKS + c) * 5 + tid;
        p5_id[off] = SID[0][tid];
        p5_v[off] = SV[0][tid];
    }
}

// Stage 2: merge 64 chunk top-5s per row (grid = n_rows, block = 64)
__global__ __launch_bounds__(64) void k_top5_p2(const int *p5_id, const float *p5_v, int *out_id, float *out_v) {
    const int row = blockIdx.x, tid = threadIdx.x;
    __shared__ int SID[64][5];
    __shared__ float SV[64][5];
    const int base = (row * MTP_TOP5_CHUNKS + tid) * 5;
    for (int k = 0; k < 5; k++) { SID[tid][k] = p5_id[base + k]; SV[tid][k] = p5_v[base + k]; }
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s) {
            int aid[5], bid[5]; float av[5], bv[5];
            for (int k = 0; k < 5; k++) { aid[k] = SID[tid][k]; av[k] = SV[tid][k]; bid[k] = SID[tid + s][k]; bv[k] = SV[tid + s][k]; }
            int ia = 0, ib = 0;
            for (int k = 0; k < 5; k++) {
                if (av[ia] > bv[ib] || (av[ia] == bv[ib] && aid[ia] < bid[ib])) { SID[tid][k] = aid[ia]; SV[tid][k] = av[ia]; ia++; }
                else { SID[tid][k] = bid[ib]; SV[tid][k] = bv[ib]; ib++; }
            }
        }
        __syncthreads();
    }
    if (tid < 5) {
        out_id[row * 5 + tid] = SID[0][tid];
        out_v[row * 5 + tid] = SV[0][tid];
    }
}

// Session 154: Persistent register-cached Q6_K LM-head matvec + fused argmax for blk.40 draft (n=1, K=2048).
// Loads q8_K activations ONCE per lane before the row loop and precomputes 32 * sdot4(0x01010101, x) outside the loop
// (0 activation loads and half the sdot4s per row, 0 extra global loads), loads SC as 2 dwords instead of 8 sbytes,
// preloads superblock FP16 d on sub==0 lanes before the dot loop (0 post-shuffle stalls), and fuses block-level argmax
// (eliminates 1 MiB O_logits write + 1 MiB k_top5_p1 read). Bit-identical arithmetic to k_mv_q6kf. Zero extra VRAM.
__global__ __launch_bounds__(256) void k_mv_q6kf_argmax1(
        const uint8_t *__restrict__ W, size_t rb, int N,
        const float *__restrict__ yd, const int8_t *__restrict__ yq,
        int *__restrict__ out_id, float *__restrict__ out_v) {
    const int wv = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int wid = blockIdx.x * 4 + wv;
    const int nwaves = gridDim.x * 4;

    int x0[4], x1[4], off0[4], off1[4];
    const int t0 = lane, i0 = t0 >> 4, sub0 = t0 & 15, h0 = sub0 >> 3, l0 = 4 * (sub0 & 7);
    const int8_t *q8_0 = yq + i0 * 256 + 128 * h0 + l0;
    const int8_t *q8_1 = yq + (i0 + 4) * 256 + 128 * h0 + l0;
    #pragma unroll
    for (int qu = 0; qu < 4; qu++) {
        x0[qu] = *(const int *)(q8_0 + 32 * qu);
        x1[qu] = *(const int *)(q8_1 + 32 * qu);
        off0[qu] = 32 * __builtin_amdgcn_sdot4(0x01010101, x0[qu], 0, false);
        off1[qu] = 32 * __builtin_amdgcn_sdot4(0x01010101, x1[qu], 0, false);
    }
    const int is = l0 >> 4;
    const int sh = is * 8;
    const float yd0 = yd[0], yd1 = yd[1], yd2 = yd[2], yd3 = yd[3];
    const float yd4 = yd[4], yd5 = yd[5], yd6 = yd[6], yd7 = yd[7];

    float best_v = -INFINITY;
    int best_id = 0;

    for (int n = wid; n < N; n += nwaves) {
        const uint8_t *row = W + (size_t)n * rb;
        const uint8_t *xb0 = row + i0 * 210;
        const uint8_t *xb1 = row + (i0 + 4) * 210;
        const uint8_t *QL0 = xb0 + 64 * h0, *QH0 = xb0 + 128 + 32 * h0, *SC0 = xb0 + 192 + 8 * h0;
        const uint8_t *QL1 = xb1 + 64 * h0, *QH1 = xb1 + 128 + 32 * h0, *SC1 = xb1 + 192 + 8 * h0;

        const uint32_t qa0 = ld4a2(QL0 + l0), qb0 = ld4a2(QL0 + 32 + l0), qh0 = ld4a2(QH0 + l0);
        const uint32_t sc0a = ld4a2(SC0), sc0b = ld4a2(SC0 + 4);
        const uint16_t d0 = (sub0 == 0) ? rd16(xb0 + 208) : 0;

        const uint32_t qa1 = ld4a2(QL1 + l0), qb1 = ld4a2(QL1 + 32 + l0), qh1 = ld4a2(QH1 + l0);
        const uint32_t sc1a = ld4a2(SC1), sc1b = ld4a2(SC1 + 4);
        const uint16_t d1 = (sub0 == 0) ? rd16(xb1 + 208) : 0;

        uint32_t q0[4];
        q0[0] = (qa0 & 0x0F0F0F0Fu) | ((qh0 & 0x03030303u) << 4);
        q0[1] = (qb0 & 0x0F0F0F0Fu) | (((qh0 >> 2) & 0x03030303u) << 4);
        q0[2] = ((qa0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 4) & 0x03030303u) << 4);
        q0[3] = ((qb0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 6) & 0x03030303u) << 4);
        int v0 = (int)(int8_t)(sc0a >> sh) * (__builtin_amdgcn_sdot4((int)q0[0], x0[0], 0, false) - off0[0])
               + (int)(int8_t)(sc0a >> (sh + 16)) * (__builtin_amdgcn_sdot4((int)q0[1], x0[1], 0, false) - off0[1])
               + (int)(int8_t)(sc0b >> sh) * (__builtin_amdgcn_sdot4((int)q0[2], x0[2], 0, false) - off0[2])
               + (int)(int8_t)(sc0b >> (sh + 16)) * (__builtin_amdgcn_sdot4((int)q0[3], x0[3], 0, false) - off0[3]);

        uint32_t q1[4];
        q1[0] = (qa1 & 0x0F0F0F0Fu) | ((qh1 & 0x03030303u) << 4);
        q1[1] = (qb1 & 0x0F0F0F0Fu) | (((qh1 >> 2) & 0x03030303u) << 4);
        q1[2] = ((qa1 >> 4) & 0x0F0F0F0Fu) | (((qh1 >> 4) & 0x03030303u) << 4);
        q1[3] = ((qb1 >> 4) & 0x0F0F0F0Fu) | (((qh1 >> 6) & 0x03030303u) << 4);
        int v1 = (int)(int8_t)(sc1a >> sh) * (__builtin_amdgcn_sdot4((int)q1[0], x1[0], 0, false) - off1[0])
               + (int)(int8_t)(sc1a >> (sh + 16)) * (__builtin_amdgcn_sdot4((int)q1[1], x1[1], 0, false) - off1[1])
               + (int)(int8_t)(sc1b >> sh) * (__builtin_amdgcn_sdot4((int)q1[2], x1[2], 0, false) - off1[2])
               + (int)(int8_t)(sc1b >> (sh + 16)) * (__builtin_amdgcn_sdot4((int)q1[3], x1[3], 0, false) - off1[3]);

        #pragma unroll
        for (int m = 1; m < 16; m <<= 1) { v0 += __shfl_xor(v0, m); v1 += __shfl_xor(v1, m); }

        const int is0 = __shfl(v0, 0),  is1 = __shfl(v0, 16), is2 = __shfl(v0, 32), is3 = __shfl(v0, 48);
        const int is4 = __shfl(v1, 0),  is5 = __shfl(v1, 16), is6 = __shfl(v1, 32), is7 = __shfl(v1, 48);
        const int h0d = __shfl((int)d0, 0),  h1d = __shfl((int)d0, 16), h2d = __shfl((int)d0, 32), h3d = __shfl((int)d0, 48);
        const int h4d = __shfl((int)d1, 0),  h5d = __shfl((int)d1, 16), h6d = __shfl((int)d1, 32), h7d = __shfl((int)d1, 48);

        if (lane == 0) {
            float acc = 0.0f;
            acc = fmaf(yd0 * h2f((uint16_t)h0d), (float)is0, acc);
            acc = fmaf(yd1 * h2f((uint16_t)h1d), (float)is1, acc);
            acc = fmaf(yd2 * h2f((uint16_t)h2d), (float)is2, acc);
            acc = fmaf(yd3 * h2f((uint16_t)h3d), (float)is3, acc);
            acc = fmaf(yd4 * h2f((uint16_t)h4d), (float)is4, acc);
            acc = fmaf(yd5 * h2f((uint16_t)h5d), (float)is5, acc);
            acc = fmaf(yd6 * h2f((uint16_t)h6d), (float)is6, acc);
            acc = fmaf(yd7 * h2f((uint16_t)h7d), (float)is7, acc);
            if (acc > best_v || (acc == best_v && n < best_id)) { best_v = acc; best_id = n; }
        }
    }

    __shared__ float sv[4];
    __shared__ int si[4];
    if (lane == 0) { sv[wv] = best_v; si[wv] = best_id; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sv[0]; int bi = si[0];
        #pragma unroll
        for (int w = 1; w < 4; w++) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        }
        out_id[blockIdx.x] = bi;
        out_v[blockIdx.x] = bv;
    }
}

__global__ __launch_bounds__(256) void k_argmax_p2(const int *__restrict__ in_id, const float *__restrict__ in_v, int nb, int *__restrict__ out_id) {
    const int tid = threadIdx.x;
    float bv = -INFINITY; int bi = 0;
    for (int i = tid; i < nb; i += 256) {
        const float v = in_v[i]; const int id = in_id[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float v = sv[tid + s]; const int id = si[tid + s];
            if (v > sv[tid] || (v == sv[tid] && id < si[tid])) { sv[tid] = v; si[tid] = id; }
        }
        __syncthreads();
    }
    if (tid == 0) out_id[0] = si[0];
}

static int mtp_gpu_argmax1(const float *logits, int N);
static void mtp_draft_head_gpu(float *res_in) {
    hc_mix_b(res_in, 1, "blk.40.nextn.hc_head_norm.weight", "blk.40.nextn.hc_head_down.weight", "blk.40.nextn.hc_head_up.weight", false, O_mixed, nullptr);
    DW &wo = getW("output.weight");
    hipLaunchKernelGGL(k_q5k_quant8k, dim3(8), dim3(256), 0, 0, O_mixed, Q5B_DK, Q5B_Q, Q5B_BS);
    constexpr int NB = 360;
    hipLaunchKernelGGL(k_mv_q6kf_argmax1, dim3(NB), dim3(256), 0, 0, wo.d, wo.rb, wo.N, Q5B_DK, Q5B_Q, MTP_P5_ID, MTP_P5_V);
    hipLaunchKernelGGL(k_argmax_p2, dim3(1), dim3(256), 0, 0, MTP_P5_ID, MTP_P5_V, NB, MTP_TOP5_ID);
}
static int mtp_draft_head_argmax(float *res_in) {
    mtp_ensure_head_bufs();
    DW &wo = getW("output.weight");
    if (wo.t->type == 14 && wo.K == 2048 && q5kf_on()) {
        q5k_ensure(8);
        mtp_draft_head_gpu(res_in);
        int tok = 0;
        CK(hipMemcpy(&tok, MTP_TOP5_ID, sizeof(int), hipMemcpyDeviceToHost));
        return tok;
    }
    hc_mix_b(res_in, 1, "blk.40.nextn.hc_head_norm.weight", "blk.40.nextn.hc_head_down.weight", "blk.40.nextn.hc_head_up.weight", false, O_mixed, nullptr);
    glin("output.weight", O_mixed, O_logits);
    return mtp_gpu_argmax1(O_logits, wo.N);
}

static int mtp_gpu_argmax1(const float *logits, int N) {
    mtp_ensure_head_bufs();
    hipLaunchKernelGGL(k_top5_p1, dim3(MTP_TOP5_CHUNKS, 1), dim3(256), 0, 0, logits, N, MTP_P5_ID, MTP_P5_V);
    hipLaunchKernelGGL(k_top5_p2, dim3(1), dim3(64), 0, 0, MTP_P5_ID, MTP_P5_V, MTP_TOP5_ID, MTP_TOP5_V);
    int tok = 0;
    CK(hipMemcpy(&tok, MTP_TOP5_ID, sizeof(int), hipMemcpyDeviceToHost));
    return tok;
}

// Session 155: Persistent register-cached Q6_K n=NV verify LM head + fused block-level top-5.
// Loads NV q8_K activations & ybs ONCE per lane outside the row loop (0 activation/ybs loads per row),
// loads SC as 2 dwords (extracting sc_sub from the same 2 dwords -> 0 sbyte loads), preloads FP16 d on
// sub==0 lanes upfront (0 post-shuffle stalls), and keeps running top-5 in 480 B LDS with only NV worst_v
// floats in registers (eliminating 3 MiB MTP_LOGITS3 write + 3 MiB k_top5_p1 read). Zero extra VRAM.
// Processes k=0 then k=1 sequentially after issuing loads to keep VGPRs <= 80 (>= 3 waves/SIMD, 0 spills).
template <int T, int OVL>
__global__ __launch_bounds__(256, 3) void k_mv_q6kf_sn_top5(
        const uint8_t *__restrict__ W, size_t rb, int N,
        const float *__restrict__ yd_all, const int8_t *__restrict__ yq_all, const int16_t *__restrict__ ybs_all,
        int *__restrict__ p5_id, float *__restrict__ p5_v) {
    const int wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), lane = threadIdx.x & 63;
    const int wid = blockIdx.x * 4 + wv;
    const int nwaves = gridDim.x * 4;

    const int i0 = lane >> 4, sub0 = lane & 15, h0 = sub0 >> 3, l0 = 4 * (sub0 & 7);
    const int is = l0 >> 4, sh = is * 8;
    const int sc_sub_sh = (sub0 & 3) * 8;
    const bool sc_sub_hi = (sub0 & 7) >= 4;

    // Session 180: Session 178 LDS YD cache dropped; direct yd_all loads (as Session 179 no-YD form).
    int x0[T][4], x1[T][4], bs0[T], bs1[T];
    #pragma unroll
    for (int j = 0; j < T; j++) {
        const int8_t *q8_0 = yq_all + (size_t)j * 2048 + i0 * 256 + 128 * h0 + l0;
        const int8_t *q8_1 = yq_all + (size_t)j * 2048 + (i0 + 4) * 256 + 128 * h0 + l0;
        #pragma unroll
        for (int qu = 0; qu < 4; qu++) {
            x0[j][qu] = *(const int *)(q8_0 + 32 * qu);
            x1[j][qu] = *(const int *)(q8_1 + 32 * qu);
        }
        const int16_t *ybs = ybs_all + (size_t)j * 128;
        bs0[j] = -32 * (int)ybs[i0 * 16 + sub0];
        bs1[j] = -32 * (int)ybs[(i0 + 4) * 16 + sub0];
    }

    __shared__ int WI[4][T][5];
    __shared__ float WV[4][T][5];
    if (lane < 5) {
        #pragma unroll
        for (int j = 0; j < T; j++) { WI[wv][j][lane] = -1; WV[wv][j][lane] = -1e30f; }
    }
    float worst_v[T];
    #pragma unroll
    for (int j = 0; j < T; j++) worst_v[j] = -1e30f;

    for (int n = wid; n < N; n += nwaves) {
        const uint8_t *row = W + (size_t)n * rb;
        float acc_row[T];
        #pragma unroll
        for (int j = 0; j < T; j++) acc_row[j] = 0.0f;
        // Session 180: Half 1 raw weight values prefetched before Half 0 compute when OVL=1.
        uint32_t qa1 = 0, qb1 = 0, qh1 = 0, sc1a = 0, sc1b = 0; uint16_t d1 = 0;

        // Half 0 (superblocks 0..3)
        {
            const uint8_t *xb = row + i0 * 210;
            const uint8_t *QL = xb + 64 * h0, *QH = xb + 128 + 32 * h0, *SC = xb + 192 + 8 * h0;
            const uint32_t qa = ld4a2(QL + l0), qb = ld4a2(QL + 32 + l0), qh = ld4a2(QH + l0);
            const uint32_t sca = ld4a2(SC), scb = ld4a2(SC + 4);
            const uint16_t d = (sub0 == 0) ? rd16(xb + 208) : 0;

            // Session 180: Q6H_OVL=1 -> issue Half 1 raw weight loads before Half 0 compute (unpack Half 1 only after Half 0).
            if constexpr (OVL) {
                const uint8_t *xb1 = row + (i0 + 4) * 210;
                const uint8_t *QL1 = xb1 + 64 * h0, *QH1 = xb1 + 128 + 32 * h0, *SC1 = xb1 + 192 + 8 * h0;
                qa1 = ld4a2(QL1 + l0); qb1 = ld4a2(QL1 + 32 + l0); qh1 = ld4a2(QH1 + l0);
                sc1a = ld4a2(SC1); sc1b = ld4a2(SC1 + 4);
                d1 = (sub0 == 0) ? rd16(xb1 + 208) : 0;
            }

            const uint32_t q0 = (qa & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
            const uint32_t q1 = (qb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4);
            const uint32_t q2 = ((qa >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4);
            const uint32_t q3 = ((qb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);
            const int s0 = (int)(int8_t)(sca >> sh);
            const int s1 = (int)(int8_t)(sca >> (sh + 16));
            const int s2 = (int)(int8_t)(scb >> sh);
            const int s3 = (int)(int8_t)(scb >> (sh + 16));
            const int sc_sub = (int)(int8_t)((sc_sub_hi ? scb : sca) >> sc_sub_sh);

            const int hd0 = __shfl((int)d, 0), hd1 = __shfl((int)d, 16), hd2 = __shfl((int)d, 32), hd3 = __shfl((int)d, 48);

            #pragma unroll
            for (int j = 0; j < T; j++) {
                int v = sc_sub * bs0[j];
                v += s0 * __builtin_amdgcn_sdot4((int)q0, x0[j][0], 0, false);
                v += s1 * __builtin_amdgcn_sdot4((int)q1, x0[j][1], 0, false);
                v += s2 * __builtin_amdgcn_sdot4((int)q2, x0[j][2], 0, false);
                v += s3 * __builtin_amdgcn_sdot4((int)q3, x0[j][3], 0, false);
                #pragma unroll
                for (int m = 1; m < 16; m <<= 1) v += __shfl_xor(v, m);
                const int is0 = __shfl(v, 0), is1 = __shfl(v, 16), is2 = __shfl(v, 32), is3 = __shfl(v, 48);
                const float *yd = yd_all + (size_t)j * 8;
                if (lane == 0) {
                    float a = 0.0f;
                    a = fmaf(yd[0] * h2f((uint16_t)hd0), (float)is0, a);
                    a = fmaf(yd[1] * h2f((uint16_t)hd1), (float)is1, a);
                    a = fmaf(yd[2] * h2f((uint16_t)hd2), (float)is2, a);
                    a = fmaf(yd[3] * h2f((uint16_t)hd3), (float)is3, a);
                    acc_row[j] = a;
                }
            }
        }

        // Half 1 (superblocks 4..7)
        {
            uint32_t qa, qb, qh, sca, scb; uint16_t d;
            if constexpr (OVL) {
                qa = qa1; qb = qb1; qh = qh1; sca = sc1a; scb = sc1b; d = d1;
            } else {
                const uint8_t *xb = row + (i0 + 4) * 210;
                const uint8_t *QL = xb + 64 * h0, *QH = xb + 128 + 32 * h0, *SC = xb + 192 + 8 * h0;
                qa = ld4a2(QL + l0); qb = ld4a2(QL + 32 + l0); qh = ld4a2(QH + l0);
                sca = ld4a2(SC); scb = ld4a2(SC + 4);
                d = (sub0 == 0) ? rd16(xb + 208) : 0;
            }

            const uint32_t q0 = (qa & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
            const uint32_t q1 = (qb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4);
            const uint32_t q2 = ((qa >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4);
            const uint32_t q3 = ((qb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);
            const int s0 = (int)(int8_t)(sca >> sh);
            const int s1 = (int)(int8_t)(sca >> (sh + 16));
            const int s2 = (int)(int8_t)(scb >> sh);
            const int s3 = (int)(int8_t)(scb >> (sh + 16));
            const int sc_sub = (int)(int8_t)((sc_sub_hi ? scb : sca) >> sc_sub_sh);

            const int hd4 = __shfl((int)d, 0), hd5 = __shfl((int)d, 16), hd6 = __shfl((int)d, 32), hd7 = __shfl((int)d, 48);

            #pragma unroll
            for (int j = 0; j < T; j++) {
                int v = sc_sub * bs1[j];
                v += s0 * __builtin_amdgcn_sdot4((int)q0, x1[j][0], 0, false);
                v += s1 * __builtin_amdgcn_sdot4((int)q1, x1[j][1], 0, false);
                v += s2 * __builtin_amdgcn_sdot4((int)q2, x1[j][2], 0, false);
                v += s3 * __builtin_amdgcn_sdot4((int)q3, x1[j][3], 0, false);
                #pragma unroll
                for (int m = 1; m < 16; m <<= 1) v += __shfl_xor(v, m);
                const int is4 = __shfl(v, 0), is5 = __shfl(v, 16), is6 = __shfl(v, 32), is7 = __shfl(v, 48);
                const float *yd = yd_all + (size_t)j * 8;
                if (lane == 0) {
                    float a = acc_row[j];
                    a = fmaf(yd[4] * h2f((uint16_t)hd4), (float)is4, a);
                    a = fmaf(yd[5] * h2f((uint16_t)hd5), (float)is5, a);
                    a = fmaf(yd[6] * h2f((uint16_t)hd6), (float)is6, a);
                    a = fmaf(yd[7] * h2f((uint16_t)hd7), (float)is7, a);
                    if (a > worst_v[j]) {
                        int k = 4;
                        while (k > 0 && (a > WV[wv][j][k - 1] || (a == WV[wv][j][k - 1] && n < WI[wv][j][k - 1]))) {
                            WV[wv][j][k] = WV[wv][j][k - 1];
                            WI[wv][j][k] = WI[wv][j][k - 1];
                            k--;
                        }
                        WV[wv][j][k] = a;
                        WI[wv][j][k] = n;
                        worst_v[j] = WV[wv][j][4];
                    }
                }
            }
        }
    }

    __syncthreads();
    if (threadIdx.x < T) {
        const int j = threadIdx.x;
        int bid[5]; float bv[5];
        for (int k = 0; k < 5; k++) { bid[k] = WI[0][j][k]; bv[k] = WV[0][j][k]; }
        for (int w = 1; w < 4; w++) {
            int aid[5], cid[5]; float av[5], cv[5];
            for (int k = 0; k < 5; k++) { aid[k] = bid[k]; av[k] = bv[k]; cid[k] = WI[w][j][k]; cv[k] = WV[w][j][k]; }
            int ia = 0, ic = 0;
            for (int k = 0; k < 5; k++) {
                if (av[ia] > cv[ic] || (av[ia] == cv[ic] && aid[ia] < cid[ic])) { bid[k] = aid[ia]; bv[k] = av[ia]; ia++; }
                else { bid[k] = cid[ic]; bv[k] = cv[ic]; ic++; }
            }
        }
        const int off = (j * gridDim.x + blockIdx.x) * 5;
        for (int k = 0; k < 5; k++) { p5_id[off + k] = bid[k]; p5_v[off + k] = bv[k]; }
    }
}

// Merge NB block top-5s per row (grid = nv, block = 256)
__global__ __launch_bounds__(256) void k_top5_p2_nb(const int *__restrict__ p5_id, const float *__restrict__ p5_v, int nb,
                                                    int *__restrict__ out_id, float *__restrict__ out_v) {
    const int row = blockIdx.x, tid = threadIdx.x;
    int lid[5] = {-1, -1, -1, -1, -1};
    float lv[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    for (int i = tid; i < nb; i += 256) {
        const int base = (row * nb + i) * 5;
        int aid[5], bid[5]; float av[5], bv[5];
        for (int k = 0; k < 5; k++) { aid[k] = lid[k]; av[k] = lv[k]; bid[k] = p5_id[base + k]; bv[k] = p5_v[base + k]; }
        int ia = 0, ib = 0;
        for (int k = 0; k < 5; k++) {
            if (av[ia] > bv[ib] || (av[ia] == bv[ib] && aid[ia] < bid[ib])) { lid[k] = aid[ia]; lv[k] = av[ia]; ia++; }
            else { lid[k] = bid[ib]; lv[k] = bv[ib]; ib++; }
        }
    }
    __shared__ int SID[256][5];
    __shared__ float SV[256][5];
    for (int k = 0; k < 5; k++) { SID[tid][k] = lid[k]; SV[tid][k] = lv[k]; }
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            int aid[5], bid[5]; float av[5], bv[5];
            for (int k = 0; k < 5; k++) { aid[k] = SID[tid][k]; av[k] = SV[tid][k]; bid[k] = SID[tid + s][k]; bv[k] = SV[tid + s][k]; }
            int ia = 0, ib = 0;
            for (int k = 0; k < 5; k++) {
                if (av[ia] > bv[ib] || (av[ia] == bv[ib] && aid[ia] < bid[ib])) { SID[tid][k] = aid[ia]; SV[tid][k] = av[ia]; ia++; }
                else { SID[tid][k] = bid[ib]; SV[tid][k] = bv[ib]; ib++; }
            }
        }
        __syncthreads();
    }
    if (tid < 5) {
        out_id[row * 5 + tid] = SID[0][tid];
        out_v[row * 5 + tid] = SV[0][tid];
    }
}


static void head_sn_gpu(float *Rv, int nv) {
    hc_mix_b(Rv, nv, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", false, B_mixed1, nullptr);
    hipLaunchKernelGGL(k_q5k_quant8k, dim3(nv * 8), dim3(256), 0, 0, B_mixed1, Q5B_DK, Q5B_Q, Q5B_BS);
    DW &wo = getW("output.weight");
    // Session 178: Q6H_NB env toggle (default 180 = 60 CUs x 3 resident blocks/CU; 240 = baseline).
    // Clamped to 1..24832 (MTP_LOGITS3 holds nv*248320 floats; p5_id + p5_v need nv*NB*10) -> 0 B extra VRAM.
    static const int NB = []() { const char *e = getenv("Q6H_NB"); int v = e ? atoi(e) : 180; return v < 1 ? 1 : (v > 24832 ? 24832 : v); }();
    int *p5i = (int *)MTP_LOGITS3;
    float *p5v = MTP_LOGITS3 + (size_t)nv * NB * 5;
    // Session 180: Q6H_OVL env toggle (default 1 = prefetch Half 1 weight loads before Half 0 compute; 0 = non-overlapped, no YD).
    static const int OVL = []() { const char *e = getenv("Q6H_OVL"); return (e && atoi(e) == 0) ? 0 : 1; }();
    if (nv == 3) {
        if (OVL) hipLaunchKernelGGL((k_mv_q6kf_sn_top5<3, 1>), dim3(NB), dim3(256), 0, 0, wo.d, wo.rb, wo.N, Q5B_DK, Q5B_Q, Q5B_BS, p5i, p5v);
        else     hipLaunchKernelGGL((k_mv_q6kf_sn_top5<3, 0>), dim3(NB), dim3(256), 0, 0, wo.d, wo.rb, wo.N, Q5B_DK, Q5B_Q, Q5B_BS, p5i, p5v);
    } else {
        if (OVL) hipLaunchKernelGGL((k_mv_q6kf_sn_top5<4, 1>), dim3(NB), dim3(256), 0, 0, wo.d, wo.rb, wo.N, Q5B_DK, Q5B_Q, Q5B_BS, p5i, p5v);
        else     hipLaunchKernelGGL((k_mv_q6kf_sn_top5<4, 0>), dim3(NB), dim3(256), 0, 0, wo.d, wo.rb, wo.N, Q5B_DK, Q5B_Q, Q5B_BS, p5i, p5v);
    }
    hipLaunchKernelGGL(k_top5_p2_nb, dim3(nv), dim3(256), 0, 0, p5i, p5v, NB, MTP_TOP5_ID, MTP_TOP5_V);
}

static void head_sn(float *Rv, int nv, int out_id[4][5], float out_v[4][5]) {
    mtp_ensure_head_bufs();
    q5k_ensure(nv * 8);
    head_sn_gpu(Rv, nv);
    CK(hipMemcpy(&out_id[0][0], MTP_TOP5_ID, nv * 5 * sizeof(int), hipMemcpyDeviceToHost));
    CK(hipMemcpy(&out_v[0][0], MTP_TOP5_V, nv * 5 * sizeof(float), hipMemcpyDeviceToHost));
}

// Session 184: Persistent register-cached Q6_K n=NV verify LM head writing full logits to MTP_LOGITS3 (0 B extra VRAM).
// Used only for sampled MTP (temp > 0 / penalties) in --serve; greedy k_mv_q6kf_sn_top5 is 100% untouched.
template <int T, int OVL>
__global__ __launch_bounds__(256, 3) void k_mv_q6kf_sn_logits(
        const uint8_t *__restrict__ W, size_t rb, int N,
        const float *__restrict__ yd_all, const int8_t *__restrict__ yq_all, const int16_t *__restrict__ ybs_all,
        float *__restrict__ logits_out) {
    const int wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), lane = threadIdx.x & 63;
    const int wid = blockIdx.x * 4 + wv;
    const int nwaves = gridDim.x * 4;

    const int i0 = lane >> 4, sub0 = lane & 15, h0 = sub0 >> 3, l0 = 4 * (sub0 & 7);
    const int is = l0 >> 4, sh = is * 8;
    const int sc_sub_sh = (sub0 & 3) * 8;
    const int sc_sub_hi = (sub0 >> 2) & 1;

    int x0[T][4], x1[T][4];
    int bs0[T], bs1[T];
    #pragma unroll
    for (int j = 0; j < T; j++) {
        const int8_t *yq = yq_all + (size_t)j * 2048;
        const int16_t *ybs = ybs_all + (size_t)j * 128;
        const int base0 = i0 * 256 + h0 * 128 + l0;
        x0[j][0] = *(const int *)(yq + base0);
        x0[j][1] = *(const int *)(yq + base0 + 32);
        x0[j][2] = *(const int *)(yq + base0 + 64);
        x0[j][3] = *(const int *)(yq + base0 + 96);
        bs0[j]   = -32 * (int)ybs[i0 * 16 + sub0];

        const int base1 = (i0 + 4) * 256 + h0 * 128 + l0;
        x1[j][0] = *(const int *)(yq + base1);
        x1[j][1] = *(const int *)(yq + base1 + 32);
        x1[j][2] = *(const int *)(yq + base1 + 64);
        x1[j][3] = *(const int *)(yq + base1 + 96);
        bs1[j]   = -32 * (int)ybs[(i0 + 4) * 16 + sub0];
    }

    for (int n = wid; n < N; n += nwaves) {
        const uint8_t *row = W + (size_t)n * rb;
        float acc_row[T];

        uint32_t qa1 = 0, qb1 = 0, qh1 = 0, sc1a = 0, sc1b = 0;
        uint16_t d1 = 0;
        if constexpr (OVL) {
            const uint8_t *xb1 = row + (i0 + 4) * 210;
            const uint8_t *QL1 = xb1 + 64 * h0, *QH1 = xb1 + 128 + 32 * h0, *SC1 = xb1 + 192 + 8 * h0;
            qa1 = ld4a2(QL1 + l0); qb1 = ld4a2(QL1 + 32 + l0); qh1 = ld4a2(QH1 + l0);
            sc1a = ld4a2(SC1); sc1b = ld4a2(SC1 + 4);
            d1 = (sub0 == 0) ? rd16(xb1 + 208) : 0;
        }

        // Half 0 (superblocks 0..3)
        {
            const uint8_t *xb = row + i0 * 210;
            const uint8_t *QL = xb + 64 * h0, *QH = xb + 128 + 32 * h0, *SC = xb + 192 + 8 * h0;
            const uint32_t qa = ld4a2(QL + l0), qb = ld4a2(QL + 32 + l0), qh = ld4a2(QH + l0);
            const uint32_t sca = ld4a2(SC), scb = ld4a2(SC + 4);
            const uint16_t d = (sub0 == 0) ? rd16(xb + 208) : 0;

            const uint32_t q0 = (qa & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
            const uint32_t q1 = (qb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4);
            const uint32_t q2 = ((qa >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4);
            const uint32_t q3 = ((qb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);
            const int s0 = (int)(int8_t)(sca >> sh);
            const int s1 = (int)(int8_t)(sca >> (sh + 16));
            const int s2 = (int)(int8_t)(scb >> sh);
            const int s3 = (int)(int8_t)(scb >> (sh + 16));
            const int sc_sub = (int)(int8_t)((sc_sub_hi ? scb : sca) >> sc_sub_sh);

            const int hd0 = __shfl((int)d, 0), hd1 = __shfl((int)d, 16), hd2 = __shfl((int)d, 32), hd3 = __shfl((int)d, 48);

            #pragma unroll
            for (int j = 0; j < T; j++) {
                int v = sc_sub * bs0[j];
                v += s0 * __builtin_amdgcn_sdot4((int)q0, x0[j][0], 0, false);
                v += s1 * __builtin_amdgcn_sdot4((int)q1, x0[j][1], 0, false);
                v += s2 * __builtin_amdgcn_sdot4((int)q2, x0[j][2], 0, false);
                v += s3 * __builtin_amdgcn_sdot4((int)q3, x0[j][3], 0, false);
                #pragma unroll
                for (int m = 1; m < 16; m <<= 1) v += __shfl_xor(v, m);
                const int is0 = __shfl(v, 0), is1 = __shfl(v, 16), is2 = __shfl(v, 32), is3 = __shfl(v, 48);
                const float *yd = yd_all + (size_t)j * 8;
                if (lane == 0) {
                    float a = 0.0f;
                    a = fmaf(yd[0] * h2f((uint16_t)hd0), (float)is0, a);
                    a = fmaf(yd[1] * h2f((uint16_t)hd1), (float)is1, a);
                    a = fmaf(yd[2] * h2f((uint16_t)hd2), (float)is2, a);
                    a = fmaf(yd[3] * h2f((uint16_t)hd3), (float)is3, a);
                    acc_row[j] = a;
                }
            }
        }

        // Half 1 (superblocks 4..7)
        {
            uint32_t qa, qb, qh, sca, scb; uint16_t d;
            if constexpr (OVL) {
                qa = qa1; qb = qb1; qh = qh1; sca = sc1a; scb = sc1b; d = d1;
            } else {
                const uint8_t *xb = row + (i0 + 4) * 210;
                const uint8_t *QL = xb + 64 * h0, *QH = xb + 128 + 32 * h0, *SC = xb + 192 + 8 * h0;
                qa = ld4a2(QL + l0); qb = ld4a2(QL + 32 + l0); qh = ld4a2(QH + l0);
                sca = ld4a2(SC); scb = ld4a2(SC + 4);
                d = (sub0 == 0) ? rd16(xb + 208) : 0;
            }

            const uint32_t q0 = (qa & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
            const uint32_t q1 = (qb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4);
            const uint32_t q2 = ((qa >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4);
            const uint32_t q3 = ((qb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);
            const int s0 = (int)(int8_t)(sca >> sh);
            const int s1 = (int)(int8_t)(sca >> (sh + 16));
            const int s2 = (int)(int8_t)(scb >> sh);
            const int s3 = (int)(int8_t)(scb >> (sh + 16));
            const int sc_sub = (int)(int8_t)((sc_sub_hi ? scb : sca) >> sc_sub_sh);

            const int hd4 = __shfl((int)d, 0), hd5 = __shfl((int)d, 16), hd6 = __shfl((int)d, 32), hd7 = __shfl((int)d, 48);

            #pragma unroll
            for (int j = 0; j < T; j++) {
                int v = sc_sub * bs1[j];
                v += s0 * __builtin_amdgcn_sdot4((int)q0, x1[j][0], 0, false);
                v += s1 * __builtin_amdgcn_sdot4((int)q1, x1[j][1], 0, false);
                v += s2 * __builtin_amdgcn_sdot4((int)q2, x1[j][2], 0, false);
                v += s3 * __builtin_amdgcn_sdot4((int)q3, x1[j][3], 0, false);
                #pragma unroll
                for (int m = 1; m < 16; m <<= 1) v += __shfl_xor(v, m);
                const int is4 = __shfl(v, 0), is5 = __shfl(v, 16), is6 = __shfl(v, 32), is7 = __shfl(v, 48);
                const float *yd = yd_all + (size_t)j * 8;
                if (lane == 0) {
                    float a = acc_row[j];
                    a = fmaf(yd[4] * h2f((uint16_t)hd4), (float)is4, a);
                    a = fmaf(yd[5] * h2f((uint16_t)hd5), (float)is5, a);
                    a = fmaf(yd[6] * h2f((uint16_t)hd6), (float)is6, a);
                    a = fmaf(yd[7] * h2f((uint16_t)hd7), (float)is7, a);
                    logits_out[(size_t)j * N + n] = a;
                }
            }
        }
    }
}

static void head_sn_logits_gpu(float *Rv, int nv) {
    hc_mix_b(Rv, nv, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", false, B_mixed1, nullptr);
    hipLaunchKernelGGL(k_q5k_quant8k, dim3(nv * 8), dim3(256), 0, 0, B_mixed1, Q5B_DK, Q5B_Q, Q5B_BS);
    DW &wo = getW("output.weight");
    static const int NB = []() { const char *e = getenv("Q6H_NB"); int v = e ? atoi(e) : 180; return v < 1 ? 1 : (v > 24832 ? 24832 : v); }();
    static const int OVL = []() { const char *e = getenv("Q6H_OVL"); return (e && atoi(e) == 0) ? 0 : 1; }();
    if (nv == 3) {
        if (OVL) hipLaunchKernelGGL((k_mv_q6kf_sn_logits<3, 1>), dim3(NB), dim3(256), 0, 0, wo.d, wo.rb, wo.N, Q5B_DK, Q5B_Q, Q5B_BS, MTP_LOGITS3);
        else     hipLaunchKernelGGL((k_mv_q6kf_sn_logits<3, 0>), dim3(NB), dim3(256), 0, 0, wo.d, wo.rb, wo.N, Q5B_DK, Q5B_Q, Q5B_BS, MTP_LOGITS3);
    } else {
        if (OVL) hipLaunchKernelGGL((k_mv_q6kf_sn_logits<4, 1>), dim3(NB), dim3(256), 0, 0, wo.d, wo.rb, wo.N, Q5B_DK, Q5B_Q, Q5B_BS, MTP_LOGITS3);
        else     hipLaunchKernelGGL((k_mv_q6kf_sn_logits<4, 0>), dim3(NB), dim3(256), 0, 0, wo.d, wo.rb, wo.N, Q5B_DK, Q5B_Q, Q5B_BS, MTP_LOGITS3);
    }
}

static void head_sn_logits(float *Rv, int nv, float *h_out) {
    mtp_ensure_head_bufs();
    q5k_ensure(nv * 8);
    head_sn_logits_gpu(Rv, nv);
    CK(hipMemcpy(h_out, MTP_LOGITS3, (size_t)nv * 248320 * sizeof(float), hipMemcpyDeviceToHost));
}

// Session 158 + 159: Startup HIP graph capture for n=NV trunk verify + head_sn + 2x_draft + b40_sync
static constexpr int MTP_N_GSEG = 12;
static hipStream_t MTP_GSTR = nullptr;
static hipEvent_t MTP_GEV0 = nullptr, MTP_GEV1 = nullptr;
static hipGraphExec_t MTP_GEXEC[MTP_N_GSEG] = {};
static hipGraphExec_t MTP_GEXEC_11_LOGITS = nullptr;
static hipGraphExec_t MTP_G_HEAD = nullptr;
static hipGraphExec_t MTP_G_D_PRE[3] = {}, MTP_G_D_POST[2] = {}, MTP_G_D_HEAD[2] = {};
static hipGraphExec_t MTP_G_SYNC_PRE[3] = {}, MTP_G_SYNC_POST[3] = {};
static int MTP_G_NV = 0;
static float *MTP_G_R = nullptr;
static bool MTP_G_READY = false, MTP_G_EXT = false, MTP_G_FUSE_HEAD = false;
static double MTP_G_CAP_MS = 0.0;
static int MTP_G_SEGS = 0, MTP_G_NODES = 0;

static bool mtp_graph_on(int nv) {
    static int env_g = -1;
    if (env_g < 0) env_g = getenv("MTP_GRAPH") ? atoi(getenv("MTP_GRAPH")) : 1;
    return env_g != 0 && G_MTP != 0 && G_PROF == 0 && RESIDENT && BATCH > 1 && G_PLEB && G_APREPB && G_ATTB && G_GDNB && (nv == 3 || nv == 4);
}

static void mtp_destroy_exec(hipGraphExec_t &e) {
    if (e) { CK(hipGraphExecDestroy(e)); e = nullptr; }
}

template <typename F>
static void mtp_capture_exec(hipGraphExec_t &dst, F &&fn) {
    hipGraph_t g = nullptr;
    CK(hipStreamBeginCapture(MTP_GSTR, hipStreamCaptureModeThreadLocal));
    fn();
    CK(hipStreamEndCapture(MTP_GSTR, &g));
    size_t nn = 0;
    CK(hipGraphGetNodes(g, nullptr, &nn));
    MTP_G_NODES += (int)nn;
    MTP_G_SEGS++;
    CK(hipGraphInstantiate(&dst, g, nullptr, nullptr, 0));
    CK(hipGraphDestroy(g));
    CK(hipGraphUpload(dst, MTP_GSTR));
}

static void mtp_te_h2d_one(int tok, hipStream_t st) {
    mtp_ensure_te_pin();
    uint8_t *hslot = MTP_TE_PIN + (size_t)(MTP_TE_RING & 3) * TE_RB;
    MTP_TE_RING++;
    const GFile &gf = MD.f[TE_T->shard - 1];
    if (pread(gf.fd, hslot, TE_RB, TE_T->abs_off + (size_t)tok * TE_RB) != (ssize_t)TE_RB) {
        perror("pread token_embd"); exit(5);
    }
    CK(hipMemcpyAsync(MTP_TE_B, hslot, TE_RB, hipMemcpyHostToDevice, st));
}

static void mtp_te_h2d_batch(const int *toks_ptr, int m, hipStream_t st) {
    mtp_ensure_te_pin();
    uint8_t *bslot = MTP_TE_PIN + (size_t)4 * TE_RB;
    const GFile &gf = MD.f[TE_T->shard - 1];
    for (int t = 0; t < m; t++) {
        if (pread(gf.fd, bslot + (size_t)t * TE_RB, TE_RB, TE_T->abs_off + (size_t)toks_ptr[t] * TE_RB) != (ssize_t)TE_RB) {
            perror("pread token_embd batch"); exit(5);
        }
    }
    CK(hipMemcpyAsync(MTP_TE_B, bslot, (size_t)m * TE_RB, hipMemcpyHostToDevice, st));
}

// One-time startup graph capture + upload (executes ZERO GPU kernels, mutates ZERO state)
static void mtp_graph_prepare(int nv, float *R, bool fuse_head = true) {
    if (!mtp_graph_on(nv)) return;
    if (MTP_G_READY && MTP_G_NV == nv && MTP_G_R == R && MTP_G_FUSE_HEAD == fuse_head) return;
    if (!MTP_GSTR) {
        CK(hipStreamCreateWithFlags(&MTP_GSTR, hipStreamNonBlocking));
        CK(hipEventCreateWithFlags(&MTP_GEV0, hipEventDisableTiming));
        CK(hipEventCreateWithFlags(&MTP_GEV1, hipEventDisableTiming));
    }
    for (int i = 0; i < MTP_N_GSEG; i++) mtp_destroy_exec(MTP_GEXEC[i]);
    mtp_destroy_exec(MTP_GEXEC_11_LOGITS);
    mtp_destroy_exec(MTP_G_HEAD);
    for (int i = 0; i < 3; i++) { mtp_destroy_exec(MTP_G_D_PRE[i]); mtp_destroy_exec(MTP_G_SYNC_PRE[i]); mtp_destroy_exec(MTP_G_SYNC_POST[i]); }
    for (int i = 0; i < 2; i++) { mtp_destroy_exec(MTP_G_D_POST[i]); mtp_destroy_exec(MTP_G_D_HEAD[i]); }
    MTP_G_SEGS = 0;
    MTP_G_NODES = 0;
    sn3_alloc_moe();
    if (!RFUSE_CNT) RFUSE_CNT = dal<int>(1);
    if (q5kf_on()) q5k_ensure(16384);
    mtp_ensure_head_bufs();
    mtp_ensure_te_pin();
    if (!PB_hpin) CK(hipHostMalloc(&PB_hpin, 4 * 16 * 72));
    DW &wo = getW("output.weight");
    const bool ext_ok = q5kf_on() && sn3_on(nv) && wo.t->type == 14 && wo.K == 2048;
    double tc0 = now_s();
    const int saved_vsnap = G_MTP_VSNAP;
    G_MTP_VSNAP = 1;
    G_STR = MTP_GSTR;

    mtp_capture_exec(MTP_GEXEC[0], [&]() { layer_span(0, R, 0, nv, nullptr, true); });
    mtp_capture_exec(MTP_GEXEC[1], [&]() {
        ple_batched_gpu(R, nv);
        layer_span(1, R, 0, nv, nullptr, true);
        layer_span(2, R, 0, nv, nullptr, true);
        layer_span_attn_pre(3, R, nv);
    });
    for (int a = 0; a < 9; a++) {
        const int il_a = 4 * a + 3;
        mtp_capture_exec(MTP_GEXEC[a + 2], [&]() {
            layer_span_attn_post(il_a, R, nv);
            layer_span(il_a + 1, R, 0, nv, nullptr, true);
            layer_span(il_a + 2, R, 0, nv, nullptr, true);
            layer_span(il_a + 3, R, 0, nv, nullptr, true);
            layer_span_attn_pre(il_a + 4, R, nv);
        });
    }
    mtp_capture_exec(MTP_GEXEC[11], [&]() {
        layer_span_attn_post(39, R, nv);
        if (ext_ok && fuse_head) head_sn_gpu(R, nv);
    });
    if (ext_ok && fuse_head) {
        mtp_capture_exec(MTP_GEXEC_11_LOGITS, [&]() {
            layer_span_attn_post(39, R, nv);
            head_sn_logits_gpu(R, nv);
        });
    }

    G_MTP_VSNAP = 0;
    if (ext_ok) {
        if (!fuse_head) {
            mtp_capture_exec(MTP_G_HEAD, [&]() { head_sn_gpu(R, nv); });
        }
        const int nd = nv - 1;
        const float *h_ins[3] = { MTP_H_PEND, MTP_H1, MTP_H2 };
        for (int k = 0; k < nd; k++) {
            const float *hin = h_ins[k];
            mtp_capture_exec(MTP_G_D_PRE[k], [&]() {
                hipLaunchKernelGGL(k_mtp_eh_prep_b, dim3(1), dim3(256), 0, 0, MTP_TE_B, TE_RB, hin, 0,
                                   FW("blk.40.nextn.enorm.weight"), FW("blk.40.nextn.hnorm.weight"), MTP_EH_IN);
                glin_b("blk.40.nextn.eh_proj.weight", MTP_EH_IN, MTP_RES, 4);
                layer_span_attn_pre(40, MTP_RES, 1);
            });
        }
        float *h_outs[2] = { MTP_H1, MTP_H2 };
        for (int j = 0; j < 2; j++) {
            float *hout = h_outs[j];
            mtp_capture_exec(MTP_G_D_POST[j], [&]() {
                layer_span_attn_post(40, MTP_RES, 1);
                CK(hipMemcpyAsync(hout, MTP_RES, 8192 * sizeof(float), hipMemcpyDeviceToDevice, G_STR));
                if (fuse_head) mtp_draft_head_gpu(hout);
            });
            if (!fuse_head) {
                mtp_capture_exec(MTP_G_D_HEAD[j], [&]() { mtp_draft_head_gpu(hout); });
            }
        }
        mtp_capture_exec(MTP_G_SYNC_PRE[0], [&]() {
            hipLaunchKernelGGL(k_mtp_eh_prep_b, dim3(1), dim3(256), 0, 0, MTP_TE_B, TE_RB, R, 0,
                               FW("blk.40.nextn.enorm.weight"), FW("blk.40.nextn.hnorm.weight"), MTP_EH_IN);
            glin_b("blk.40.nextn.eh_proj.weight", MTP_EH_IN, MTP_RES, 4);
            if (!b40skv_on()) layer_span_attn_pre(40, MTP_RES, 1);   // session 170: KV-only sync does hc mix + k/v in layer_span_kv_only
        });
        mtp_capture_exec(MTP_G_SYNC_POST[0], [&]() { layer_span_attn_post(40, MTP_RES, 1); });
        for (int m = 2; m <= nd; m++) {
            mtp_capture_exec(MTP_G_SYNC_PRE[m - 1], [&]() {
                hipLaunchKernelGGL(k_mtp_eh_prep_b, dim3(m), dim3(256), 0, 0, MTP_TE_B, TE_RB, R, 0,
                                   FW("blk.40.nextn.enorm.weight"), FW("blk.40.nextn.hnorm.weight"), MTP_EH_CHUNK);
                glin_b("blk.40.nextn.eh_proj.weight", MTP_EH_CHUNK, MTP_CHUNK_R, m * 4);
                if (!b40skv_on()) layer_span_attn_pre(40, MTP_CHUNK_R, m);   // session 170
            });
            mtp_capture_exec(MTP_G_SYNC_POST[m - 1], [&]() { layer_span_attn_post(40, MTP_CHUNK_R, m); });
        }
    }

    CK(hipStreamSynchronize(MTP_GSTR));
    G_STR = 0;
    G_MTP_VSNAP = saved_vsnap;
    MTP_G_CAP_MS = 1e3 * (now_s() - tc0);
    MTP_G_NV = nv;
    MTP_G_R = R;
    MTP_G_EXT = ext_ok;
    MTP_G_FUSE_HEAD = fuse_head;
    MTP_G_READY = true;
}

static void mtp_verify_run_gstr(const std::vector<int> &toks, int p0, int nv, float *R) {
    for (int t = 0; t < nv; t++) embed(toks[p0 + t], R + (size_t)t * 8192);
    CK(hipEventRecord(MTP_GEV0, 0));
    CK(hipStreamWaitEvent(MTP_GSTR, MTP_GEV0, 0));
    G_STR = MTP_GSTR;

    CK(hipGraphLaunch(MTP_GEXEC[0], MTP_GSTR));
    ple_batched_host(p0, nv, toks.data());
    CK(hipGraphLaunch(MTP_GEXEC[1], MTP_GSTR));
    for (int a = 0; a < 9; a++) {
        const int il_a = 4 * a + 3;
        layer_span_attn_mid(il_a, p0, nv);
        CK(hipGraphLaunch(MTP_GEXEC[a + 2], MTP_GSTR));
    }
    layer_span_attn_mid(39, p0, nv);
    CK(hipGraphLaunch(MTP_GEXEC[11], MTP_GSTR));
    G_STR = 0;
}

static void mtp_verify_run_gstr_sampled(const std::vector<int> &toks, int p0, int nv, float *R) {
    for (int t = 0; t < nv; t++) embed(toks[p0 + t], R + (size_t)t * 8192);
    CK(hipEventRecord(MTP_GEV0, 0));
    CK(hipStreamWaitEvent(MTP_GSTR, MTP_GEV0, 0));
    G_STR = MTP_GSTR;

    CK(hipGraphLaunch(MTP_GEXEC[0], MTP_GSTR));
    ple_batched_host(p0, nv, toks.data());
    CK(hipGraphLaunch(MTP_GEXEC[1], MTP_GSTR));
    for (int a = 0; a < 9; a++) {
        const int il_a = 4 * a + 3;
        layer_span_attn_mid(il_a, p0, nv);
        CK(hipGraphLaunch(MTP_GEXEC[a + 2], MTP_GSTR));
    }
    layer_span_attn_mid(39, p0, nv);
    CK(hipGraphLaunch(MTP_GEXEC_11_LOGITS, MTP_GSTR));
    G_STR = 0;
}

static void mtp_verify_run(const std::vector<int> &toks, int p0, int nv, float *R) {
    if (!mtp_graph_on(nv)) {
        run_span(toks, p0, p0 + nv, R);
        return;
    }
    if (!MTP_G_READY || MTP_G_NV != nv || MTP_G_R != R) mtp_graph_prepare(nv, R, false);
    mtp_verify_run_gstr(toks, p0, nv, R);
    CK(hipEventRecord(MTP_GEV1, MTP_GSTR));
    CK(hipStreamWaitEvent(0, MTP_GEV1, 0));
}

// Phase 2C: End-to-end MTP=1 (n_draft=2) greedy speculative decode loop
static int mode_mtp_gen(std::vector<int> &toks, int NG, const std::vector<int> &ref, float *R) {
    const int P = (int)toks.size();
    const bool sync_t = getenv("MTP_TIMING") && atoi(getenv("MTP_TIMING")) != 0;
    std::vector<float> lg(248320);

    // 0. Pre-capture + upload static verify + head_sn + blk.40 graph segments once at startup (executes zero kernels)
    mtp_graph_prepare(mtp_ndraft() + 1, MTP_R_VER, !sync_t);

    // 1. Trunk prompt prefill
    double t0 = now_s();
    run_span(toks, 0, P, R);
    CK(hipDeviceSynchronize());
    double t_trunk_pf = now_s() - t0;

    // 2. Batched blk.40 prompt catch-up (0..P-1)
    double tc0 = now_s();
    mtp_catchup_batched(toks, R, P);
    CK(hipDeviceSynchronize());
    double t_b40_pf = now_s() - tc0;
    double tp = t_trunk_pf + t_b40_pf;

    // Step 0: first generated token from trunk R[P-1]
    head(R + (size_t)(P - 1) * 8192, O_logits);
    CK(hipMemcpy(lg.data(), O_logits, lg.size() * 4, hipMemcpyDeviceToHost));
    int id0[5]; float v0[5]; mtp_top5(lg.data(), 248320, id0, v0);
    int cur_tok = id0[0];
    CK(hipMemcpyAsync(MTP_H_PEND, R + (size_t)(P - 1) * 8192, 8192 * 4, hipMemcpyDeviceToDevice));

    int same = 0, first_diff = -1;
    auto report_step = [&](int step, int tok, const int top_id[5], const float top_v[5], double tstep) {
        int rt = step < (int)ref.size() ? ref[step] : -1;
        if (rt >= 0) { if (rt == tok) same++; else if (first_diff < 0) first_diff = step; }
        printf("step %d token %d ref %d %s top5 %d:%.4f %d:%.4f %d:%.4f %d:%.4f %d:%.4f (%.4f s%s)\n",
               step, tok, rt, rt < 0 ? "-" : (rt == tok ? "same" : "DIFF"),
               top_id[0], top_v[0], top_id[1], top_v[1], top_id[2], top_v[2], top_id[3], top_v[3], top_id[4], top_v[4],
               tstep, step ? "" : " prompt");
    };
    report_step(0, cur_tok, id0, v0, tp);

    // 3. Speculative decode loop (n_draft = MTP_NDRAFT, default 2, supports 2 or 3)
    const int ND = mtp_ndraft();
    const int NV = ND + 1;
    const bool use_gext = mtp_graph_on(NV) && MTP_G_READY && MTP_G_EXT;
    if (use_gext) {
        CK(hipEventRecord(MTP_GEV0, 0));
        CK(hipStreamWaitEvent(MTP_GSTR, MTP_GEV0, 0));
    }
    int cur_pos = P;
    int emitted = 0;
    int n_rounds = 0, c_acc[4] = {0, 0, 0, 0}, n_draft_tot = 0, n_draft_acc = 0, n_n1_tail = 0;
    double t_draft = 0.0, t_verify = 0.0, t_verify_r0 = 0.0, t_verify_ss = 0.0, t_head = 0.0, t_restore = 0.0, t_b40_sync = 0.0, t_n1 = 0.0;
    double t_draft_l40 = 0, t_draft_hd = 0;
    G_MTP_T_EHPREP = 0.0; G_MTP_T_EHPROJ = 0.0; G_MTP_T_L40 = 0.0;
    double t_dec_start = now_s();

    while (emitted < NG) {
        const int rem = NG - emitted;
        if (rem == 1) {
            if (use_gext) CK(hipStreamSynchronize(MTP_GSTR));
            double ta = now_s();
            toks.push_back(cur_tok);
            run_span(toks, cur_pos, cur_pos + 1, MTP_R_VER);
            head(MTP_R_VER, O_logits);
            CK(hipMemcpy(lg.data(), O_logits, lg.size() * 4, hipMemcpyDeviceToHost));
            int id[5]; float v[5]; mtp_top5(lg.data(), 248320, id, v);
            double dt = now_s() - ta;
            t_n1 += dt; n_n1_tail++;
            emitted++;
            report_step(emitted, id[0], id, v, dt);
            cur_pos++;
            cur_tok = id[0];
            break;
        }

        double tr0 = now_s();
        // 3a. Draft ND tokens (d[0..ND-1]) via blk.40
        double td0 = now_s();
        int d[3] = {0, 0, 0};
        if (use_gext) {
            int tok_in = cur_tok;
            G_STR = MTP_GSTR;
            for (int k = 0; k < ND; k++) {
                double ts_b40 = sync_t ? now_s() : 0.0;
                mtp_te_h2d_one(tok_in, MTP_GSTR);
                CK(hipGraphLaunch(MTP_G_D_PRE[k], MTP_GSTR));
                layer_span_attn_mid(40, cur_pos + k, 1);
                CK(hipGraphLaunch(MTP_G_D_POST[k & 1], MTP_GSTR));
                if (sync_t) {
                    CK(hipStreamSynchronize(MTP_GSTR));
                    t_draft_l40 += now_s() - ts_b40;
                    double ts_hd = now_s();
                    CK(hipGraphLaunch(MTP_G_D_HEAD[k & 1], MTP_GSTR));
                    CK(hipMemcpyAsync(&d[k], MTP_TOP5_ID, sizeof(int), hipMemcpyDeviceToHost, MTP_GSTR));
                    CK(hipStreamSynchronize(MTP_GSTR));
                    t_draft_hd += now_s() - ts_hd;
                } else {
                    CK(hipMemcpyAsync(&d[k], MTP_TOP5_ID, sizeof(int), hipMemcpyDeviceToHost, MTP_GSTR));
                    CK(hipStreamSynchronize(MTP_GSTR));
                }
                tok_in = d[k];
            }
            G_STR = 0;
        } else {
            const float *h_in = MTP_H_PEND;
            int tok_in = cur_tok;
            for (int k = 0; k < ND; k++) {
                float *h_out = (k & 1) ? MTP_H2 : MTP_H1;
                double ts_b40 = sync_t ? now_s() : 0.0;
                G_MTP_SUBT = sync_t;
                mtp_step(tok_in, h_in, cur_pos + k, h_out, nullptr);
                G_MTP_SUBT = false;
                if (sync_t) { CK(hipDeviceSynchronize()); t_draft_l40 += now_s() - ts_b40; }
                double ts_hd = sync_t ? now_s() : 0.0;
                d[k] = mtp_draft_head_argmax(h_out);
                if (sync_t) { CK(hipDeviceSynchronize()); t_draft_hd += now_s() - ts_hd; }
                tok_in = d[k];
                h_in = h_out;
            }
            if (sync_t) CK(hipDeviceSynchronize());
        }
        t_draft += now_s() - td0;

        // 3b + 3c. Batched n=NV trunk verify [cur_tok, d[0..ND-1]] + shared-weight n=NV batched head
        int vtok[4] = { cur_tok, d[0], d[1], d[2] };
        for (int k = 0; k < NV; k++) toks.push_back(vtok[k]);
        int n_acc = 0;
        int out_tok[4] = {0, 0, 0, 0};
        int out_id[4][5]; float out_v[4][5];

        if (use_gext) {
            double tv0 = now_s();
            G_MTP_VSNAP = 1;
            mtp_verify_run_gstr(toks, cur_pos, NV, MTP_R_VER);
            G_MTP_VSNAP = 0;
            if (sync_t) {
                CK(hipStreamSynchronize(MTP_GSTR));
                double dt_v = now_s() - tv0;
                t_verify += dt_v;
                if (n_rounds == 0) t_verify_r0 = dt_v; else t_verify_ss += dt_v;
                double th0 = now_s();
                CK(hipGraphLaunch(MTP_G_HEAD, MTP_GSTR));
                CK(hipMemcpyAsync(&out_id[0][0], MTP_TOP5_ID, NV * 5 * sizeof(int), hipMemcpyDeviceToHost, MTP_GSTR));
                CK(hipMemcpyAsync(&out_v[0][0], MTP_TOP5_V, NV * 5 * sizeof(float), hipMemcpyDeviceToHost, MTP_GSTR));
                CK(hipStreamSynchronize(MTP_GSTR));
                t_head += now_s() - th0;
            } else {
                // head_sn_gpu is already fused into MTP_GEXEC[11] on MTP_GSTR
                CK(hipMemcpyAsync(&out_id[0][0], MTP_TOP5_ID, NV * 5 * sizeof(int), hipMemcpyDeviceToHost, MTP_GSTR));
                CK(hipMemcpyAsync(&out_v[0][0], MTP_TOP5_V, NV * 5 * sizeof(float), hipMemcpyDeviceToHost, MTP_GSTR));
                CK(hipStreamSynchronize(MTP_GSTR));
                double dt_v = now_s() - tv0;
                t_verify += dt_v;
                if (n_rounds == 0) t_verify_r0 = dt_v; else t_verify_ss += dt_v;
            }
            out_tok[0] = out_id[0][0];
            for (int k = 0; k < ND; k++) {
                if (out_tok[k] == d[k]) {
                    n_acc = k + 1;
                    out_tok[k + 1] = out_id[k + 1][0];
                } else break;
            }
        } else {
            double tv0 = now_s();
            G_MTP_VSNAP = 1;
            mtp_verify_run(toks, cur_pos, NV, MTP_R_VER);
            G_MTP_VSNAP = 0;
            if (sync_t) CK(hipDeviceSynchronize());
            double dt_v = now_s() - tv0;
            t_verify += dt_v;
            if (n_rounds == 0) t_verify_r0 = dt_v; else t_verify_ss += dt_v;

            double th0 = now_s();
            if (sn3_on(NV) && getW("output.weight").t->type == 14) {
                head_sn(MTP_R_VER, NV, out_id, out_v);
                out_tok[0] = out_id[0][0];
                for (int k = 0; k < ND; k++) {
                    if (out_tok[k] == d[k]) {
                        n_acc = k + 1;
                        out_tok[k + 1] = out_id[k + 1][0];
                    } else break;
                }
            } else {
                for (int k = 0; k <= ND; k++) {
                    head(MTP_R_VER + (size_t)k * 8192, O_logits);
                    CK(hipMemcpy(lg.data(), O_logits, lg.size() * 4, hipMemcpyDeviceToHost));
                    mtp_top5(lg.data(), 248320, out_id[k], out_v[k]);
                    out_tok[k] = out_id[k][0];
                    if (k < ND && out_tok[k] == d[k]) n_acc = k + 1;
                    else break;
                }
            }
            if (sync_t) CK(hipDeviceSynchronize());
            t_head += now_s() - th0;
        }

        // 3d. Snapshot rollback (zero GDN replay) + update MTP_H_PEND
        if (use_gext) {
            G_STR = MTP_GSTR;
            double tre0 = now_s();
            if (n_acc < ND) mtp_snap_restore(n_acc);
            if (sync_t) CK(hipStreamSynchronize(MTP_GSTR));
            t_restore += now_s() - tre0;

            toks.resize((size_t)(cur_pos + n_acc + 1));
            CK(hipMemcpyAsync(MTP_H_PEND, MTP_R_VER + (size_t)n_acc * 8192, 8192 * 4, hipMemcpyDeviceToDevice, MTP_GSTR));

            // 3e. Sync blk.40 KV+indexer for accepted draft positions (cur_pos+1 .. cur_pos+n_acc) using true target h
            double ts0 = now_s();
            if (n_acc >= 1) {
                if (n_acc == 1) mtp_te_h2d_one(vtok[1], MTP_GSTR);
                else mtp_te_h2d_batch(vtok + 1, n_acc, MTP_GSTR);
                CK(hipGraphLaunch(MTP_G_SYNC_PRE[n_acc - 1], MTP_GSTR));
                if (b40skv_on()) layer_span_kv_only(40, n_acc == 1 ? MTP_RES : MTP_CHUNK_R, cur_pos + 1, n_acc);   // session 170: KV-only, no attn_post
                else {
                layer_span_attn_mid(40, cur_pos + 1, n_acc);
                CK(hipGraphLaunch(MTP_G_SYNC_POST[n_acc - 1], MTP_GSTR));
                }
            }
            if (sync_t) CK(hipStreamSynchronize(MTP_GSTR));
            t_b40_sync += now_s() - ts0;
            G_STR = 0;
        } else {
            double tre0 = now_s();
            if (n_acc < ND) mtp_snap_restore(n_acc);
            if (sync_t) CK(hipDeviceSynchronize());
            t_restore += now_s() - tre0;

            toks.resize((size_t)(cur_pos + n_acc + 1));
            CK(hipMemcpyAsync(MTP_H_PEND, MTP_R_VER + (size_t)n_acc * 8192, 8192 * 4, hipMemcpyDeviceToDevice));

            // 3e. Sync blk.40 KV+indexer for accepted draft positions (cur_pos+1 .. cur_pos+n_acc) using true target h
            double ts0 = now_s();
            if (n_acc >= 2 && q5kf_on() && BATCH > 1) {
                mtp_eh_batch(vtok + 1, MTP_R_VER, 0, n_acc, MTP_CHUNK_R);
                if (b40skv_on()) layer_span_kv_only(40, MTP_CHUNK_R, cur_pos + 1, n_acc); else   // session 170
                layer_span(40, MTP_CHUNK_R, cur_pos + 1, n_acc, nullptr);
            } else if (n_acc == 1) {
                if (b40skv_on()) { mtp_eh_one(vtok[1], MTP_R_VER, MTP_RES); layer_span_kv_only(40, MTP_RES, cur_pos + 1, 1); } else   // session 170 (= mtp_step without output copies, both nullptr)
                mtp_step(vtok[1], MTP_R_VER, cur_pos + 1, nullptr, nullptr);
            }
            if (sync_t) CK(hipDeviceSynchronize());
            t_b40_sync += now_s() - ts0;
        }

        n_rounds++;
        c_acc[n_acc]++;
        n_draft_tot += ND;
        n_draft_acc += n_acc;

        const double dt_round = now_s() - tr0;
        const int n_emit = std::min(n_acc + 1, NG - emitted);
        for (int k = 0; k < n_emit; k++) {
            emitted++;
            report_step(emitted, out_tok[k], out_id[k], out_v[k], k == 0 ? dt_round : 0.0);
        }
        cur_pos += n_acc + 1;
        cur_tok = out_tok[n_acc];
    }

    double t_dec = now_s() - t_dec_start;
    printf("gen: prompt %.4f s (%.2f tok/s; trunk %.4f s %.2f tok/s + blk40_catchup %.4f s %.2f ms), same as reference %d of %zu (first difference at step %d; informational)\n",
           tp, P / tp, t_trunk_pf, P / t_trunk_pf, t_b40_pf, t_b40_pf * 1e3, same, ref.size(), first_diff);
    printf("gen: decode %d steps %.4f s total (%.3f tok/s, %.3f ms/step; MTP n_draft=%d)\n",
           NG, t_dec, NG / t_dec, 1e3 * t_dec / NG, ND);
    if (ND == 2) {
        printf("mtp1: rounds=%d n1_tail=%d | accept-0=%d accept-1=%d accept-2=%d | draft_acc=%d/%d (%.1f%%) mean_tok/round=%.3f\n",
               n_rounds, n_n1_tail, c_acc[0], c_acc[1], c_acc[2], n_draft_acc, n_draft_tot,
               n_draft_tot ? 100.0 * n_draft_acc / n_draft_tot : 0.0,
               n_rounds ? (double)(NG - n_n1_tail) / n_rounds : 0.0);
    } else {
        printf("mtp1: rounds=%d n1_tail=%d | accept-0=%d accept-1=%d accept-2=%d accept-3=%d | draft_acc=%d/%d (%.1f%%) mean_tok/round=%.3f\n",
               n_rounds, n_n1_tail, c_acc[0], c_acc[1], c_acc[2], c_acc[3], n_draft_acc, n_draft_tot,
               n_draft_tot ? 100.0 * n_draft_acc / n_draft_tot : 0.0,
               n_rounds ? (double)(NG - n_n1_tail) / n_rounds : 0.0);
    }
    if (n_rounds > 0) {
        printf("mtp1: timing/round (%s): %dx_draft=%.3f ms, n%d_verify=%.3f ms, head=%.3f ms, snap_restore=%.3f ms, b40_sync=%.3f ms, total=%.3f ms\n",
               sync_t ? "GPU-synced" : "wall-async",
               ND, 1e3 * t_draft / n_rounds, NV, 1e3 * t_verify / n_rounds, 1e3 * t_head / n_rounds,
               1e3 * t_restore / n_rounds, 1e3 * t_b40_sync / n_rounds,
               1e3 * (t_draft + t_verify + t_head + t_restore + t_b40_sync) / n_rounds);
        if (sync_t) printf("mtp1: draft_sub/round: %dx_eh_l40=%.3f ms (eh_prep=%.3f, eh_proj=%.3f, l40=%.3f), %dx_head_argmax=%.3f ms\n",
                           ND, 1e3 * t_draft_l40 / n_rounds, 1e3 * G_MTP_T_EHPREP / n_rounds, 1e3 * G_MTP_T_EHPROJ / n_rounds, 1e3 * G_MTP_T_L40 / n_rounds,
                           ND, 1e3 * t_draft_hd / n_rounds);
        if (sync_t && MTP_G_READY) printf("mtp_graph: %d segs %d nodes capture=%.3f ms (nv=%d ext=%d fuse_head=%d) | n%d_verify r0=%.3f ms steady=%.3f ms\n",
                           MTP_G_SEGS, MTP_G_NODES, MTP_G_CAP_MS, MTP_G_NV, (int)MTP_G_EXT, (int)MTP_G_FUSE_HEAD, NV, 1e3 * t_verify_r0, n_rounds > 1 ? 1e3 * t_verify_ss / (n_rounds - 1) : 0.0);
    }
    if (G_PROF) pp_print();
    return 0;
}

static int mode_mtp_test(const std::vector<int> &toks, float *R) {
    const int P = (int)toks.size();
    const bool use_batch = getenv("MTP_BATCH_CATCH") && atoi(getenv("MTP_BATCH_CATCH")) != 0;
    std::vector<float> lg(248320);
    const char *dump_env = getenv("MTP_DUMP");
    std::string ddir = dump_env ? dump_env : "";

    double t0 = now_s();
    run_span(toks, 0, P, R);
    CK(hipDeviceSynchronize());
    double tp = now_s() - t0;

    head(R + (size_t)(P - 1) * 8192, O_logits);
    CK(hipMemcpy(lg.data(), O_logits, lg.size() * 4, hipMemcpyDeviceToHost));
    int id0[10]; float v0[10]; mtp_top10(lg.data(), 248320, id0, v0);
    const int id_last = id0[0];
    printf("mtp2a: prompt %d tok prefill %.4f s (%.2f tok/s), trunk id_last=%d (%.4f)\n", P, tp, P / tp, id_last, v0[0]);

    double tc0 = now_s();
    if (use_batch) mtp_catchup_batched(toks, R, P);
    else {
        mtp_step(toks[0], MTP_ZERO_H, 0, nullptr, nullptr);
        for (int p = 1; p < P; p++) mtp_step(toks[p], R + (size_t)(p - 1) * 8192, p, nullptr, nullptr);
    }
    CK(hipDeviceSynchronize());
    double tc = now_s() - tc0;
    printf("mtp2a: blk.40 catch-up (%s) %d tok in %.4f s (%.3f ms/tok)\n", use_batch ? "batched" : "1-tok", P, tc, 1e3 * tc / P);

    double ts1 = now_s();
    mtp_step(id_last, R + (size_t)(P - 1) * 8192, P, MTP_H1, O_logits);
    CK(hipDeviceSynchronize());
    double dt1 = now_s() - ts1;
    CK(hipMemcpy(lg.data(), O_logits, lg.size() * 4, hipMemcpyDeviceToHost));
    int id1[10]; float v1[10]; mtp_top10(lg.data(), 248320, id1, v1);
    const int d0 = id1[0];
    printf("mtp2a: step1 pos=%d in_tok=%d -> d0=%d (%.3f ms) top10:", P, id_last, d0, 1e3 * dt1);
    for (int k = 0; k < 10; k++) printf(" %d:%.4f", id1[k], v1[k]);
    printf("\n");

    double ts2 = now_s();
    mtp_step(d0, MTP_H1, P + 1, MTP_H2, O_logits);
    CK(hipDeviceSynchronize());
    double dt2 = now_s() - ts2;
    CK(hipMemcpy(lg.data(), O_logits, lg.size() * 4, hipMemcpyDeviceToHost));
    int id2[10]; float v2[10]; mtp_top10(lg.data(), 248320, id2, v2);
    const int d1 = id2[0];
    printf("mtp2a: step2 pos=%d in_tok=%d -> d1=%d (%.3f ms) top10:", P + 1, d0, d1, 1e3 * dt2);
    for (int k = 0; k < 10; k++) printf(" %d:%.4f", id2[k], v2[k]);
    printf("\n");
    return 0;
}

